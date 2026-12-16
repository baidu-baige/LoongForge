# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Megatron trainer and MCore 0.20 runtime compatibility."""

import os
from copy import copy
from functools import partial

from loongforge._hf_bridge import ensure_bridge_path, is_hf_checkpoint, resolve_convert_pp_layout
from loongforge.engines.megatron.parser import parse_args_from_config
from loongforge.models.catalog import LanguageModelFamilies
from loongforge.training.megatron_args import sft_uses_variable_seq_lengths
from loongforge.training import TrainingPhase
from loongforge.engines.megatron.utils.global_vars import (
    get_model_config,
    set_loongforge_extra_global_vars,
)

from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.callbacks import CallbackManager
from megatron.training.global_vars import get_args, set_global_variables
from megatron.training.training import pretrain


def _load_hf_weights(context, *, args, model_config):
    ensure_bridge_path()
    from mcore_bridge.checkpoint.hf_checkpoint_loader import load_hf_checkpoint_online

    layout = resolve_convert_pp_layout(model_config)
    if layout is not None:
        args.convert_pp_layout = layout
    load_hf_checkpoint_online(
        context.model, context.optimizer, context.scheduler, args, model_config=model_config
    )


def _sync_model_flag(config, name, value, *, include_image=True):
    targets = [config, getattr(config, "foundation", None)]
    if include_image:
        targets.append(getattr(config, "image_encoder", None))
    for target in targets:
        if hasattr(target, name):
            setattr(target, name, value)


def _restore_variable_seq_lengths(config, enabled):
    get_args().variable_seq_lengths = enabled
    _sync_model_flag(config, "variable_seq_lengths", enabled)


def _normalize_sft_args(train_args):
    """Map LoongForge SFT flags onto MCore's flags."""
    if getattr(train_args, "training_phase", None) != TrainingPhase.SFT:
        return
    train_args.sft = True
    train_args.sft_chunkpipe_mode = bool(
        getattr(train_args, "enable_chunkpipe", False)
    )
    train_args.variable_seq_lengths = sft_uses_variable_seq_lengths(train_args)


def _validate_chunkpipe_entrypoint(train_args, model_config, *, allow_chunkpipe):
    """Fail fast unless this is a supported chunkpipe entrypoint."""
    if not getattr(train_args, "enable_chunkpipe", False):
        return
    if not allow_chunkpipe or _is_vlm_config(model_config):
        raise NotImplementedError("ChunkPipe requires an LLM trainer.")
    if getattr(train_args, "training_phase", None) not in (
        TrainingPhase.SFT,
        TrainingPhase.PRETRAIN,
    ):
        raise NotImplementedError("ChunkPipe is supported only for LLM training.")
    if getattr(train_args, "rerun_mode", None) != "disabled":
        raise NotImplementedError(
            "ChunkPipe requires --rerun-mode disabled."
        )
    eval_iters = getattr(train_args, "eval_iters", 0)
    if isinstance(eval_iters, (list, tuple)):
        eval_iters = any(eval_iters)
    if eval_iters:
        raise NotImplementedError("ChunkPipe requires eval_iters=0.")


def _validate_linear_ce_entrypoint(train_args):
    """Reject unsupported linear-CE + parameter-gather overlap."""
    if (
        getattr(train_args, "cross_entropy_loss_fusion", False)
        and getattr(train_args, "cross_entropy_fusion_impl", "native") == "linear"
        and getattr(train_args, "overlap_param_gather", False)
    ):
        raise NotImplementedError(
            "cross_entropy_fusion_impl='linear' requires overlap_param_gather=False."
        )


def _is_vlm_config(model_config):
    return getattr(model_config, "image_encoder", None) is not None


def _batch_policy(args, config):
    """Return variable-length and scalar-gradient-norm selections, in that order."""
    phase = getattr(args, "training_phase", None)
    if phase == TrainingPhase.SFT:
        return args.variable_seq_lengths, True
    if phase != TrainingPhase.PRETRAIN:
        return False, False

    kind = getattr(config, "model_type", None)
    image = getattr(config, "image_encoder", None)
    llava = kind == "llava_ov_1_5" or getattr(image, "model_type", None) == "rice_vit"
    # Rice inside Omni still uses variable batches, but keeps the tensor clip root.
    scalar = kind not in ("mimo", "omni") and (image is not None or llava)
    return llava or scalar, scalar


def _select_sft_clip_root(train_args, packed_seq_params):
    """Packed VLM SFT needs tensor root; non-packed SFT keeps scalar root."""
    if getattr(train_args, "training_phase", None) != TrainingPhase.SFT:
        return
    if not _is_vlm_config(get_model_config()):
        return
    from megatron.core.optimizer.clip_grads import set_legacy_scalar_grad_norm

    set_legacy_scalar_grad_norm(packed_seq_params is None)


def pretrain_with_mcore(
    train_args,
    train_valid_test_dataset_provider,
    model_provider,
    model_type,
    forward_step_func,
    process_non_loss_data_func=None,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
    allow_chunkpipe=False,
):
    """Run LoongForge's provider through MCore 0.20 pretrain."""
    _normalize_sft_args(train_args)
    set_loongforge_extra_global_vars(train_args, build_tokenizer=True)
    parse_args_from_config(train_args)
    model_config = get_model_config()
    _validate_linear_ce_entrypoint(train_args)
    _validate_chunkpipe_entrypoint(
        train_args, model_config, allow_chunkpipe=allow_chunkpipe
    )

    from megatron.core.optimizer.clip_grads import set_legacy_scalar_grad_norm

    variable, scalar = _batch_policy(train_args, model_config)
    set_legacy_scalar_grad_norm(scalar)
    sft = getattr(train_args, "training_phase", None) == TrainingPhase.SFT
    if variable or sft:
        train_args.variable_seq_lengths = variable
        _sync_model_flag(model_config, "variable_seq_lengths", variable, include_image=sft)
    if sft:
        _sync_model_flag(model_config, "sft_chunkpipe_mode", train_args.sft_chunkpipe_mode)
    if train_args.enable_ema or getattr(model_config, "peft_config", None) is not None:
        raise NotImplementedError("This MCore runtime adapter does not yet support EMA or PEFT")

    callbacks = CallbackManager()
    from loongforge.engines.megatron.initialize import initialize_mimo_encoder_parallel_state

    for encoder_name in ("image_encoder", "video_encoder", "audio_encoder"):
        encoder_config = getattr(model_config, encoder_name, None)
        if encoder_config is not None:
            callbacks.register(
                "on_setup_start",
                lambda _context, name=encoder_name, cfg=encoder_config: (
                    initialize_mimo_encoder_parallel_state(name, cfg)
                ),
            )
    if variable or sft:
        callbacks.register(
            "on_data_init_start",
            lambda _context: _restore_variable_seq_lengths(model_config, variable),
        )

    save_hf = getattr(train_args, "save_hf", False)
    if isinstance(save_hf, str):
        save_hf = save_hf.lower() == "true"
    if save_hf:
        def _save_hf_on_train_end(context):
            if getattr(train_args, "save_hf_path", None) is None and getattr(
                train_args, "save", None
            ) is not None:
                train_args.save_hf_path = os.path.join(
                    train_args.save, "release_hf_weights/"
                )
            if hasattr(model_config, "pipeline_model_parallel_layout"):
                train_args.convert_pp_layout = (
                    model_config.pipeline_model_parallel_layout
                )
            from loongforge.engines.megatron.runner import save_hf_checkpoint_online

            save_hf_checkpoint_online(context.model, train_args)

        callbacks.register("on_train_end", _save_hf_on_train_end)

    names = getattr(train_args, "freeze_parameters", None)
    pattern = getattr(train_args, "freeze_parameters_regex", None)
    if names or pattern:
        from loongforge.engines.megatron.runner import freeze_parameters

        provider = model_provider

        def model_provider(*args, **kwargs):
            model = provider(*args, **kwargs)
            modules = model if isinstance(model, (list, tuple)) else [model]
            freeze_parameters(modules, names, pattern)
            return model

    runtime_args = train_args
    if is_hf_checkpoint(train_args.load):
        if train_args.use_megatron_fsdp or train_args.moe_use_upcycling:
            raise NotImplementedError("Online HF loading does not support Megatron FSDP or upcycling")
        if train_args.pretrained_checkpoint is not None:
            raise ValueError("Specify one source when loading HF weights through --load")
        runtime_args = copy(train_args)
        runtime_args.load = None
        callbacks.register(
            "on_data_init_start",
            partial(_load_hf_weights, args=train_args, model_config=model_config),
        )

    if getattr(model_config, "model_type", None) == LanguageModelFamilies.DEEPSEEK_V4:
        # Logging uses physical HybridStack indices. HF conversion keeps the logical args.
        if runtime_args is train_args:
            runtime_args = copy(train_args)
        runtime_args.num_layers = model_config.num_layers
        runtime_args.hybrid_layer_pattern = model_config.hybrid_layer_pattern
        runtime_args.moe_num_hash_layers = model_config.moe_num_hash_layers
        runtime_args.mtp_num_layers = model_config.mtp_num_layers
        runtime_args.csa_compress_ratios = model_config.csa_compress_ratios

    runtime_args.model_type = model_type
    cfg = pretrain_cfg_container_from_args(runtime_args, None)
    set_global_variables(runtime_args, cfg, build_tokenizer=False)
    return pretrain(
        cfg,
        train_valid_test_dataset_provider,
        model_type,
        forward_step_func,
        model_provider=model_provider,
        process_non_loss_data_func=process_non_loss_data_func,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        callbacks=callbacks,
    )

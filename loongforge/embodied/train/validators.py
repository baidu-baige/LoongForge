# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VLA training config validation.

Called by parse_train_args() on the DictConfig stage (before to_object()), so it
benefits from OmegaConf missing-key / interpolation checks. Operates on the three
typed configs: training_args (TrainingArgs), model_cfg (ModelConfig),
data_cfg (DataConfig).
"""

import logging
import os

from loongforge.embodied.fp8_config import fp8_recipe_name, fp8_weight_enabled
from loongforge.embodied.optimizer.tensor_wise_optimizer.validation import validate_tensor_wise_args

logger = logging.getLogger(__name__)


def validate_muon_args(training_args):
    """Reject what ``--optimizer muon`` cannot honour, under any trainer."""
    if training_args.optimizer.lower() != "muon":
        return
    # Muon needs whole local tensors: no FSDP shards, no ZeRO partition.
    if training_args.distributed_strategy != "ddp":
        raise ValueError(
            "--optimizer=muon needs --distributed-strategy ddp, and the default is "
            "fsdp: add --distributed-strategy ddp to the launch command, or use "
            "--optimizer Dmuon under fsdp."
        )
    if training_args.zero_optimizer:
        raise ValueError("--optimizer=muon is incompatible with --zero-optimizer.")
    # Muon groups by --lr-base (plus a model-supplied scale), so per-module rates
    # would be dropped without a word.
    if training_args.lr_group:
        raise ValueError("--lr-group is not supported with --optimizer=muon.")


def _validate_fp8_weight(training_args):
    """Reject unsupported primary storage independently of compute enablement."""
    if not fp8_weight_enabled(training_args):
        fp8_recipe_name(training_args)
        return
    if not training_args.fp8:
        raise ValueError("--fp8-param 1 requires --fp8.")
    if training_args.fp8_backend != "te":
        raise ValueError("--fp8-param 1 requires --fp8-backend te.")
    if fp8_recipe_name(training_args) != "blockwise":
        raise ValueError("--fp8-param 1 supports only --fp8-recipe blockwise.")
    if training_args.distributed_strategy != "ddp":
        raise ValueError("--fp8-param 1 supports only --distributed-strategy ddp.")
    if training_args.zero_optimizer:
        raise ValueError("--fp8-param 1 does not support --zero-optimizer.")
    if training_args.optimizer.lower() in ("muon", "dmuon"):
        raise ValueError(
            f"--fp8-param 1 does not support stock --optimizer {training_args.optimizer.lower()}: "
            "this path has no shared master-weight guard."
        )
    if training_args.save_format != "safetensors":
        raise ValueError("--fp8-param 1 supports only --save-format safetensors.")


def _validate_fsdp_ignored_frozen_args(training_args):
    """Reject unsupported frozen-parameter replication combinations."""
    if (
        training_args.fsdp_ignored_frozen_param_dtype is not None
        and not training_args.fsdp_ignore_frozen_module_classes
    ):
        raise ValueError(
            "--fsdp-ignored-frozen-param-dtype requires "
            "--fsdp-ignore-frozen-module-classes"
        )
    if not training_args.fsdp_ignore_frozen_module_classes:
        return
    if training_args.distributed_strategy != "fsdp":
        raise ValueError(
            "--fsdp-ignore-frozen-module-classes requires "
            "--distributed-strategy fsdp"
        )
    if training_args.init_on_meta:
        raise ValueError(
            "--fsdp-ignore-frozen-module-classes is incompatible with "
            "--init-on-meta because ignored meta parameters cannot be "
            "materialized generically"
        )
    if training_args.fsdp_ignored_frozen_param_dtype is not None:
        dtype_aliases = {
            "fp32": "float32",
            "float32": "float32",
            "bf16": "bfloat16",
            "bfloat16": "bfloat16",
            "fp16": "float16",
            "float16": "float16",
        }
        ignored_dtype = dtype_aliases.get(
            training_args.fsdp_ignored_frozen_param_dtype
        )
        compute_dtype = dtype_aliases.get(training_args.dtype)
        if (
            ignored_dtype is None
            or compute_dtype is None
            or ignored_dtype != compute_dtype
        ):
            raise ValueError(
                "--fsdp-ignored-frozen-param-dtype must match the training "
                f"compute dtype --dtype ({training_args.dtype}); got "
                f"{training_args.fsdp_ignored_frozen_param_dtype}"
            )


def validate(training_args, model_cfg, data_cfg):
    """Validate the combination of TrainingArgs + ModelConfig + DataConfig.

    Raises ValueError on hard errors, logs warnings for soft issues.
    """
    if training_args.distributed_strategy == "deepspeed":
        if not training_args.deepspeed_config:
            raise ValueError(
                "--distributed-strategy=deepspeed requires --deepspeed-config"
            )
        if not os.path.isfile(training_args.deepspeed_config):
            raise FileNotFoundError(
                f"DeepSpeed config not found: {training_args.deepspeed_config}"
            )
        if training_args.check_for_nan_in_loss_and_grad:
            raise ValueError(
                "DeepSpeed owns partitioned gradients; disable the unsupported "
                "host cleanup with --no-check-for-nan-in-loss-and-grad."
            )
        if training_args.init_on_meta:
            raise ValueError(
                "DeepSpeed embodied initialization currently requires an eagerly "
                "materialized model; disable --init-on-meta."
            )
        if training_args.zero_optimizer:
            raise ValueError(
                "--zero-optimizer is the PyTorch ZeRO-1 path and cannot be combined "
                "with --distributed-strategy=deepspeed."
            )
        if training_args.async_save:
            raise ValueError(
                "DeepSpeed checkpointing is synchronous; disable --async-save."
            )
        if training_args.use_lora:
            raise ValueError(
                "DeepSpeed embodied checkpoint/resume has not been validated with LoRA."
            )
    elif training_args.deepspeed_config:
        logger.warning(
            "--deepspeed-config is ignored unless --distributed-strategy=deepspeed."
        )
    # ── Learning rate ──
    if training_args.lr_base <= 0:
        raise ValueError(f"--lr-base must be positive, got {training_args.lr_base}")
    if training_args.min_lr < 0:
        raise ValueError(f"--min-lr must be >= 0, got {training_args.min_lr}")
    if training_args.min_lr >= training_args.lr_base:
        logger.warning(
            f"--min-lr ({training_args.min_lr}) >= --lr-base ({training_args.lr_base}); "
            f"cosine decay will have no effect."
        )

    # ── Steps ──
    if training_args.train_iters <= 0:
        raise ValueError(f"--train-iters must be positive, got {training_args.train_iters}")
    if training_args.save_interval < 0:
        raise ValueError(
            f"--save-interval must be >= 0, got {training_args.save_interval}"
        )
    if training_args.lr_decay_iters is not None and training_args.lr_decay_iters <= 0:
        raise ValueError(f"--lr-decay-iters must be positive, got {training_args.lr_decay_iters}")
    lr_schedule_steps = int(training_args.lr_decay_iters or training_args.train_iters)
    if training_args.lr_decay_start_iters < 0:
        raise ValueError("--lr-decay-start-iters must be non-negative")
    if training_args.lr_decay_style == "cosine_decay_with_warmup" and training_args.custom_lr_lambda:
        raise ValueError(
            "--custom-lr-lambda does not apply to --lr-decay-style=cosine_decay_with_warmup"
        )
    if training_args.lr_decay_start_iters:
        if not training_args.custom_lr_lambda or training_args.lr_decay_style not in {
            "cosine_with_min_lr", "cosine_warmup_with_min_lr"
        }:
            raise ValueError("--lr-decay-start-iters requires a custom cosine LR scheduler")
        if not training_args.lr_warmup_iters <= training_args.lr_decay_start_iters < lr_schedule_steps:
            raise ValueError(
                "--lr-decay-start-iters must be at least --lr-warmup-iters "
                "and less than the scheduler steps"
            )
    if training_args.lr_warmup_iters >= lr_schedule_steps:
        logger.warning(
            f"--lr-warmup-iters ({training_args.lr_warmup_iters}) >= scheduler steps ({lr_schedule_steps})"
        )
    if training_args.manual_gc_interval < 0:
        raise ValueError(
            f"--manual-gc-interval must be >= 0, got {training_args.manual_gc_interval}"
        )
    if training_args.dataloader_prefetch_factor <= 0:
        raise ValueError(
            "--dataloader-prefetch-factor must be positive, got "
            f"{training_args.dataloader_prefetch_factor}"
        )
    if training_args.cuda_graph_warmup_steps <= 0:
        raise ValueError(
            f"--cuda-graph-warmup-steps must be positive, got {training_args.cuda_graph_warmup_steps}"
        )

    # ── CUDA graph ──
    if training_args.cuda_graph_impl == "local":
        logger.warning(
            "Host-side loss/grad NaN checks are disabled because CUDA graph mode "
            "is enabled."
        )

        if training_args.cuda_graph_pad_length is None:
            raise ValueError(
                "--cuda-graph-pad-length must be set when --cuda-graph-impl=local."
            )
        if training_args.cuda_graph_pad_length < 0:
            raise ValueError(
                f"--cuda-graph-pad-length must be non-negative, got {training_args.cuda_graph_pad_length}"
            )
        if training_args.cuda_graph_scope not in {"full_iteration", "per_microbatch"}:
            raise ValueError(
                f"Unsupported --cuda-graph-scope={training_args.cuda_graph_scope!r} in embodied trainer."
            )

    # ── Tokenizer ──
    if training_args.tokenizer_path is None and not os.environ.get("TOKENIZER_PATH"):
        logger.warning(
            "Neither --tokenizer-path nor TOKENIZER_PATH env var is set. "
            "Model initialization may fail if a tokenizer is required."
        )

    # ── FSDP ──
    for option_name, value in (
        ("--fsdp-min-param-num", training_args.fsdp_min_param_num),
        (
            "--fsdp-forward-prefetch-distance",
            training_args.fsdp_forward_prefetch_distance,
        ),
        (
            "--fsdp-backward-prefetch-distance",
            training_args.fsdp_backward_prefetch_distance,
        ),
        (
            "--fsdp-delta-fp8-prime-steps",
            training_args.fsdp_delta_fp8_prime_steps,
        ),
        (
            "--fsdp-delta-fp8-reprime-interval",
            training_args.fsdp_delta_fp8_reprime_interval,
        ),
    ):
        if value < 0:
            raise ValueError(f"{option_name} must be non-negative, got {value}")
    delta_fp8_block = training_args.fsdp_delta_fp8_block
    if delta_fp8_block <= 0 or delta_fp8_block & (delta_fp8_block - 1):
        raise ValueError(
            "--fsdp-delta-fp8-block must be a positive power of two, got "
            f"{delta_fp8_block}"
        )
    if delta_fp8_block > 1 << 20:
        raise ValueError(
            "--fsdp-delta-fp8-block must be <= 1048576 for Triton "
            f"tl.arange, got {delta_fp8_block}"
        )
    if (
        training_args.fsdp_delta_fp8_allgather
        and training_args.distributed_strategy != "fsdp"
    ):
        raise ValueError(
            "--fsdp-delta-fp8-allgather requires --distributed-strategy fsdp"
        )
    _validate_fsdp_ignored_frozen_args(training_args)

    if (
        training_args.hsdp_shard_size is not None
        and training_args.hsdp_shard_size <= 0
    ):
        raise ValueError(
            f"--hsdp-shard-size must be positive, got {training_args.hsdp_shard_size}"
        )

    if training_args.distributed_strategy == "fsdp":
        wrap_conflict = set(training_args.fsdp_wrap_modules or []) & set(
            training_args.fsdp_no_wrap_modules or []
        )
        if wrap_conflict:
            raise ValueError(
                "Module classes appear in both --fsdp-wrap-modules and "
                f"--fsdp-no-wrap-modules: {', '.join(sorted(wrap_conflict))}."
            )
    elif training_args.fsdp_original_param_dtype is not None:
        logger.warning(
            "--fsdp-original-param-dtype only applies to --distributed-strategy "
            "fsdp; parameter storage follows --dtype under %s.",
            training_args.distributed_strategy,
        )

    # ── ZeRO optimizer options ──
    if training_args.zero_parameters_as_bucket_view and not training_args.zero_optimizer:
        logger.warning(
            "--zero-parameters-as-bucket-view has no effect without --zero-optimizer."
        )
    if training_args.zero_master_param_dtype != "none" and not training_args.zero_optimizer:
        logger.warning(
            "--zero-master-param-dtype has no effect without --zero-optimizer."
        )
    if (
        training_args.zero_master_param_dtype != "none"
        and training_args.distributed_strategy != "ddp"
    ):
        logger.warning(
            "--zero-master-param-dtype is only effective with --distributed-strategy ddp."
        )

    # ── DMuon optimizer options ──
    if training_args.optimizer.lower() == "dmuon":
        if training_args.distributed_strategy != "fsdp":
            raise ValueError("--optimizer=dmuon requires --distributed-strategy=fsdp.")
        if training_args.save_format == "dcp":
            raise ValueError("--optimizer=dmuon currently supports only safetensors/pt checkpoints.")
        if training_args.zero_optimizer:
            raise ValueError("--optimizer=dmuon is incompatible with --zero-optimizer.")
        if training_args.dmuon_ns_coefficients == "wallx_muon" and training_args.dmuon_ns_backend != "direct":
            raise ValueError(
                "--dmuon-ns-coefficients=wallx_muon requires --dmuon-ns-backend=direct."
            )

    # ── Muon optimizer options ──
    validate_muon_args(training_args)

    # ── tensor_wise ──
    validate_tensor_wise_args(training_args)

    # ── Profiler mutual exclusion ──
    if training_args.use_pytorch_profiler and training_args.use_nsys_profiler:
        raise ValueError(
            "--use-pytorch-profiler and --use-nsys-profiler are mutually exclusive."
        )
    if training_args.use_pytorch_profiler or training_args.use_nsys_profiler:
        if training_args.profile_step_end < training_args.profile_step_start:
            raise ValueError(
                f"--profile-step-end ({training_args.profile_step_end}) must be greater than "
                f"--profile-step-start ({training_args.profile_step_start})."
            )

    # ── LoRA ──
    if training_args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive, got {training_args.lora_r}")
    if training_args.lora_alpha <= 0:
        raise ValueError(
            f"--lora-alpha must be positive, got {training_args.lora_alpha}"
        )
    if not 0.0 <= training_args.lora_dropout < 1.0:
        raise ValueError(
            "--lora-dropout must be in [0, 1), got "
            f"{training_args.lora_dropout}"
        )
    if training_args.use_lora:
        if training_args.init_on_meta:
            raise ValueError("--use-lora does not currently support --init-on-meta")
        if training_args.save_interval == 0:
            logger.warning(
                "--save-interval=0 disables both checkpoints and LoRA adapter saving."
            )

    # ── FP8 ──
    if training_args.fp8:
        if training_args.init_on_meta:
            raise ValueError(
                "--fp8 does not currently support --init-on-meta in the "
                "embodied model wrapping lifecycle."
            )
        if training_args.use_lora:
            raise ValueError(
                "--fp8 and --use-lora are mutually exclusive. PEFT selects "
                "targets and replaces Linear modules before FP8 conversion; "
                "this combination has not been validated for either backend."
            )
        if training_args.fp8_skip_modules and not training_args.fp8_module_patterns:
            logger.warning(
                "--fp8-skip-modules is set without --fp8-module-patterns; it "
                "will be applied against the model's default_fp8_targets()."
            )
        if (
            training_args.fp8_backend == "te"
            and getattr(model_cfg, "compile_model", False)
            and getattr(model_cfg, "compile_fullgraph", True)
        ):
            raise ValueError(
                "--fp8 with TransformerEngine conflicts with model.compile_fullgraph=true: te.Linear.forward "
                "carries torch.compiler.disable, so Dynamo raises "
                "'Skip inlining torch.compiler.disable()d function' instead of "
                "graph-breaking. Pass model.compile_fullgraph=false to allow "
                "graph breaks at te.Linear, or model.compile_model=false."
            )
        if training_args.fp8_backend == "torchao":
            te_overrides = (
                training_args.fp8_te_format is not None
                or training_args.fp8_te_margin != 0
                or training_args.fp8_te_amax_history_len != 1024
                or training_args.fp8_te_amax_compute_algo != "max"
                or not training_args.fp8_te_reduce_amax
                or training_args.fp8_te_current_use_power_2_scales
                or training_args.fp8_te_block_use_f32_scales
                or training_args.fp8_te_block_backward_override is not None
            )
            if te_overrides:
                raise ValueError(
                    "TransformerEngine recipe options cannot be used with "
                    "--fp8-backend=torchao; configure --fp8-torchao-recipe "
                    "and TorchAO-specific options instead."
                )
            if (
                training_args.fp8_torchao_fsdp_float8_all_gather
                and training_args.distributed_strategy != "fsdp"
            ):
                raise ValueError(
                    "--fp8-torchao-fsdp-float8-all-gather requires "
                    "--distributed-strategy=fsdp."
                )
            if (
                training_args.fp8_torchao_fsdp_float8_all_gather
                and fp8_recipe_name(training_args) != "tensorwise"
            ):
                raise ValueError(
                    "TorchAO FP8 FSDP all-gather currently supports only "
                    "--fp8-torchao-recipe=tensorwise."
                )
        elif (
            training_args.fp8_torchao_recipe != "tensorwise"
            or not training_args.fp8_torchao_pad_inner_dim
            or training_args.fp8_torchao_fsdp_float8_all_gather
        ):
            raise ValueError(
                "TorchAO-specific FP8 options require --fp8-backend=torchao."
            )

    _validate_fp8_weight(training_args)

    # ── Model config sanity ──
    if not model_cfg.model_type:
        raise ValueError("ModelConfig.model_type must be set (from YAML model.model_type).")

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Parser arguments."""

import argparse
import functools
import os
from collections import ChainMap
from copy import deepcopy

import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from megatron.training.arguments import add_megatron_arguments, moe_freq_type
from megatron.training.checkpointing import load_args_from_checkpoint
from omegaconf import DictConfig, OmegaConf

from loongforge.engines.megatron.get_loss_func import default_loss_func, loss_func_internvl
from loongforge.engines.megatron.utils.global_vars import (
    get_hydra_config,
    set_args_dict,
    set_hydra_config,
    set_model_config,
)
from loongforge.engines.megatron.utils.model_config import (
    apply_model_config_args,
    build_model_config,
    get_model_config_node,
    is_composed_vlm_config,
)
from loongforge.engines.megatron.utils.runtime import get_config_from_file
from loongforge.models import catalog as constants
from loongforge.models.catalog import get_config_from_model_name
from loongforge.models.omni_models.get_position_idx_func import (
    get_mrope_index,
    get_position_ids,
    get_rope_index_internvl,
    get_rope_index_qwen3vl,
)
from loongforge.training.megatron_args import (
    loongforge_extra_train_args_provider,
    validate_custom_model_args,
    validate_loongforge_extra_args,
    validate_megatron_args,
)


def register_custom_resolvers():
    """register custom omegaconf resolvers"""
    # Activation functions
    ACTIVATION_MAP = {
        "relu": F.relu,
        "gelu": F.gelu,
        "silu": F.silu,
        "gelu_tanh": functools.partial(F.gelu, approximate="tanh"),
    }
    POSITION_IDX_FUNC_MAP = {
        "position_ids": get_position_ids,
        "mrope_ids": get_mrope_index,
        "rope_ids_internvl": get_rope_index_internvl,
        "rope_ids_qwen3vl": get_rope_index_qwen3vl
    }
    LOSS_FUNC_MAP = {
        "default": default_loss_func,
        "loss_func_internvl": loss_func_internvl
    }
    OmegaConf.register_new_resolver(
        "act", lambda name: ACTIVATION_MAP[name.lower()], replace=True
    )
    OmegaConf.register_new_resolver(
        "position_func", lambda name: POSITION_IDX_FUNC_MAP[name.lower()], replace=True
    )
    OmegaConf.register_new_resolver(
        "loss_func", lambda name: LOSS_FUNC_MAP[name.lower()], replace=True
    )

    # moe layer freq resolver
    OmegaConf.register_new_resolver(
        "moe_freq",
        lambda expr: moe_freq_type(expr),
        replace=True
    )


def _normalize_dsa_backend(args):
    """Translate legacy backend names before validating a native MCore config."""
    backend = getattr(args, "dsa_kernel_backend", None)
    if backend not in ("auto", "sm80", "sm100", "torch_ref", "tilelang"):
        return
    if getattr(args, "use_dsa_fused", False):
        explicit = getattr(args, "lf_dsa_kernel_backend", None)
        if explicit not in (None, "auto", backend):
            raise ValueError("Conflicting LF fused DSA backend options")
        args.lf_dsa_kernel_backend = backend
        args.dsa_kernel_backend = None
    elif backend != "tilelang":
        # The native config chooses its architecture default when unset.
        args.dsa_kernel_backend = {
            "torch_ref": "none", "sm80": "none", "sm100": "cudnn", "auto": None,
        }[backend]


def parse_megatron_arguments(extra_args_provider=None, parse_unknown_args=False):
    """Parse megatron arguments."""
    parser = argparse.ArgumentParser(
        description="Megatron-LM Arguments", allow_abbrev=False
    )

    parser = add_megatron_arguments(parser)
    parser.set_defaults(sft_loss_log_mode="microbatch")

    # Custom arguments.
    if extra_args_provider is not None:
        parser = extra_args_provider(parser)

    # Old LoongForge launchers use the same option for LF fused DSA and
    # native DeepSeek-V4. Keep MCore's action and split the destinations below.
    for action in parser._actions:
        if "--dsa-kernel-backend" in action.option_strings:
            action.choices = (*action.choices, "auto", "sm80", "sm100", "torch_ref")
            break

    # Parse.
    hydra_overrides = []
    if parse_unknown_args:
        args, hydra_overrides = parser.parse_known_args()
    else:
        args = parser.parse_args()

    _normalize_dsa_backend(args)

    # Args from environment
    # support MPI
    args.rank = int(os.getenv("OMPI_COMM_WORLD_RANK", "-1"))
    if args.rank == -1:
        args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("OMPI_COMM_WORLD_SIZE", "-1"))
    if args.world_size == -1:
        args.world_size = int(os.getenv("WORLD_SIZE", "1"))

    # MCore 0.20 removed these legacy-only attributes. Keep LoongForge's
    # validators and the retained diffusion runtime deterministic while leaving
    # every feature disabled unless it is explicitly configured.
    compatibility_defaults = {
        "async_tensor_model_parallel_allreduce": True,
        "chunk_num_per_seq": 0,
        "preprocess_data_on_cpu": False,
        "retro_add_retriever": False,
        "retro_cyclic_train_iters": None,
        "retro_project_dir": None,
        "use_custom_fsdp": False,
        "use_legacy_models": False,
    }
    for key, value in compatibility_defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)

    return args, hydra_overrides


def load_and_merge_config(config_path, config_name, hydra_overrides):
    """
    Load configuration using the Hydra API and handle defaults inheritance.

    This function will:
    1. Load the configuration using Hydra's compose API.
    2. Automatically handle combined configurations in the defaults list.
    3. Handle package redirection with the @ symbol.
    4. Apply command-line overrides.
    """
    # Convert to absolute path
    config_path = os.path.abspath(config_path)

    # Clear previous Hydra instance (if exists)
    GlobalHydra.instance().clear()

    try:
        # Initialize using Hydra's initialize_config_dir
        with initialize_config_dir(config_dir=config_path, version_base=None):
            # Load configuration using compose, which automatically processes defaults
            cfg = compose(config_name=config_name, overrides=hydra_overrides)

        return cfg

    except Exception as e:
        print(
            f"Cannot load hydra config: {e}. Config path: {config_path}, \
                config name: {config_name}"
        )
        raise


def parse_arguments(
    extra_args_provider=None,
    validate_extra_args_provider=None,
    args_defaults={},
    parse_unknown_args=False,
):
    """Parse arguments."""
    args, hydra_overrides = parse_megatron_arguments(
        extra_args_provider, parse_unknown_args
    )

    # Prep for checkpoint conversion.
    if args.ckpt_convert_format is not None:
        assert args.ckpt_convert_save is not None
        assert args.load is not None
        args.exit_on_missing_checkpoint = True

    if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
        assert args.load is not None, "--use-checkpoints-args requires --load argument"
        assert args.non_persistent_ckpt_type != "local", (
            "--use-checkpoint-args is not supported with --non_persistent_ckpt_type=local. "
            "Two-stage checkpoint loading is not implemented, and all arguments must be defined "
            "before initializing LocalCheckpointManager."
        )
        load_args_from_checkpoint(args)

    # mapping those parameters that can't be parsed
    register_custom_resolvers()

    # mapping model name to config path and name
    if hasattr(args, "model_name") and args.model_name is not None:
        args.config_path, args.config_name = get_config_from_model_name(args.model_name)
    elif args.config_file:
        args.config_path, args.config_name = get_config_from_file(args.config_file)
    else:
        raise ValueError("Either --model-name or --config-file must be specified.")

    hydra_cfg = load_and_merge_config(args.config_path, args.config_name, hydra_overrides)
    model_config = get_model_config_node(hydra_cfg)
    args.model_family = model_config.model_type

    def validate(model_args: argparse.Namespace, config: DictConfig, name: str = "foundation") -> None:
        if validate_extra_args_provider is not None:
            validate_extra_args_provider(model_args, config)
        vars(model_args).update(args_defaults)
        assert model_args.yaml_cfg is None, "yaml_cfg is not supported in LoongForge yet"
        if "foundation" in name:
            validate_megatron_args(model_args)
        else:
            validate_custom_model_args(name, model_args, ChainMap(config, hydra_cfg))

    if is_composed_vlm_config(model_config):
        args_dict = {}
        for name, component in model_config.items():
            if name == "peft_config" or not isinstance(component, DictConfig) or "_target_" not in component:
                continue
            component_args = deepcopy(args)
            apply_model_config_args(component_args, hydra_cfg, inherited_by=component)
            validate(component_args, component, name)
            args_dict[name] = component_args

        if "foundation" not in args_dict:
            raise ValueError("args_dict does not contain 'foundation'")
        args = args_dict["foundation"]
        set_args_dict(args_dict)
    elif args.model_family in constants.get_all_model_families():
        validate(args, hydra_cfg)
    else:
        raise ValueError(f"Unsupported model type: {args.model_family}")

    return args, hydra_cfg


def parse_args_from_config(args: argparse.Namespace) -> None:
    """Build and store the model configuration after argument validation."""
    model_config = build_model_config(args, get_hydra_config())
    set_model_config(model_config)
    if not _register_selective_fp8_decision() and _has_selective_fp8_config(model_config):
        raise RuntimeError("The installed MCore cannot register the selective FP8 initialization policy")


def _register_selective_fp8_decision():
    """Register selective-FP8 init decision callback.

    Always registering keeps behavior stable in long-lived processes and avoids
    assumptions about ``model_cfgs`` shape (dict vs dataclass/object).
    The callback itself falls back to static whitelist when no dynamic policy is
    configured in a given model config.
    """
    try:
        from loongforge.engines.megatron.fp8_dynamic_policy import selective_fp8_init_decision
        from megatron.core.fp8_utils import register_selective_fp8_init_decision
    except ImportError:
        return False

    register_selective_fp8_init_decision(selective_fp8_init_decision)
    return True


def _has_selective_fp8_config(value):
    """Return whether any nested model config explicitly enables selective FP8."""
    if isinstance(value, dict):
        return any(_has_selective_fp8_config(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_selective_fp8_config(item) for item in value)
    if getattr(value, "selective_fp8", False):
        return True
    for attribute in ("foundation", "image_encoder", "video_encoder", "audio_encoder"):
        nested = getattr(value, attribute, None)
        if nested is not None and _has_selective_fp8_config(nested):
            return True
    return False


def parse_train_args(args_defaults={}):
    """parse arguments for training"""
    args, hydra_cfg = parse_arguments(
        extra_args_provider=loongforge_extra_train_args_provider,
        validate_extra_args_provider=validate_loongforge_extra_args,
        args_defaults=args_defaults,
        parse_unknown_args=True,
    )
    set_hydra_config(hydra_cfg)
    return args

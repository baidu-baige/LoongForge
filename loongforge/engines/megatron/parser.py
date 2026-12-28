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

from loongforge.config_paths import CONFIGS_DIR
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
    def position_index_function(name):
        from loongforge.models.omni_models import get_position_idx_func

        return {
            "position_ids": get_position_idx_func.get_position_ids,
            "mrope_ids": get_position_idx_func.get_mrope_index,
            "rope_ids_internvl": get_position_idx_func.get_rope_index_internvl,
            "rope_ids_qwen3vl": get_position_idx_func.get_rope_index_qwen3vl,
        }[name.lower()]
    LOSS_FUNC_MAP = {
        "default": default_loss_func,
        "loss_func_internvl": loss_func_internvl
    }
    OmegaConf.register_new_resolver(
        "act", lambda name: ACTIVATION_MAP[name.lower()], replace=True
    )
    OmegaConf.register_new_resolver(
        "position_func", position_index_function, replace=True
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


def parse_megatron_arguments(extra_args_provider=None, parse_unknown_args=False):
    """Parse megatron arguments."""
    parser = argparse.ArgumentParser(
        description="Megatron-LM Arguments", allow_abbrev=False
    )

    parser = add_megatron_arguments(parser)

    # Custom arguments.
    if extra_args_provider is not None:
        parser = extra_args_provider(parser)

    # Parse.
    hydra_overrides = []
    if parse_unknown_args:
        args, hydra_overrides = parser.parse_known_args()
    else:
        args = parser.parse_args()

    # Args from environment
    # support MPI
    args.rank = int(os.getenv("OMPI_COMM_WORLD_RANK", "-1"))
    if args.rank == -1:
        args.rank = int(os.getenv("RANK", "0"))
    args.world_size = int(os.getenv("OMPI_COMM_WORLD_SIZE", "-1"))
    if args.world_size == -1:
        args.world_size = int(os.getenv("WORLD_SIZE", "1"))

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
    os.environ.setdefault("LOONGFORGE_PATH", str(CONFIGS_DIR.parent))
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


def _apply_image_encoder_tp(args: argparse.Namespace, component: DictConfig) -> None:
    requested = args.encoder_tensor_model_parallel_size
    configured = component.get("tensor_model_parallel_size")
    if requested is not None:
        if configured is not None and configured != requested:
            raise ValueError(
                f"--encoder-tensor-model-parallel-size={requested} conflicts with "
                f"model.image_encoder.tensor_model_parallel_size={configured}."
            )
        args.tensor_model_parallel_size = requested
    if args.tensor_model_parallel_size is None or args.tensor_model_parallel_size < 1:
        raise ValueError("Image encoder TP must be positive.")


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
            if "foundation" not in name and component.get("experimental_attention_variant") != "dsa":
                # CLI DSA flags target the language backbone, not vision encoders/projectors.
                component_args.use_dsa_fused = False
                component_args.use_dsa_sp_first = False
                component_args.dsa_indexer_topk_freq = 1
            if name != "foundation":
                component_args.custom_pipeline_recompute_layers = None
            apply_model_config_args(component_args, hydra_cfg, inherited_by=component)
            if name == "image_encoder":
                _apply_image_encoder_tp(component_args, component)
            validate(component_args, component, name)
            args_dict[name] = component_args

        if "foundation" not in args_dict:
            raise ValueError("args_dict does not contain 'foundation'")
        args = args_dict["foundation"]
        if "image_encoder" in args_dict:
            encoder_tp = args_dict["image_encoder"].tensor_model_parallel_size
            if args.tensor_model_parallel_size % encoder_tp:
                raise ValueError(
                    f"Image encoder TP ({encoder_tp}) must divide "
                    f"decoder TP ({args.tensor_model_parallel_size})."
                )
            if encoder_tp != 1 and (args.enable_encoder_hetero_dp or args.enable_full_hetero_dp):
                raise ValueError("Image encoder TP must be 1 with heterogeneous data parallelism.")
            args.encoder_tensor_model_parallel_size = encoder_tp
        set_args_dict(args_dict)
    elif args.model_family in constants.get_all_model_families():
        validate(args, hydra_cfg)
    else:
        raise ValueError(f"Unsupported model type: {args.model_family}")

    return args, hydra_cfg


def parse_args_from_config(args: argparse.Namespace) -> None:
    """Build and store the model configuration after argument validation."""
    set_model_config(build_model_config(args, get_hydra_config()))
    _register_selective_fp8_decision()


def _register_selective_fp8_decision():
    """Register selective-FP8 init decision callback.

    Always registering keeps behavior stable in long-lived processes and avoids
    assumptions about ``model_cfgs`` shape (dict vs dataclass/object).
    The callback itself falls back to static whitelist when no dynamic policy is
    configured in a given model config.
    """
    from loongforge.engines.megatron.fp8_dynamic_policy import selective_fp8_init_decision
    from megatron.core.fp8_utils import register_selective_fp8_init_decision

    register_selective_fp8_init_decision(selective_fp8_init_decision)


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

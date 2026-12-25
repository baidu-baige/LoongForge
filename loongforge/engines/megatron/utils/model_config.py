# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Build Megatron model configurations from validated arguments and Hydra config."""

from argparse import Namespace
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from hydra.utils import get_method, instantiate
from megatron.core.activations import squared_relu
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from omegaconf import DictConfig, ListConfig, OmegaConf

from loongforge.engines.megatron.utils.global_vars import get_args_dict
from loongforge.engines.megatron.utils.runtime import is_hf_checkpoint, print_rank_0
from loongforge.models import catalog as constants
from loongforge.training import TrainingPhase

if TYPE_CHECKING:
    from loongforge.models.common.vlm_model_config import VLMModelConfig


# Normalize model YAML keys to the 0.21 argument namespace.
_MODEL_ARG_ALIASES = {
    "apply_layernorm_1p": "layernorm_zero_centered_gamma",
    "enable_hyper_connections": "enable_mhc_connections",
    "fp4_param": "fp4_param_gather",
    "fp8_param": "fp8_param_gather",
    "norm_epsilon": "layernorm_epsilon",
    "num_moe_experts": "num_experts",
    "num_residual_streams": "mhc_num_residual_streams",
    "num_layers_in_first_pipeline_stage": "decoder_first_pipeline_num_layers",
    "num_layers_in_last_pipeline_stage": "decoder_last_pipeline_num_layers",
}


def get_model_config_node(config: DictConfig | None) -> DictConfig:
    """Select the model node in a flat or nested training YAML."""
    if config is None:
        raise ValueError("Invalid model configuration structure")
    if config.get("model_type") in constants.get_all_model_families():
        return config
    if "model" not in config:
        raise ValueError("Invalid model configuration structure")
    return config.model


def is_composed_vlm_config(model_config: DictConfig) -> bool:
    """Return whether a VLM defines its backbone and encoders separately."""
    return model_config.model_type in constants.VisionLanguageModelFamilies.names() and "_target_" not in model_config


def uses_core_gpt_pretrain(args: Namespace, config: DictConfig) -> bool:
    """Select the community GPT implementation for standard dense Qwen3 pretraining."""
    model = get_model_config_node(config) if "model" in config else config
    return (
        args.training_phase == TrainingPhase.PRETRAIN
        and model.get("_target_") == "loongforge.models.foundation.Qwen3Config"
        and model.get("rotary_emb_func", "RotaryEmbedding") == "RotaryEmbedding"
        and not model.get("model_spec")
        and not model.get("freeze")
        and not args.num_experts
        and not args.multi_latent_attention
        and not args.mtp_num_layers
        and not args.enable_ema
        and not args.enable_full_hetero_dp
        and not args.enable_log_tensor
        and not args.freeze_parameters
        and not args.freeze_parameters_regex
        and not model.get("peft_config")
        and not getattr(args, "selective_fp8", False)
        and not args.loss_reduction_all_gather
        and not args.legacy_reporting_loss_reduction
        and args.save_hf.lower() != "true"
        and not is_hf_checkpoint(args.pretrained_checkpoint)
    )


def _model_field_names(model: DictConfig) -> set[str]:
    """Return the constructor fields declared by the Hydra target dataclass."""
    if "_target_" not in model:
        return set()
    target = get_method(model._target_)
    if is_dataclass(target):
        return {field.name for field in fields(target) if field.init}
    # A factory without a dataclass schema owns the kwargs in its own YAML node.
    return {name for name in model if not name.startswith("_")}


def _model_options(config: DictConfig, model: DictConfig) -> dict[str, tuple[DictConfig, str]]:
    """Select the most specific source without resolving shadowed interpolations."""
    sources = {}
    layers = (model,) if model is config else (model, config)
    for layer in layers:
        for key in layer:
            name = _MODEL_ARG_ALIASES.get(key, key)
            if name not in sources:
                sources[name] = (layer, key)
                continue
            source, previous_key = sources[name]
            if source is layer and layer[key] != layer[previous_key]:
                raise ValueError(f"Conflicting model options '{previous_key}' and '{key}'. Use '{name}' only.")
    return sources


def apply_model_config_args(args: Namespace, config: DictConfig, *, inherited_by: DictConfig | None = None) -> None:
    """Apply YAML options, omitting component-owned keys when inheriting root settings."""
    names = vars(args).keys()
    model = inherited_by if inherited_by is not None else (get_model_config_node(config) if "model" in config else config)
    options = _model_options(config, model)

    def assign(name, layer, key):
        value = layer[key]
        if isinstance(value, ListConfig):
            value = OmegaConf.to_container(value, resolve=True)
        setattr(args, name, value)
        suffix = f" (from YAML '{key}')" if name != key else ""
        print_rank_0(f"  {name} = {value}{suffix}", args.rank)

    for name, (layer, key) in options.items():
        if name in names and (
            inherited_by is None
            or (layer is config and (name != "custom_pipeline_recompute_layers" or inherited_by is config.model.foundation))
        ):
            assign(name, layer, key)
    if inherited_by is None:
        if not uses_core_gpt_pretrain(args, config):
            model_fields = _model_field_names(model)
            for name in options:
                if name not in names and name in model_fields:
                    assign(name, *options[name])
        print_rank_0("---------------- End of configuration ----------------", args.rank)


def _instantiate_transformer_config(args: Namespace, config: DictConfig, model: DictConfig) -> TransformerConfig:
    sources = _model_options(config, model)
    core = MLATransformerConfig if args.multi_latent_attention else TransformerConfig
    validated = vars(args)
    names = core.__dataclass_fields__.keys() | (_model_field_names(model) & sources.keys())
    constructor_fields = {name: value for name, value in validated.items() if name in names}
    for name, (layer, key) in sources.items():
        if name not in validated and layer is model:
            constructor_fields[key] = layer[key]  # Hydra directives and other constructor kwargs.
        elif name in ("ffn_hidden_size", "moe_ffn_hidden_size", "num_query_groups") and layer[key] is None:
            constructor_fields[name] = None  # The model supplies its own shape default.

    constructor_fields.setdefault("persist_layer_norm", not args.no_persist_layer_norm)
    if args.squared_relu:
        assert not args.swiglu
        constructor_fields.setdefault("activation_func", squared_relu)
    if args.swiglu:
        constructor_fields.setdefault("activation_func", F.silu)
        constructor_fields.setdefault("gated_linear_unit", True)
    bias_fusion = args.bias_swiglu_fusion if args.swiglu else args.bias_gelu_fusion
    constructor_fields.setdefault("bias_activation_fusion", bias_fusion)
    if args.init_method_xavier_uniform:
        constructor_fields.setdefault("init_method", torch.nn.init.xavier_uniform_)
        constructor_fields.setdefault("scaled_init_method", torch.nn.init.xavier_uniform_)

    # Runtime fields follow Megatron validation, including its FP8 and pipeline fallbacks.
    constructor_fields.setdefault("batch_p2p_comm", not args.overlap_p2p_comm)
    if args.overlap_p2p_comm and constructor_fields["batch_p2p_comm"]:
        raise ValueError("batch_p2p_comm and overlap_p2p_comm cannot both be enabled")
    constructor_fields.update(
        deallocate_pipeline_outputs=True,
        pipeline_dtype=args.params_dtype,
    )
    for name, destination in _MODEL_ARG_ALIASES.items():
        if name in names:
            constructor_fields[name] = validated[destination]
    # Vision configs can specify a group count without setting the text GQA flag.
    if args.model_family != constants.LanguageModelFamilies.DEEPSEEK_V4 and not args.group_query_attention and (
        "num_query_groups" not in sources or ("group_query_attention" in sources and args.group_query_attention is False)
    ):
        constructor_fields["num_query_groups"] = None
    if args.rope_type is None:
        constructor_fields.pop("rope_type", None)
    else:
        assert args.multi_latent_attention or args.rope_type == "rope", (
            f'Common attention only support rope_type="rope", but got {args.rope_type}.'
        )
    if len(args.cp_comm_type) == 1:
        constructor_fields["cp_comm_type"] = args.cp_comm_type[0]
    constructor_fields.setdefault("_convert_", "partial")
    for key, value in constructor_fields.items():
        if OmegaConf.is_config(value):
            constructor_fields[key] = OmegaConf.to_container(value, resolve=True)
    return instantiate(constructor_fields)


def build_model_config(args: Namespace, config: DictConfig | None) -> "TransformerConfig | VLMModelConfig":
    """Build a model configuration from validated arguments and composed Hydra config."""
    model_config = get_model_config_node(config)
    model_type = model_config.model_type

    if is_composed_vlm_config(model_config):
        components = {
            name: _instantiate_transformer_config(component_args, config, model_config[name])
            for name, component_args in get_args_dict().items()
        }
    elif model_type in constants.DiffusionModelFamilies.names():
        components = {}  # Diffusion providers construct their own TransformerConfig.
    elif (
        model_type in constants.LanguageModelFamilies.names()
        or model_type in constants.VisionLanguageModelFamilies.names()
    ):
        if "_target_" not in model_config:
            raise ValueError(
                "Model config missing '_target_' field.\n"
                "This field is required for llm or custom model types.\n"
            )
        return _instantiate_transformer_config(args, config, model_config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    if "peft_config" in model_config:
        components["peft_config"] = instantiate(model_config.peft_config)
    from loongforge.models.common.vlm_model_config import VLMModelConfig

    return VLMModelConfig(**(dict(model_config) | components))

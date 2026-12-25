# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""MCore module specifications for the DeepSeek-V4.1 decoder."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec_for_backend
from megatron.core.transformer.moe.experts import SequentialMLP
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import MlpBuilder

from loongforge.models.common.clamped_swiglu import ClampedSwiGLUSharedExpertMLP

from .deepseek_v41_layers import DeepseekV41MoELayer, DeepseekV41Router, DeepseekV41SequentialMLP


def get_deepseek_v41_moe_spec(config: TransformerConfig, backend) -> MlpBuilder:
    """Reuse MCore experts and dispatch with modality-aware V4.1 routing."""
    spec = get_moe_module_spec_for_backend(
        backend=backend,
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
        use_te_activation_func=config.use_te_activation_func,
    )
    submodules = get_submodules(spec)
    experts = submodules.experts
    if experts.func is SequentialMLP:
        experts = partial(DeepseekV41SequentialMLP, submodules=get_submodules(experts))
    shared_experts = partial(
        ClampedSwiGLUSharedExpertMLP, submodules=get_submodules(submodules.shared_experts)
    )
    return partial(
        DeepseekV41MoELayer,
        submodules=replace(
            submodules, router=DeepseekV41Router, experts=experts, shared_experts=shared_experts
        ),
    )

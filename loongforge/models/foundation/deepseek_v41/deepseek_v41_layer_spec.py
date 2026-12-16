# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""MCore module specifications for the DeepSeek-V4.1 decoder."""

from __future__ import annotations

from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec_for_backend
from megatron.core.transformer.moe.experts import SequentialMLP
from megatron.core.transformer.spec_utils import ModuleSpec, get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig

from loongforge.models.common.clamped_swiglu import clamped_shared_expert_spec

from .deepseek_v41_layers import DeepseekV41MoELayer, DeepseekV41Router, DeepseekV41SequentialMLP


def get_deepseek_v41_moe_spec(config: TransformerConfig, backend) -> ModuleSpec:
    """Reuse MCore experts and dispatch with modality-aware V4.1 routing."""
    spec = get_moe_module_spec_for_backend(
        backend=backend,
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
        use_te_activation_func=config.use_te_activation_func,
    )
    moe = get_submodules(spec)
    moe.router = DeepseekV41Router
    moe.shared_experts = clamped_shared_expert_spec(moe.shared_experts)
    if moe.experts.func is SequentialMLP:
        moe.experts = ModuleSpec(module=DeepseekV41SequentialMLP, submodules=get_submodules(moe.experts))
    return ModuleSpec(module=DeepseekV41MoELayer, submodules=moe)

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Megatron-LM under the BSD 3-Clause License.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.


"""Qwen2-VL layer spec."""

import torch
from typing import Union
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
)
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.extensions.transformer_engine import (
    TELinear,
    TELayerNormColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelLinear,
    TENorm,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from loongforge.models.encoder.base_vision_models.base_vision_model import _vision_weight_grad
from loongforge.models.common.local_layers.local_norm import LocalNorm

from dataclasses import dataclass


@dataclass
class AdapterSubmodules:
    """Adapter sub-modules."""

    layernorm: Union[ModuleSpec, type] = None
    linear_fc1: Union[ModuleSpec, type] = None
    linear_fc2: Union[ModuleSpec, type] = None


def _rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    t,
    freqs,
    config,
    cu_seqlens=None,
    rotary_interleaved=False,
    mscale: float = 1.0,
    cp_group=None,
    **kwargs,
):
    """ " Apply rotation to positional embedding"""
    orig_dtype = t.dtype
    t = t.float()
    if cu_seqlens is not None:
        freqs = freqs.squeeze(1)
        cos_ = (freqs.cos() * mscale).float().repeat(1, 1, 2)
        sin_ = (freqs.sin() * mscale).float().repeat(1, 1, 2)
    else:
        cos_ = (freqs.cos() * mscale).float().repeat(1, 1, 1, 2)
        sin_ = (freqs.sin() * mscale).float().repeat(1, 1, 1, 2)
    t = (t * cos_) + (_rotate_half(t) * sin_)
    return t.to(orig_dtype)


class _VisionLinear(torch.autograd.Function):
    """Match the two BF16 partial sums of a TP2 vision layer on a single rank."""

    @staticmethod
    def forward(ctx, x, weight, bias, stride):
        from megatron.core.extensions.transformer_engine import te_general_gemm

        ctx.save_for_backward(x, weight)
        ctx.stride = stride
        ctx.has_bias = bias is not None
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        if stride:
            y = te_general_gemm(weight, rows, out_dtype=x.dtype, bias=bias)[0]
        else:
            parts = [
                te_general_gemm(w.contiguous(), a.contiguous(), out_dtype=x.dtype)[0]
                for w, a in zip(weight.chunk(2, 1), rows.chunk(2, 1))
            ]
            y = parts[0] + parts[1]
        return y.view(*x.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad):
        from megatron.core.extensions.transformer_engine import te_general_gemm

        x, weight = ctx.saved_tensors
        dy = grad.reshape(-1, grad.size(-1)).contiguous()
        if ctx.stride:
            # GLU ranks own corresponding slices of both the gate and up projections.
            def shard(t, dim, i):
                return torch.cat([v.chunk(2, dim)[i] for v in t.chunk(ctx.stride, dim)], dim)

            parts = [
                te_general_gemm(shard(weight, 0, i), shard(dy, 1, i), out_dtype=x.dtype, layout="NN", grad=True)[0]
                for i in range(2)
            ]
            dx = parts[0] + parts[1]
        else:
            dx = te_general_gemm(weight, dy, out_dtype=x.dtype, layout="NN", grad=True)[0]
        dw = _vision_weight_grad(weight, x.reshape(-1, x.size(-1)).contiguous(), dy)
        return dx.view_as(x), dw, dy.sum(0) if ctx.has_bias else None, None


class _VisionRow(TERowParallelLinear):
    def forward(self, x):
        y = _VisionLinear.apply(x, self.weight, None, 0)
        return self._bi_finish_bias(y, self.bias if self.use_bias else None)


class _VisionColumn(TELayerNormColumnParallelLinear):
    def __init__(self, input_size, output_size, **kwargs):
        super().__init__(input_size, output_size, **kwargs)
        norm = TENorm(self.config, input_size, eps=self.config.layernorm_epsilon)
        # Keep the fused layer as the sole owner of the parameter and checkpoint key.
        # TE reads the weight again during backward, after functional_call would restore it.
        norm.register_parameter("weight", None)
        object.__setattr__(self, "_norm", norm)

    def forward(self, x):
        self._norm.weight = self.layer_norm_weight
        self._norm.train(self.training)
        x = self._norm(x)
        bias = self.bias if self.use_bias else None
        y = _VisionLinear.apply(x, self.weight, None if self.te_return_bias else bias, self.stride)
        return y, bias if self.te_return_bias else None


def get_qwen2_vl_vision_model_layer_with_te_spec(
    config: TransformerConfig,
) -> ModuleSpec:
    """Use this spec for an implementation using transformer, local or multi-accel engine."""
    local = getattr(config, "match_vision_tp2", False) and config.tensor_model_parallel_size == 1
    column = _VisionColumn if local else TELayerNormColumnParallelLinear
    row = _VisionRow if local else TERowParallelLinear
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.no_mask},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=column,
                    core_attention=TEDotProductAttention,
                    linear_proj=row,
                    apply_rotary_fn=apply_rotary_pos_emb_vision,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=column,
                    linear_fc2=row,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )


def get_adapeter_layer_with_te_spec(config: TransformerConfig) -> ModuleSpec:
    """Use this spec for an implementation using transformer, local or multi-accel engine."""
    return AdapterSubmodules(
        layernorm=(
            TENorm if config.normalization in ["LayerNorm", "RMSNorm"] else LocalNorm
        ),
        linear_fc1=TELinear,
        linear_fc2=TELinear,
    )

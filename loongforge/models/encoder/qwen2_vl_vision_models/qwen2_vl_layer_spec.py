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
    _resolve_is_first_microbatch,
    te_general_gemm,
)
from megatron.core.transformer.transformer_config import TransformerConfig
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


def _match_vision_tp2(config: TransformerConfig) -> bool:
    if (
        torch.version.cuda is None or te_general_gemm is None
        or getattr(config, "model_type", None) not in ("qwen2_5_vit", "qwen2_5_vit_rmsnorm")
        or config.tensor_model_parallel_size != 1
        or config.params_dtype != torch.bfloat16
        or config.normalization != "RMSNorm"
        or config.fp8 or config.fp4 or config.quant_recipe is not None
        or config.tp_comm_overlap or config.batch_invariant_mode
        or config.cpu_offloading or config.delay_wgrad_compute
        or config.gtp_weight_remat_size != 1
        or config.use_kitchen or config.fine_grained_activation_offloading
        or config.cuda_graph_impl != "none"
    ):
        return False

    from loongforge.engines.megatron.utils.global_vars import get_model_config

    from loongforge.engines.megatron import get_args

    model_config = get_model_config()
    foundation = getattr(model_config, "foundation", None)
    if getattr(foundation, "tensor_model_parallel_size", None) != 2:
        return False
    args = get_args()
    if args.use_torch_fsdp2 or args.use_megatron_fsdp or getattr(model_config, "peft_config", None):
        return False
    try:
        from transformer_engine.pytorch.module._common import apply_normalization
        from transformer_engine.pytorch.module.base import get_dummy_wgrad
        from transformer_engine_torch import rmsnorm_bwd
    except ImportError:
        return False
    return all(callable(op) for op in (apply_normalization, get_dummy_wgrad, rmsnorm_bwd))


def _vision_main_grad(weight: torch.Tensor, fused: bool) -> torch.Tensor | None:
    return getattr(weight, "main_grad", None) if fused else None


def _vision_ddp_wgrad(weight: torch.Tensor) -> torch.Tensor | None:
    from transformer_engine.pytorch.module.base import get_dummy_wgrad

    if hasattr(weight, "grad_added_to_main_grad"):
        weight.grad_added_to_main_grad = True
        return get_dummy_wgrad(list(weight.shape), weight.dtype, zero=getattr(weight, "zero_out_wgrad", False))
    return None


def _can_use_tp2_gemm(layer: TERowParallelLinear | TELayerNormColumnParallelLinear, x: torch.Tensor) -> bool:
    return (
        x.is_cuda and x.numel() != 0
        and x.dtype == layer.weight.dtype == torch.bfloat16
        and layer.tp_size == 1
        and getattr(layer, "fsdp_group", None) is None
        and not hasattr(layer.weight, "__fsdp_param__")
        and not torch.is_autocast_enabled()
    )


class _VisionTP2RowGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, fuse_wgrad, first_microbatch):
        ctx.save_for_backward(x, weight)
        ctx.fuse_wgrad = fuse_wgrad
        ctx.accumulate = first_microbatch is not True and not getattr(weight, "overwrite_main_grad", False)
        rows = x.flatten(0, -2)
        # TP2 rounds each local projection to BF16 before summing the two ranks.
        partials = [
            te_general_gemm(w.contiguous(), a.contiguous(), out_dtype=x.dtype)[0]
            for w, a in zip(weight.chunk(2, 1), rows.chunk(2, 1))
        ]
        return (partials[0] + partials[1]).view(*x.shape[:-1], weight.size(0))

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.size(-1)).contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.cat([
                te_general_gemm(w.contiguous(), dy, out_dtype=x.dtype, layout="NN", grad=True)[0]
                for w in weight.chunk(2, 1)
            ], dim=1).view_as(x)
        if ctx.needs_input_grad[1]:
            main_grad = _vision_main_grad(weight, ctx.fuse_wgrad)
            grad = torch.empty_like(weight) if main_grad is None else main_grad
            for a, g in zip(x.flatten(0, -2).chunk(2, 1), grad.chunk(2, 1)):
                accumulate = main_grad is not None and ctx.accumulate
                part = g.contiguous() if accumulate else torch.empty_like(g, memory_format=torch.contiguous_format)
                te_general_gemm(a.contiguous(), dy, out=part, out_dtype=part.dtype,
                                layout="NT", grad=True, accumulate=accumulate)
                g.copy_(part)
            dw = grad if main_grad is None else _vision_ddp_wgrad(weight)
        return dx, dw, None, None


class _VisionTP2RowParallelLinear(TERowParallelLinear):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not _can_use_tp2_gemm(self, x) or self.weight.size(1) % 2:
            return super().forward(x)
        y = _VisionTP2RowGemm.apply(
            x, self.weight, self.fuse_wgrad_accumulation, _resolve_is_first_microbatch(self)
        )
        self.is_first_microbatch = False
        return self._bi_finish_bias(y, self.bias if self.use_bias else None)


def _vision_column_shards(tensor: torch.Tensor, stride: int) -> torch.Tensor:
    # A SwiGLU rank owns one slice of each of the gate and up projections.
    other = tensor.shape[1:]
    return tensor.reshape(stride, 2, -1, *other).transpose(0, 1).reshape(2, -1, *other)


def _vision_column_merge(shards: torch.Tensor, stride: int) -> torch.Tensor:
    other = shards.shape[2:]
    return shards.reshape(2, stride, -1, *other).transpose(0, 1).reshape(-1, *other)


class _VisionRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, scale, layer, margin):
        from transformer_engine.pytorch.module._common import apply_normalization

        output, _, rsigma = apply_normalization(
            rows, None, scale, None, layer.eps, None, rows.dtype,
            "RMSNorm", margin, layer.zero_centered_gamma,
        )
        ctx.save_for_backward(rows, scale, rsigma)
        ctx.margin = layer.bwd_ln_sm_margin
        ctx.zero_centered_gamma = layer.zero_centered_gamma
        return output

    @staticmethod
    def backward(ctx, dy):
        from transformer_engine_torch import rmsnorm_bwd

        rows, scale, rsigma = ctx.saved_tensors
        dx, dscale = rmsnorm_bwd(dy.contiguous(), rows, rsigma, scale, ctx.margin, ctx.zero_centered_gamma)
        return dx, dscale, None, None


class _VisionTP2ColumnGemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, weight, bias, stride, fuse_wgrad, first_microbatch):
        ctx.save_for_backward(rows, weight, bias)
        ctx.stride = stride
        ctx.fuse_wgrad = fuse_wgrad
        ctx.accumulate = first_microbatch is not True and not getattr(weight, "overwrite_main_grad", False)
        bias_shards = (None, None) if bias is None else _vision_column_shards(bias, stride)
        parts = [
            te_general_gemm(w, rows, out_dtype=rows.dtype, bias=b)[0].t()
            for w, b in zip(_vision_column_shards(weight, stride), bias_shards)
        ]
        return _vision_column_merge(torch.stack(parts), stride).t().contiguous()

    @staticmethod
    def backward(ctx, grad_output):
        rows, weight, bias = ctx.saved_tensors
        stride = ctx.stride
        dy = _vision_column_shards(grad_output.t(), stride)
        dy = tuple(part.t().contiguous() for part in dy)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            # Match the rounded dgrad of each TP rank before RMSNorm backward.
            parts = [
                te_general_gemm(w, g, out_dtype=rows.dtype, layout="NN", grad=True)[0]
                for w, g in zip(_vision_column_shards(weight, stride), dy)
            ]
            dx = parts[0] + parts[1]
        if ctx.needs_input_grad[1]:
            main_grad = _vision_main_grad(weight, ctx.fuse_wgrad)
            grad = torch.empty_like(weight) if main_grad is None else main_grad
            grad_shards = _vision_column_shards(grad, stride)
            bias_shards = (None, None) if bias is None else _vision_column_shards(bias, stride)
            bias_grads = []
            for g, out, b in zip(dy, grad_shards, bias_shards):
                _, bgrad, *_ = te_general_gemm(
                    rows, g, out=out, out_dtype=out.dtype, layout="NT", bias=b, grad=True,
                    accumulate=main_grad is not None and ctx.accumulate,
                )
                if bias is not None:
                    bias_grads.append(bgrad)
            if stride != 1:
                grad.copy_(_vision_column_merge(grad_shards, stride))
            dw = grad if main_grad is None else _vision_ddp_wgrad(weight)
            if bias is not None:
                db = _vision_column_merge(torch.stack(bias_grads), stride)
        elif bias is not None:
            db = grad_output.sum(0)
        return dx, dw, db, None, None, None


class _VisionTP2LayerNormColumnParallelLinear(TELayerNormColumnParallelLinear):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            self.return_layernorm_output
            or not _can_use_tp2_gemm(self, x)
            or self.weight.size(0) % (2 * self.stride)
            or not hasattr(self, "bwd_ln_sm_margin")
        ):
            return super().forward(x)
        margin = self.fwd_ln_sm_margin if torch.is_grad_enabled() else self.inf_ln_sm_margin
        rows = _VisionRMSNorm.apply(x.reshape(-1, x.size(-1)), self.layer_norm_weight, self, margin)
        bias = self.bias if self.use_bias else None
        out = _VisionTP2ColumnGemm.apply(
            rows, self.weight, None if self.te_return_bias else bias,
            self.stride, self.fuse_wgrad_accumulation, _resolve_is_first_microbatch(self),
        )
        self.is_first_microbatch = False
        return out.view(*x.shape[:-1], self.weight.size(0)), bias if self.te_return_bias else None


def get_qwen2_vl_vision_model_layer_with_te_spec(
    config: TransformerConfig,
) -> ModuleSpec:
    """Use this spec for an implementation using transformer, local or multi-accel engine."""
    match_tp2 = _match_vision_tp2(config)
    row = _VisionTP2RowParallelLinear if match_tp2 else TERowParallelLinear
    column = _VisionTP2LayerNormColumnParallelLinear if match_tp2 else TELayerNormColumnParallelLinear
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

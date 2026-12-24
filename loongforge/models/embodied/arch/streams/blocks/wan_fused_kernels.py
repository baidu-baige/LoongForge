# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Fused kernels for WAN DiT streams, shared with the upstream LingBot-VA implementation.

``te_rms_norm`` is a ``qk_norm_cls``, ``triton_rope_pair`` a ``rope_apply_fn``
and ``block64_flex`` a ``JointAttentionEngine(flex_kernel=...)``. The modules
that provide them (``model/lingbot_va``, Transformer Engine, Triton) are
imported on first use, since building a spec needs none of them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import Tensor, nn

__all__ = ["block64_flex", "te_rms_norm", "triton_rope_pair"]


def block64_flex(q: Tensor, k: Tensor, v: Tensor, *, block_mask: object,
                 score_mod: Callable | None = None, kernel_options: Mapping[str, int] | None = None) -> Tensor:
    """Compiled self FlexAttention with a 64-token tile config.

    Args:
        q: Queries ``[B, H, L, D]``; ``L`` must be a multiple of 128.
        k: Keys, shaped like ``q``.
        v: Values, shaped like ``q``.
        block_mask: The step's ``BlockMask``.
        score_mod: Unsupported by the fixed compiled kernel.
        kernel_options: Unsupported because this kernel owns its tile configuration.

    Returns:
        Attention output ``[B, H, L, D]``.
    """
    if score_mod is not None or kernel_options is not None:
        raise ValueError("block64_flex only supports block_mask, without score_mod or kernel_options")

    from loongforge.models.embodied.lingbot_va.modules import wan_model

    if q.shape[-2] % 128 or k.shape[-2] % 128:
        raise ValueError(f"block64_flex needs sequence lengths divisible by 128, got {q.shape[-2]} and {k.shape[-2]}")
    wan_model._self_flex_block64_install_patch()
    with wan_model._self_flex_patch_scope():
        return wan_model._SELF_FLEX_DIVISIBLE_COMPILED_SELF_FLEX(q, k, v, block_mask)


def triton_rope_pair(q: Tensor, k: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    """Fused interleaved RoPE on ``[B, L, H, D]`` queries and keys, with ``[L, 1, D / 2]`` complex frequencies."""
    from loongforge.models.embodied.lingbot_va.modules.rope import apply_triton_rope_pair

    return apply_triton_rope_pair(q, k, freqs[None])


def te_rms_norm(width: int, *, eps: float) -> nn.Module:
    """Transformer Engine ``RMSNorm`` on the current default device (a ``qk_norm_cls``)."""
    import transformer_engine.pytorch as te

    return te.RMSNorm(width, eps=eps, device=torch.get_default_device())

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's choice of Wan block precision and attention mask layout."""

from torch import Tensor, nn

from ....streams.blocks.wan_dit import SlottedCrossAttention, WanDiTBlock


class _InternW0CrossAttention(SlottedCrossAttention):
    """Use the community's per-query mask layout for BF16 SDPA backward."""

    def _attend(self, q: Tensor, k: Tensor, v: Tensor,
                mask: Tensor | None) -> Tensor:
        if mask is not None:
            mask = mask.expand(-1, -1, q.shape[-2], -1).contiguous()
        return super()._attend(q, k, v, mask)


class InternW0DiTBlock(WanDiTBlock):
    """Match the community LayerNorm autocast behavior and SDPA mask layout."""

    _norm_cls = nn.LayerNorm
    _cross_attention_cls = _InternW0CrossAttention

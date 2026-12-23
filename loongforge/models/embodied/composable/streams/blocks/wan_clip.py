# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Wan CLIP tower component: the image-encoder contract used by the Wan family.

``towers.build_wan_clip`` builds this component around the CLIP trunk, so the
spec's ``source_encoder`` is what selects the contract: bicubic resize to the
tower's image size, ``[-1, 1]`` to ``[0, 1]`` mapping, the tower's own
normalization, FP32 LayerNorm, and the visual trunk that keeps the class token.
The trunk is held under ``model`` exactly as ``WanImageEncoder`` holds it, so
the tower's checkpoint namespace is unchanged.

The tower implementation is being deprecated, so this module does not import
it: the builder hands in the trunk and the LayerNorm class to replace.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from ..encoders import FrozenEncoder
from .wan_dit import FP32LayerNorm

__all__ = ["WanClipEncoderComponent"]


def _fp32_sharing(norm: nn.LayerNorm) -> FP32LayerNorm:
    """An ``FP32LayerNorm`` that takes over ``norm``'s own parameters."""
    (width,) = norm.normalized_shape
    out = FP32LayerNorm(width, eps=norm.eps,
                        elementwise_affine=norm.elementwise_affine)
    if norm.elementwise_affine:
        out.weight = norm.weight
        out.bias = norm.bias
    return out


class WanClipEncoderComponent(FrozenEncoder):
    """The Wan CLIP trunk with the upstream ``encode_image`` contract.

    Args:
        model: The CLIP trunk (``WanImageEncoder.model``); its ``visual``
            tower is what ``encode_image`` runs.
        normalize: The tower's own pixel normalization, applied after the
            ``[0, 1]`` mapping. It owns no parameters.
        fp32_norm: The tower's ``LayerNorm`` subclass. Every instance of it in
            ``model.visual`` is replaced by an ``FP32LayerNorm``; the plain
            ``nn.LayerNorm`` layers the contract leaves alone keep their type.
    """

    def __init__(self, model: nn.Module, normalize: Callable,
                 fp32_norm: type[nn.LayerNorm]):
        super().__init__()
        self.model = model
        self.normalize = normalize
        for name, module in list(model.visual.named_modules()):
            if type(module) is fp32_norm:
                model.visual.set_submodule(name, _fp32_sharing(module))
        self._freeze()

    def encode_image(self, videos):
        """Call through the module so PyTorch hooks run for legacy callers too."""
        return self(videos)

    @torch.no_grad()
    def forward(self, videos):
        """Encode ``[B, 1, 3, H, W]`` frames into the tower's feature tokens."""
        size = (self.model.image_size,) * 2
        pixels = torch.cat([
            F.interpolate(frame, size=size, mode="bicubic", align_corners=False)
            for frame in videos
        ])
        pixels = self.normalize(pixels.mul(0.5).add(0.5))
        dtype = next(self.model.visual.parameters()).dtype
        out = self.model.visual(pixels.to(dtype), use_31_block=True)
        # torch.compile output must be cloned before it is consumed.
        return out.clone()

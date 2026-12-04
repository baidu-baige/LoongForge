# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Wan CLIP tower component: the image-encoder contract used by the Wan family.

A frozen tower is built by the family shell and handed to this component, which
implements the upstream Wan ``encode_image`` contract without importing the tower
implementation: bicubic resize to the tower's image size, ``[-1, 1]`` to ``[0, 1]``
mapping, the tower's own normalization, FP32 LayerNorm, and the visual trunk that
keeps the class token. The component owns no parameters and registers no
submodules, so the tower's checkpoint namespace is unchanged.
"""

from __future__ import annotations

from types import MethodType

import torch
from torch.nn import functional as F

__all__ = ["WanClipEncoderComponent", "bind_wan_clip_contract"]


def _fp32_layer_norm(self, x):
    """``nn.LayerNorm`` computed in FP32, cast back to the input dtype."""
    weight = None if self.weight is None else self.weight.float()
    bias = None if self.bias is None else self.bias.float()
    return F.layer_norm(x.float(), self.normalized_shape, weight, bias,
                        self.eps).type_as(x)


def _is_wan_layer_norm(module):
    """Whether ``module`` is the tower's own LayerNorm subclass.

    The tower declares a ``LayerNorm`` subclass for the norms the Wan contract
    computes in FP32, while its attention blocks use plain ``nn.LayerNorm``.
    Only the subclass is rebound: matching every ``nn.LayerNorm`` would change
    the numbers of layers the contract leaves alone. The tower implementation is
    being deprecated, so the subclass is recognised without importing it.
    """
    return (isinstance(module, torch.nn.LayerNorm)
            and type(module) is not torch.nn.LayerNorm)


class WanClipEncoderComponent:
    """Adapter that gives a built image tower the Wan encoding contract.

    The adapter is not an ``nn.Module``: the family shell owns and casts the
    tower itself, and registering it here would rename its parameters.
    """

    def __init__(self, encoder):
        self.encoder = encoder
        self._bind_fp32_layer_norm()

    def _bind_fp32_layer_norm(self):
        visual = getattr(getattr(self.encoder, "model", None), "visual", None)
        if visual is None:
            return
        for module in visual.modules():
            if (_is_wan_layer_norm(module)
                    and not getattr(module, "_wan_fp32_layer_norm", False)):
                module.forward = MethodType(_fp32_layer_norm, module)
                module._wan_fp32_layer_norm = True

    @torch.no_grad()
    def encode_image(self, videos):
        """Encode ``[B, 1, 3, H, W]`` frames into the tower's feature tokens."""
        model = self.encoder.model
        size = (model.image_size,) * 2
        pixels = torch.cat([
            F.interpolate(frame, size=size, mode="bicubic", align_corners=False)
            for frame in videos
        ])
        normalize = self.encoder.transforms.transforms[-1]
        pixels = normalize(pixels.mul(0.5).add(0.5))
        dtype = next(model.visual.parameters()).dtype
        out = model.visual(pixels.to(dtype), use_31_block=True)
        # torch.compile output must be cloned before it is consumed.
        return out.clone()


def _is_wan_tower(encoder):
    """Whether ``encoder`` exposes the Wan tower layout this component drives.

    Duck-typed on purpose: the tower implementation is being deprecated, so the
    component must not import it, and a stub or unknown encoder keeps its own
    ``encode_image``.
    """
    model = getattr(encoder, "model", None)
    return (model is not None and getattr(model, "visual", None) is not None
            and getattr(encoder, "transforms", None) is not None)


def bind_wan_clip_contract(encoder):
    """Return ``encoder`` wrapped once in the Wan CLIP component.

    The component is cached on the tower and returned on every later call: the
    first step must not run a different encoder than the rest of training.
    """
    if isinstance(encoder, WanClipEncoderComponent):
        return encoder
    if not _is_wan_tower(encoder):
        return encoder
    cached = getattr(encoder, "wan_clip_component", None)
    if isinstance(cached, WanClipEncoderComponent):
        return cached
    component = WanClipEncoderComponent(encoder)
    encoder.wan_clip_component = component
    return component
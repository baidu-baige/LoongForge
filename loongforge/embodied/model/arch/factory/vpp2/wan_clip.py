# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2-specific Wan CLIP execution contract."""

import torch
from torch.nn import functional as F


def bind_wan_clip_dtype_contract(encoder):
    """Apply the legacy Wan CLIP behavior without replacing its parameters."""
    from ....dreamzero.modules import wan_video_image_encoder as wan_clip

    if (not isinstance(encoder, wan_clip.WanImageEncoder)
            or getattr(encoder, "wan_dtype_contract", False)):
        return encoder

    class WanClipLayerNorm(wan_clip.LayerNorm):
        def forward(self, x):
            weight = None if self.weight is None else self.weight.float()
            bias = None if self.bias is None else self.bias.float()
            return F.layer_norm(x.float(), self.normalized_shape, weight, bias,
                                self.eps).type_as(x)

    class WanClipVisionTransformer(wan_clip.VisionTransformer):
        def forward(self, x, interpolation=False, use_31_block=False):
            if self.pool_type not in ("token", "token_fc"):
                raise ValueError("Wan CLIP features require a class token")
            tokens = self.patch_embedding(x).flatten(2).permute(0, 2, 1)
            tokens = torch.cat(
                [self.cls_embedding.expand(x.size(0), -1, -1), tokens], dim=1)
            position = (wan_clip.pos_interpolate(self.pos_embedding, tokens.size(1))
                        if interpolation else self.pos_embedding)
            tokens = self.dropout(tokens + position)
            if self.pre_norm is not None:
                tokens = self.pre_norm(tokens)
            blocks = self.transformer[:-1] if use_31_block else self.transformer
            return blocks(tokens)

    class WanClipImageEncoder(wan_clip.WanImageEncoder):
        def encode_image(self, videos):
            size = (self.model.image_size,) * 2
            pixels = torch.cat([
                F.interpolate(frame, size=size, mode="bicubic", align_corners=False)
                for frame in videos
            ])
            normalize = self.transforms.transforms[-1]
            return self.model.visual(
                normalize(pixels.mul(0.5).add(0.5)), use_31_block=True).clone()

    visual = encoder.model.visual
    for module in visual.modules():
        if type(module) is wan_clip.LayerNorm:
            module.__class__ = WanClipLayerNorm
    if type(visual) is wan_clip.VisionTransformer:
        visual.__class__ = WanClipVisionTransformer
    if type(encoder) is wan_clip.WanImageEncoder:
        encoder.__class__ = WanClipImageEncoder
    encoder.wan_dtype_contract = True
    return encoder
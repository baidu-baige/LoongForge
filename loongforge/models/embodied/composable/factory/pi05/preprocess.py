# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pi05 prepared-batch adaptation, pixel normalization and padding declarations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.nn import functional as F

from ...spec.batch_inputs import BatchInputs, DeclaresBatchInputs
from ...streams.sources import BatchSource, SourceContext
from ...visibility.mask import pack_key_masks

if TYPE_CHECKING:
    from loongforge.data.embodied.pi05.transforms.pi05_collator import Pi05PreparedBatch

    from ...geometry.layout import TokenLayout
    from ...spec.arch import ArchSpec

__all__ = ["Pi05AttentionMasks", "Pi05BatchSource", "Pi05VlmSource"]


def _normalize_image(image: Tensor, size: int) -> Tensor:
    """Match the legacy policy's resize-with-pad followed by [0,1] -> [-1,1]."""
    height, width = image.shape[-2:]
    if (height, width) != (size, size):
        ratio = max(width / size, height / size)
        resized_height, resized_width = int(height / ratio), int(width / ratio)
        image = F.interpolate(image, size=(resized_height, resized_width), mode="bilinear", align_corners=False)
        image = image.clamp(0.0, 1.0)
        top, extra_h = divmod(size - resized_height, 2)
        left, extra_w = divmod(size - resized_width, 2)
        image = F.pad(image, (left, left + extra_w, top, top + extra_h))
    return image * 2.0 - 1.0


@dataclass(frozen=True)
class Pi05BatchSource:
    """Adapt the existing collator output once, before the shared family's stream readers."""

    def __call__(self, batch: Pi05PreparedBatch | Mapping[str, Any], *,
                 spec: ArchSpec, device: torch.device) -> dict[str, Any]:
        if isinstance(batch, Mapping):
            sample = dict(batch)
        else:
            sample = {
                "images_list": batch.images_list, "img_masks": batch.img_masks,
                "input_ids": batch.input_ids, "attention_mask": batch.attention_mask, "actions": batch.actions,
            }
        params = dict(spec.stream("vlm").impl.params)
        size, patch = params["vision_image_size"], params["vision_patch_size"]
        count = (size // patch) ** 2
        images, masks = sample["images_list"], sample["img_masks"]
        ids, text_mask = sample["input_ids"], sample["attention_mask"]
        if ids.ndim != 2 or text_mask.shape != ids.shape or any(mask.shape != ids.shape[:1] for mask in masks):
            raise ValueError("Pi05 prefix masks must match the text and image batch dimensions")
        prefix_length = len(images) * count + ids.shape[1]
        if len(images) != len(masks) or prefix_length != spec.geometry.static_seq_len:
            raise ValueError("Pi05 images, image masks and token length must match the configured prefix")
        images = [_normalize_image(image.to(device=device, dtype=torch.float32), size) for image in images]
        prefix_pad = torch.cat((
            *(mask.to(device=device, dtype=torch.bool)[:, None].expand(-1, count) for mask in masks),
            text_mask.to(device=device, dtype=torch.bool),
        ), dim=1)
        return {
            **sample, "images": images, "prefix_pad": prefix_pad,
            "prefix_length": prefix_pad.sum(dim=1),
        }


@dataclass(frozen=True)
class Pi05VlmSource(BatchSource):
    """Keep language ids integral while moving them to the core's device."""

    def __call__(self, ctx: SourceContext) -> Tensor:
        return ctx.require().to(device=ctx.device, dtype=torch.long)


@dataclass(frozen=True)
class Pi05AttentionMasks(DeclaresBatchInputs):
    """Declare multimodal side inputs and materialize joint padding in layout order."""

    @property
    def batch_inputs(self) -> BatchInputs:
        return (("images", None), ("prefix_pad", torch.bool), ("prefix_length", torch.long))

    def __call__(self, batch: Mapping[str, Any], spec: ArchSpec, layout: TokenLayout,
                 clean_streams: Mapping[str, Tensor]) -> tuple[Tensor, Mapping[str, Tensor]]:
        prefix = batch["prefix_pad"]
        action = prefix.new_ones((prefix.shape[0], spec.geometry.action_horizon))
        return pack_key_masks(layout, {"vlm": prefix, "action": action}), {}

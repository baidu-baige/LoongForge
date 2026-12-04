# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Encode rank-local VLM cache misses for the InternW0-Delta model shell."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch
from torch import Tensor, nn

_MISS_FIELDS = (
    "vlm_miss_indices",
    "vlm_miss_images",
    "vlm_miss_view_valid_mask",
    "vlm_miss_prompts",
    "vlm_miss_view_names",
)


@torch.no_grad()
def materialize_vlm_batch(
    batch: dict[str, Any],
    *,
    encoder: nn.Module | None,
    width: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Encode compact CPU misses by RGB shape, then scatter into full rows.

    The model shell passes a sample dictionary and a rank-local native RynnBrain
    encoder returning ``(context, mask)``. Already encoded rows are complete,
    regardless of their cache-hit flag.
    """
    indices = batch.get("vlm_miss_indices")
    if indices is None:
        return
    if width is None:
        raise ValueError("InternW0 VLM misses require action_vlm_context_width")
    if encoder is None:
        raise RuntimeError("InternW0 VLM cache misses require model.action_vlm_encoder.model_path")
    if not isinstance(indices, Tensor) or indices.ndim != 1 or indices.dtype != torch.long:
        raise ValueError("InternW0 vlm_miss_indices must be a 1D int64 tensor")
    images, views, prompts = (batch.get(key) for key in _MISS_FIELDS[1:4])
    count = indices.numel()
    names = batch.get("vlm_miss_view_names")
    if names is None:
        names = [""] * count
    if len(names) != count or any(not isinstance(name, str) for name in names):
        raise ValueError("InternW0 VLM miss camera names must match the compact row count")
    if count == 0 or any(value is None or len(value) != count for value in (images, views, prompts)):
        raise ValueError("InternW0 VLM miss indices/images/masks/prompts must have matching nonzero lengths")
    context, mask = batch.get("vlm_context_cache"), batch.get("vlm_mask_cache")
    if not isinstance(context, Tensor) or context.ndim != 3 or context.shape[-1] != width:
        raise ValueError("InternW0 VLM cache placeholders must have shape [B,L,D]")
    if not isinstance(mask, Tensor) or mask.shape != context.shape[:2]:
        raise ValueError("InternW0 VLM cache placeholder masks must have shape [B,L]")
    original_indices = indices.tolist()
    if len(set(original_indices)) != count or any(i < 0 or i >= context.shape[0] for i in original_indices):
        raise ValueError("InternW0 VLM miss indices must be unique and inside the batch")

    groups = defaultdict(list)
    for compact_index, (image, valid, prompt) in enumerate(zip(images, views, prompts, strict=True)):
        if not isinstance(image, Tensor) or image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3:
            raise ValueError("InternW0 VLM miss images must have shape [V,3,H,W]")
        if not isinstance(valid, Tensor) or valid.shape != image.shape[:1] or not isinstance(prompt, str):
            raise ValueError("InternW0 VLM miss view masks/prompts must match their images")
        groups[tuple(image.shape[1:])].append(compact_index)

    encoder.eval()

    encoded_rows = []
    max_length = context.shape[1]
    for shape, members in groups.items():
        max_views = max(images[i].shape[0] for i in members)
        frames = torch.zeros((len(members), 1, max_views, *shape), dtype=torch.float32)
        view_mask = torch.zeros((len(members), 1, max_views), dtype=torch.bool)
        for row, i in enumerate(members):
            nviews = images[i].shape[0]
            frames[row, 0, :nviews] = images[i].detach().cpu()
            view_mask[row, 0, :nviews] = views[i].detach().cpu()
        value, valid = encoder(
            frames=frames.to(device=device, non_blocking=True),
            prompts=[prompts[i] for i in members],
            view_valid_mask=view_mask.to(device=device, non_blocking=True),
            view_names=[names[i] for i in members],
        )
        if not isinstance(value, Tensor) or not isinstance(valid, Tensor) or valid.dtype != torch.bool:
            raise TypeError("InternW0 online VLM must return a Tensor context and boolean Tensor mask")
        if value.ndim != 3 or value.shape[0] != len(members) or value.shape[-1] != width:
            raise ValueError(f"InternW0 online VLM context must have shape [{len(members)},L,{width}]")
        if valid.shape != value.shape[:2]:
            raise ValueError("InternW0 online VLM mask must have shape [K,L] matching context")
        value, valid = value.detach().to(device=device, dtype=dtype), valid.to(device=device)
        max_length = max(max_length, value.shape[1])
        encoded_rows.append((members, value, valid))

    # Commit the batch mutation only after all groups have encoded successfully.
    combined = torch.zeros((context.shape[0], max_length, width), device=device, dtype=dtype)
    combined_mask = torch.zeros(context.shape[0], max_length, device=device, dtype=torch.bool)
    combined[:, : context.shape[1]] = context.detach().to(device=device, dtype=dtype)
    combined_mask[:, : mask.shape[1]] = mask.to(device=device, dtype=torch.bool)
    for members, value, valid in encoded_rows:
        for row, i in enumerate(members):
            original = original_indices[i]
            combined[original].zero_()
            combined_mask[original].zero_()
            combined[original, : value.shape[1]] = value[row]
            combined_mask[original, : valid.shape[1]] = valid[row]
    combined.masked_fill_(~combined_mask.unsqueeze(-1), 0.0)
    batch["vlm_context_cache"] = combined
    batch["vlm_mask_cache"] = combined_mask
    for key in _MISS_FIELDS:
        batch.pop(key, None)

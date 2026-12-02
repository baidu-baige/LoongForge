# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Rank-local frozen VLM materialization, outside model/checkpoint ownership."""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Mapping, MutableMapping
from typing import Any

import torch
from torch import Tensor

_MISS_FIELDS = (
    "vlm_miss_indices",
    "vlm_miss_images",
    "vlm_miss_view_valid_mask",
    "vlm_miss_prompts",
    "vlm_miss_view_names",
)


def _get(batch: Any, key: str) -> Any:
    return batch.get(key) if isinstance(batch, Mapping) else getattr(batch, key, None)


def _set(batch: Any, key: str, value: Any) -> None:
    if isinstance(batch, MutableMapping):
        if value is None:
            batch.pop(key, None)
        else:
            batch[key] = value
    else:
        setattr(batch, key, value)


def _encoder_output(value: Any, *, count: int, width: int) -> tuple[Tensor, Tensor]:
    if isinstance(value, Mapping):
        context = next(
            (value[key] for key in ("vlm_context", "vlm_context_cache", "context") if value.get(key) is not None), None
        )
        mask = next((value[key] for key in ("vlm_mask", "vlm_mask_cache", "mask") if value.get(key) is not None), None)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        context, mask = value
    else:
        raise TypeError("InternW0 VLM encoder must return context/mask mapping or pair")
    if context is None or mask is None:
        raise ValueError("InternW0 VLM encoder must return both context and mask")
    context, mask = torch.as_tensor(context), torch.as_tensor(mask, dtype=torch.bool)
    if context.ndim != 3 or context.shape[0] != count or context.shape[-1] != width:
        raise ValueError(f"InternW0 online VLM context must have shape [{count},L,{width}]")
    if mask.shape != context.shape[:2]:
        raise ValueError("InternW0 online VLM mask must have shape [K,L] matching context")
    return context.detach(), mask


@torch.no_grad()
def materialize_vlm_batch(
    batch: Any,
    *,
    encoder: Any,
    width: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Encode compact CPU misses by RGB shape, then scatter into full rows.

    ``encoder`` belongs to the caller's training rank. It is never retained on
    the model or batch. A false cache-hit flag alone does not trigger encoding;
    online rows that already contain context/mask are complete.
    """
    indices = _get(batch, "vlm_miss_indices")
    if indices is None:
        return
    if width is None:
        raise ValueError("InternW0 VLM misses require action_vlm_context_width")
    if encoder is None:
        raise RuntimeError(
            "InternW0 VLM cache misses require model.action_vlm_encoder.model_path in the CLI "
            "or args.internw0_vlm_encoder for direct calls"
        )
    if not isinstance(indices, Tensor) or indices.ndim != 1 or indices.dtype != torch.long:
        raise ValueError("InternW0 vlm_miss_indices must be a 1D int64 tensor")
    images, views, prompts = (_get(batch, key) for key in _MISS_FIELDS[1:4])
    count = indices.numel()
    names = _get(batch, "vlm_miss_view_names")
    if names is None:
        names = [""] * count
    if len(names) != count or any(not isinstance(name, str) for name in names):
        raise ValueError("InternW0 VLM miss camera names must match the compact row count")
    if count == 0 or any(value is None or len(value) != count for value in (images, views, prompts)):
        raise ValueError("InternW0 VLM miss indices/images/masks/prompts must have matching nonzero lengths")
    context, mask = _get(batch, "vlm_context_cache"), _get(batch, "vlm_mask_cache")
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

    encode = getattr(encoder, "encode", None)
    if not callable(encode):
        encode = encoder
    if not callable(encode):
        raise TypeError("InternW0 rank-local VLM encoder must be callable")
    evaluate = getattr(encoder, "eval", None)
    if callable(evaluate):
        evaluate()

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
        kwargs = dict(
            frames=frames.to(device=device, non_blocking=True),
            prompts=[prompts[i] for i in members],
            view_valid_mask=view_mask.to(device=device, non_blocking=True),
        )
        if any(names[i] for i in members):
            signature = inspect.signature(encoder.forward if isinstance(encoder, torch.nn.Module) else encode)
            if "view_names" not in signature.parameters and not any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
            ):
                raise TypeError("InternW0 named-camera VLM encoding requires an encoder accepting view_names")
            kwargs["view_names"] = [names[i] for i in members]
        encoded = encode(**kwargs)
        value, valid = _encoder_output(encoded, count=len(members), width=width)
        value, valid = value.to(device=device, dtype=dtype), valid.to(device=device)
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
    _set(batch, "vlm_context_cache", combined)
    _set(batch, "vlm_mask_cache", combined_mask)
    for key in _MISS_FIELDS:
        _set(batch, key, None)

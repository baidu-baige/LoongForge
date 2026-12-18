# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta batch preparation, noising and attention masks.

The shell prepares condition features and latent inputs. The attention
hook combines batch padding with the stream layout after noising.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from loongforge.embodied.input_masks import MaskInputs, mask_columns

from ...batch_inputs import BatchInputHook
from ...geometry import GeometrySpec
from ...layout import TokenLayout
from ...streams.conditions import ConditionSpec
from ...visibility.mask import pack_key_masks

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec
    from .modeling import InternW0DeltaArchModel

__all__ = [
    "ACTION_DIM_PAD_KEY",
    "ACTION_PAD_KEY",
    "ACTION_POOL_COUNT_KEY",
    "ACTION_POOL_KEY",
    "ACTION_VALID_KEY",
    "ACTION_VALUE_MASK",
    "ATTENTION_MASKS",
    "VIDEO_CANVAS_KEY",
    "VIDEO_FRAME_PAD_KEY",
    "VIDEO_VALUE_MASK",
    "internw0_condition_transform",
    "internw0_target_latents",
    "prepare_internw0_sample",
]

_MISS_FIELDS = (
    "vlm_miss_indices",
    "vlm_miss_images",
    "vlm_miss_view_valid_mask",
    "vlm_miss_prompts",
    "vlm_miss_view_names",
)

_LATENT_SEGMENT_KEYS: tuple[str, str, str] = (
    "video_latents",
    "memory_video_anchor_latents",
    "memory_video_recent_latents",
)
_RAW_SEGMENT_KEYS: tuple[str, str, str] = (
    "video",
    "memory_video_anchor",
    "memory_video_recent",
)

VIDEO_FRAME_PAD_KEY = "image_is_pad"
VIDEO_CANVAS_KEY = "video_spatial_valid_mask"
_MEMORY_FRAME_PAD_KEYS = (
    "memory_video_anchor_is_pad",
    "memory_video_recent_is_pad",
)
ACTION_PAD_KEY = "action_is_pad"
ACTION_VALID_KEY = "action_mask"
ACTION_DIM_PAD_KEY = "action_dim_is_pad"
ACTION_POOL_KEY = "action_loss_weighted_valid_cells_pool"
ACTION_POOL_COUNT_KEY = "action_loss_pool_count"


def _action_valid(batch: Mapping[str, Any], action: Tensor) -> Tensor | None:
    return MaskInputs.for_batch(batch).cells(
        action, stream="action", valid_key=ACTION_VALID_KEY, pad_key=ACTION_PAD_KEY, dim_pad_key=ACTION_DIM_PAD_KEY,
    )


def _video_valid(batch: Mapping[str, Any], video: Tensor) -> Tensor | None:
    spatial = MaskInputs.for_batch(batch).canvas(VIDEO_CANVAS_KEY, video, spatial_size=video.shape[-2:])
    return None if spatial is None else spatial[:, None, None]


ACTION_VALUE_MASK = BatchInputHook(
    _action_valid,
    tuple((key, torch.bool) for key in (ACTION_PAD_KEY, ACTION_VALID_KEY, ACTION_DIM_PAD_KEY)),
)
VIDEO_VALUE_MASK = BatchInputHook(
    _video_valid,
    ((VIDEO_CANVAS_KEY, torch.bool),),
)

# Dimension padding alone masks action values but leaves attention steps visible.
_ATTENTION_TRIGGER_KEYS = (
    VIDEO_FRAME_PAD_KEY,
    *_MEMORY_FRAME_PAD_KEYS,
    ACTION_VALID_KEY,
    ACTION_PAD_KEY,
)


def _video_token_masks(
    geometry: GeometrySpec,
    frame_valid: Tensor,
    *,
    token_valid: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Expand per-frame and per-patch masks to video tokens and the delta segment."""
    batch_size = frame_valid.shape[0]
    count = geometry.tokens_per_frame
    align = geometry.padded_seq_len - geometry.video_seq_len
    gap = (frame_valid.new_zeros((batch_size, align)),) if align else ()
    delta_keys = frame_valid.new_ones((batch_size, count))
    video_keys = torch.cat((frame_valid.repeat_interleave(count, dim=1), *gap, delta_keys), dim=1)
    if token_valid is None:
        return video_keys, None
    video_queries = torch.cat((token_valid.repeat(1, frame_valid.shape[1]), *gap, token_valid), dim=1)
    return video_keys & video_queries, video_queries


def _internw0_attention_masks(
    batch: Mapping[str, Any],
    spec: WorldModelSpec,
    layout: TokenLayout,
    clean_streams: Mapping[str, Tensor],
) -> tuple[Tensor | None, Mapping[str, Tensor]]:
    """Combine InternW0-Delta memory/window/action pad flags into L1 attention masks."""
    video, action = clean_streams["video"], clean_streams["action"]
    geometry = spec.geometry

    masks = MaskInputs.for_batch(batch)
    token_valid = masks.canvas(
        VIDEO_CANVAS_KEY, video, spatial_size=video.shape[-2:], patch_size=geometry.patch_size[1:],
    )
    # Even a batch of fully valid frames can have alignment slots before the delta queries.
    has_alignment_padding = geometry.padded_seq_len != geometry.video_seq_len
    if (
        not has_alignment_padding
        and token_valid is None
        and all(batch.get(name) is None for name in _ATTENTION_TRIGGER_KEYS)
    ):
        return None, {}

    size = video.shape[0]
    ones = torch.ones((size, 1), device=video.device, dtype=torch.bool)
    memory_valid: list[Tensor] = []
    for name in _MEMORY_FRAME_PAD_KEYS:
        pad = batch.get(name)
        if isinstance(pad, Tensor) and pad.shape == (size,):
            pad = pad.unsqueeze(1)
        if pad is not None and (not isinstance(pad, Tensor) or pad.shape != (size, 1)):
            raise ValueError(f"{name} must have shape [B] or [B,1]")
        memory_valid.append(ones if pad is None else ~pad.to(ones))
    window_frames = geometry.window_latent_frames
    window_pad = masks.frame_padding(
        VIDEO_FRAME_PAD_KEY, video,
        stream="video",
        latent_frames=window_frames,
        temporal_stride=geometry.vae_temporal_stride,
    )
    window_valid = ones.expand(-1, window_frames) if window_pad is None else ~window_pad
    frames = torch.cat((*memory_valid, window_valid), dim=1)
    video_keys, video_queries = _video_token_masks(geometry, frames, token_valid=token_valid)
    if batch.get(ACTION_VALID_KEY) is not None:
        cells = _action_valid(batch, action)
        assert cells is not None
        action_keys = cells.any(dim=-1)
    else:
        step_pad = batch.get(ACTION_PAD_KEY)
        action_keys = (ones.expand(-1, action.shape[1]) if step_pad is None else
                       ~mask_columns(step_pad, action, key=ACTION_PAD_KEY, stream="action"))
    key_valid = pack_key_masks(layout, {"video": video_keys, "action": action_keys})
    query_valid = {} if video_queries is None else {"video": video_queries}
    return key_valid, query_valid


ATTENTION_MASKS = BatchInputHook(
    _internw0_attention_masks,
    (
        *((key, torch.bool) for key in _MEMORY_FRAME_PAD_KEYS),
        (VIDEO_FRAME_PAD_KEY, torch.bool),
        *VIDEO_VALUE_MASK.batch_inputs,
        *ACTION_VALUE_MASK.batch_inputs,
    ),
)


@torch.no_grad()
def _materialize_vlm_batch(
    batch: dict[str, Any],
    *,
    encoder: nn.Module | None,
    condition: ConditionSpec,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Encode compact CPU misses by RGB shape, then scatter into full rows.

    The model shell passes a sample dictionary and a rank-local frozen VLM
    encoder returning ``(context, mask)``. Already encoded rows are complete,
    regardless of their cache-hit flag.
    """
    indices = batch.get("vlm_miss_indices")
    if indices is None:
        return
    width = condition.width
    if encoder is None:
        raise RuntimeError("Online VLM cache misses require model.action_vlm_encoder.model_path")
    if not isinstance(indices, Tensor) or indices.ndim != 1 or indices.dtype != torch.long:
        raise ValueError("vlm_miss_indices must be a 1D int64 tensor")
    images, views, prompts = (batch.get(key) for key in _MISS_FIELDS[1:4])
    count = indices.numel()
    names = batch.get("vlm_miss_view_names")
    if names is None:
        names = [""] * count
    if len(names) != count or any(not isinstance(name, str) for name in names):
        raise ValueError("Online VLM miss camera names must match the compact row count")
    if count == 0 or any(value is None or len(value) != count for value in (images, views, prompts)):
        raise ValueError("Online VLM miss indices/images/masks/prompts must have matching nonzero lengths")
    context, mask = batch[condition.source_key], batch[condition.mask_key]
    original_indices = indices.tolist()
    if len(set(original_indices)) != count or any(i < 0 or i >= context.shape[0] for i in original_indices):
        raise ValueError("Online VLM miss indices must be unique and inside the batch")

    groups = defaultdict(list)
    for compact_index, (image, valid, prompt) in enumerate(zip(images, views, prompts, strict=True)):
        if not isinstance(image, Tensor) or image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3:
            raise ValueError("Online VLM miss images must have shape [V,3,H,W]")
        if not isinstance(valid, Tensor) or valid.shape != image.shape[:1] or not isinstance(prompt, str):
            raise ValueError("Online VLM miss view masks/prompts must match their images")
        groups[tuple(image.shape[1:])].append(compact_index)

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
            # Camera selection and prompt formatting read these flags on the host.
            view_valid_mask=view_mask,
            view_names=[names[i] for i in members],
        )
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
    batch[condition.source_key] = combined
    batch[condition.mask_key] = combined_mask
    for key in _MISS_FIELDS:
        batch.pop(key, None)


def prepare_internw0_sample(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
    device: torch.device,
) -> Mapping[str, Any]:
    """Materialize any online VLM cache misses."""
    misses = sample.get("vlm_miss_indices") is not None
    if misses:
        sample = dict(sample)
    if "vlm" not in model.spec.stream("action").cross_kv_slots:
        return sample

    condition = model.spec.condition("vlm")
    _validate_vlm_cache(model, sample, condition)
    if misses:
        with torch.autocast(device_type=device.type, enabled=False):
            _materialize_vlm_batch(
                sample,
                encoder=model.vlm,
                condition=condition,
                device=device,
                dtype=model._dtype,
            )
    return sample


def _validate_vlm_cache(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
    condition: ConditionSpec,
) -> None:
    """Check cached rows and online placeholders before loading either tower."""
    context = model._require(sample, condition.source_key)
    mask = model._require(sample, condition.mask_key)
    action = model._require(sample, "action")
    batch_size = action.shape[0]
    if (not isinstance(context, Tensor) or context.ndim != 3
            or context.shape[0] != batch_size or context.shape[2] != condition.width):
        raise ValueError(
            f"{condition.source_key} must have shape [B,L,D] with B={batch_size} and D={condition.width}"
        )
    if not isinstance(mask, Tensor) or mask.shape != context.shape[:2]:
        raise ValueError(f"{condition.mask_key} must have shape [B,L] matching {condition.source_key}")
    hits = sample.get("vlm_cache_hit_mask")
    if hits is not None and (not isinstance(hits, Tensor) or hits.shape != (batch_size,)):
        raise ValueError("vlm_cache_hit_mask must have shape [B] for the full batch")


def internw0_target_latents(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
    video: Tensor | None,
) -> Tensor:
    """Replay cached video segments or VAE-encode the three raw segments."""
    device = next(model.core.parameters()).device
    present_latents = [sample.get(key) is not None for key in _LATENT_SEGMENT_KEYS]
    present_raw = [sample.get(key) is not None for key in _RAW_SEGMENT_KEYS]
    if any(present_latents) and not all(present_latents):
        raise ValueError(
            "InternW0 latent cache must provide video_latents, "
            "memory_video_anchor_latents and memory_video_recent_latents together"
        )
    if any(present_raw) and not all(present_raw):
        raise ValueError(
            "InternW0 raw input must provide video, memory_video_anchor and "
            "memory_video_recent together"
        )
    if all(present_latents):
        window = model._require(sample, "video_latents").to(device=device, dtype=model._dtype)
        memories = [
            model._require(sample, key).to(device=device, dtype=model._dtype)
            for key in _LATENT_SEGMENT_KEYS[1:]
        ]
    elif all(present_raw):
        if model.spec.stream("video").source_encoder is None:
            raise ValueError("InternW0 data.require_vae_cache requires all three latent segments")
        encoded = []
        for key in _RAW_SEGMENT_KEYS:
            pixels = (video if key == "video" and video is not None
                      else model._require(sample, key).to(device=device, dtype=model._dtype))
            if key != "video" and pixels.ndim == 4:
                pixels = pixels.unsqueeze(2)
            encoded.append(model._encode_pixels(pixels))
        window, *memories = encoded
    else:
        raise ValueError(
            "InternW0 requires either raw video/memory inputs or the three "
            "latent-cache fields"
        )

    geometry = model.spec.geometry
    _, height, width = geometry.latent_grid
    expected = (geometry.latent_channels, geometry.window_latent_frames, height, width)
    if window.ndim != 5 or tuple(window.shape[1:]) != expected:
        raise ValueError("video latents must contain the window, excluding anchor/recent")
    for key, value in zip(_LATENT_SEGMENT_KEYS[1:], memories):
        if tuple(value.shape) != (window.shape[0], geometry.latent_channels, 1, height, width):
            raise ValueError(f"{key} must have shape [B,C,1,H,W] matching the window")
    return torch.cat((*memories, window), dim=2)


def internw0_condition_transform(
    model: InternW0DeltaArchModel,
    cond_spec: ConditionSpec,
    value: Tensor,
    sample: Mapping[str, Any],
    device: torch.device,
) -> Tensor:
    """Mask the shared proprio input before the family selects the first step."""
    # Both the text and action VLM slots consume this same sample field.
    if cond_spec.source_key != "proprio":
        return value
    dim_pad = sample.get("proprio_dim_is_pad")
    if dim_pad is not None:
        batch_size = value.shape[0]
        if dim_pad.ndim == 1:
            dim_pad = dim_pad.unsqueeze(0)
        if dim_pad.ndim == 2 and dim_pad.shape[0] == 1:
            dim_pad = dim_pad.expand(batch_size, -1)
        if dim_pad.shape != value.shape[:1] + value.shape[-1:]:
            raise ValueError("proprio_dim_is_pad must match proprio width and batch")
        dim_pad = dim_pad.to(device=device, dtype=torch.bool)
        if value.ndim == 3:
            dim_pad = dim_pad.unsqueeze(1)
        # Mask the sequence first to preserve the community's
        # strided Linear input and BF16 bias rounding.
        value = value.masked_fill(dim_pad, 0.0)
    return value

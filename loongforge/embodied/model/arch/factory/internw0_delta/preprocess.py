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
import torch.distributed as dist
from torch import Tensor, nn

from loongforge.embodied.distributed.context import resolve_loss_group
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
_VLM_CACHE_KEYS: tuple[str, str, str] = (
    "vlm_context_cache",
    "vlm_mask_cache",
    "vlm_cache_hit_mask",
)

VIDEO_FRAME_PAD_KEY = "image_is_pad"
VIDEO_CANVAS_KEY = "video_spatial_valid_mask"
_ATTENTION_KEYS_VALID = "attention_keys_valid"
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
    if frame_valid.ndim != 2 or frame_valid.shape[1] != geometry.latent_grid[0]:
        raise ValueError(
            f"frame_valid must have shape [B,{geometry.latent_grid[0]}], "
            f"got {tuple(frame_valid.shape)}"
        )
    batch_size = frame_valid.shape[0]
    count = geometry.tokens_per_frame
    align = geometry.padded_seq_len - geometry.video_seq_len
    gap = (frame_valid.new_zeros((batch_size, align)),) if align else ()
    delta_keys = frame_valid.new_ones((batch_size, count))
    video_keys = torch.cat((frame_valid.repeat_interleave(count, dim=1), *gap, delta_keys), dim=1)
    if token_valid is None:
        return video_keys, None
    if token_valid.ndim != 2 or tuple(token_valid.shape) != (batch_size, count):
        raise ValueError(
            f"token_valid must have shape [B,{count}], got {tuple(token_valid.shape)}"
        )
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
    if spec.attention_backend == "flex" and not has_alignment_padding:
        # Raw batches without CPU metadata need the exact folded mask to
        # match the reference kernel selection.
        all_valid = batch.get(_ATTENTION_KEYS_VALID)
        if all_valid is None:
            all_valid = bool(key_valid.all())
        elif not isinstance(all_valid, bool):
            raise TypeError("attention_keys_valid must be a host bool")
        elif key_valid.is_cuda:
            torch._assert_async(key_valid.all() == all_valid, "attention_keys_valid conflicts with the key mask")
        elif bool(key_valid.all()) != all_valid:
            raise ValueError("attention_keys_valid conflicts with the key mask")
        if all_valid:
            # Video keys already include the spatial query mask, including the delta segment.
            return None, {}
    return key_valid, query_valid


ATTENTION_MASKS = BatchInputHook(
    _internw0_attention_masks,
    (
        *((key, torch.bool) for key in _MEMORY_FRAME_PAD_KEYS),
        (VIDEO_FRAME_PAD_KEY, torch.bool),
        *VIDEO_VALUE_MASK.batch_inputs,
        (_ATTENTION_KEYS_VALID, None),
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
        if not isinstance(value, Tensor) or not isinstance(valid, Tensor) or valid.dtype != torch.bool:
            raise TypeError("Online VLM must return a Tensor context and boolean Tensor mask")
        if value.ndim != 3 or value.shape[0] != len(members) or value.shape[-1] != width:
            raise ValueError(f"Online VLM context must have shape [{len(members)},L,{width}]")
        if valid.shape != value.shape[:2]:
            raise ValueError("Online VLM mask must have shape [K,L] matching context")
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


def _pool_count(
    order: tuple[str, ...] | None, count: int | None, width: int | None, *,
    synchronize: bool, group: dist.ProcessGroup | None,
) -> int:
    """Agree on column order and width, including ranks with no membership rows."""
    declarations = [(order, count, width)]
    size = dist.get_world_size(group) if synchronize else 1
    if size > 1:
        gathered: list[Any] = [None] * size
        dist.all_gather_object(gathered, declarations[0], group=group)
        declarations = gathered
    if any(names != order for names, _, _ in declarations):
        raise ValueError(f"Loss pool order differs across data-parallel ranks: {declarations}")
    if any(columns == -1 for _, _, columns in declarations):
        raise ValueError(f"{ACTION_POOL_KEY} must be a [B] or [B,K] tensor on every participating rank")
    sizes = [size for _, explicit, columns in declarations for size in (explicit, columns) if size is not None]
    if order is not None:
        if (not isinstance(order, tuple) or not all(isinstance(name, str) and name for name in order)
                or len(set(order)) != len(order)):
            raise ValueError("action_loss_pool_order must be a tuple of distinct non-empty names")
        sizes.append(len(order))
    if (any(type(size) is not int or size < 0 for size in sizes) or len(set(sizes)) > 1
            or any(columns == 0 and names is None and explicit is None for names, explicit, columns in declarations)):
        raise ValueError(f"action_loss_pool_count disagrees with pool order or membership: {declarations}")
    return sizes[0] if sizes else 1


def _align_action_pools(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
) -> dict[str, Any]:
    """Use the agreed training columns or a deterministic local order for evaluation."""
    order = sample.get("action_loss_pool_order")
    count = sample.get(ACTION_POOL_COUNT_KEY)
    membership = sample.get(ACTION_POOL_KEY)
    width = None
    if membership is not None:
        # Include malformed widths in the initial exchange so all ranks fail together.
        width = -1
        if isinstance(membership, Tensor) and membership.ndim in (1, 2):
            width = 1 if membership.ndim == 1 else membership.shape[1]
    group = resolve_loss_group(model.core.loss_process_group, training=model.training)
    synchronize = group is not None and dist.is_available() and dist.is_initialized()
    schema = model._action_pool_schema
    if model.training and schema is not None and schema[0] is group and schema[1] == synchronize:
        _, _, expected, size = schema
    else:
        size = _pool_count(order, count, width, synchronize=synchronize, group=group)
        expected = order
        if model.training:
            model._action_pool_schema = (group, synchronize, expected, size)
        elif order is not None:
            expected = tuple(sorted(order))
    if count is not None and (type(count) is not int or count != size):
        raise ValueError(f"action_loss_pool_count must match the agreed count {size}, got {count!r}")
    if width is not None and width != size:
        raise ValueError(f"{ACTION_POOL_KEY} requires a tensor with {size} configured columns")
    result = dict(sample)
    result[ACTION_POOL_COUNT_KEY] = size
    if order != expected:
        if (expected is None or not isinstance(order, tuple) or len(order) != size
                or set(order) != set(expected)):
            raise ValueError(f"action_loss_pool_order changed from {expected} to {order}")
        result["action_loss_pool_order"] = expected
        if membership is not None and size > 1:
            # A new loader may enumerate the same families in a different order.
            result[ACTION_POOL_KEY] = membership[:, [order.index(name) for name in expected]]
    return result


def prepare_internw0_sample(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
    device: torch.device,
) -> Mapping[str, Any]:
    """Validate action-loss pools and materialize any online VLM cache misses."""
    misses = sample.get("vlm_miss_indices") is not None
    if model.training or sample.get("action_loss_pool_order") is not None:
        sample = _align_action_pools(model, sample)
    elif misses:
        sample = dict(sample)
    if "vlm" not in model.spec.stream("action").cross_kv_slots:
        if misses or any(sample.get(key) is not None for key in _VLM_CACHE_KEYS):
            raise ValueError("VLM cache input requires action_vlm_context_width in the model config")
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
    if action.ndim != 3:
        raise ValueError("action must match geometry [B,action_horizon,action_dim]")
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
            if pixels.ndim != 5:
                raise ValueError(f"{key} must have shape [B,C,T,H,W], got {tuple(pixels.shape)}")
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
    if len(memories) != geometry.prefix_latent_frames:
        raise ValueError("InternW0 memory segments must match the declared latent prefix")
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

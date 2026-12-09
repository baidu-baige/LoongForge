# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta declarative preprocessing hooks and spec checks.

Every function here is referenced by an ``InternW0DeltaArchModel`` class
attribute rather than called from an overridden method, matching
``factory/vpp2/preprocess.py``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from ...diffusion.loss import validate_pool_order
from ...spec.world import WorldModelSpec
from ...streams.conditions import ConditionSpec
from ..base import resolve_dtype
from .spec import INTERNW0_CONDITION_FRAMES, SEMANTIC_TEACHER_LAYER, delta_token_slice

if TYPE_CHECKING:
    from .modeling import InternW0DeltaArchModel

__all__ = [
    "cast_wan_vae_scale",
    "internw0_condition_transform",
    "internw0_target_latents",
    "materialize_vlm_batch",
    "prepare_internw0_sample",
    "validate_internw0_spec",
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


def cast_wan_vae_scale(vae: Any, cfg: Any) -> Any:
    """Cast Wan VAE scaling stats before taking the reciprocal, matching community parity."""
    dtype = resolve_dtype(cfg.dtype)
    vae.mean = vae.mean.to(dtype=dtype)
    vae.std = vae.std.to(dtype=dtype)
    vae.scale = [vae.mean, 1.0 / vae.std]
    return vae


def validate_internw0_spec(spec: WorldModelSpec) -> None:
    """Check InternW0-Delta invariants on the built spec before training starts."""
    video = spec.stream("video")
    scope = video.token_timestep
    if scope is None or scope.clean_prefix != INTERNW0_CONDITION_FRAMES:
        raise ValueError(
            f"InternW0 training requires anchor/recent/current (clean_prefix={INTERNW0_CONDITION_FRAMES})"
        )
    needs_teacher = any(loss.name == "semantic_future" for loss in spec.losses)
    if needs_teacher and video.num_layers <= SEMANTIC_TEACHER_LAYER:
        raise ValueError(f"semantic_future requires video capture layer {SEMANTIC_TEACHER_LAYER}")
    delta_slice = delta_token_slice(spec.geometry)
    if spec.build_layout().range_of("video").length != delta_slice.stop:
        raise ValueError("InternW0 training requires the static video.delta segment")


def _validate_vlm_width(width: int):
    def check(encoder: nn.Module) -> None:
        if int(encoder.context_dim) != width:
            raise ValueError(
                f"Online VLM hidden width {encoder.context_dim} does not match action width {width}"
            )

    return check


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

    The model shell passes a sample dictionary and a rank-local frozen VLM
    encoder returning ``(context, mask)``. Already encoded rows are complete,
    regardless of their cache-hit flag.
    """
    indices = batch.get("vlm_miss_indices")
    if indices is None:
        return
    if width is None:
        raise ValueError("Online VLM misses require action_vlm_context_width")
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
    context, mask = batch.get("vlm_context_cache"), batch.get("vlm_mask_cache")
    if not isinstance(context, Tensor) or context.ndim != 3 or context.shape[-1] != width:
        raise ValueError("Online VLM cache placeholders must have shape [B,L,D]")
    if not isinstance(mask, Tensor) or mask.shape != context.shape[:2]:
        raise ValueError("Online VLM cache placeholder masks must have shape [B,L]")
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
    batch["vlm_context_cache"] = combined
    batch["vlm_mask_cache"] = combined_mask
    for key in _MISS_FIELDS:
        batch.pop(key, None)


def prepare_internw0_sample(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
    device: torch.device,
) -> Mapping[str, Any]:
    """Validate action-loss pools and materialize any online VLM cache misses."""
    pool_order = sample.get("action_loss_pool_order")
    pool_count = getattr(model, "_validated_action_pool_count", None)
    if model.training and pool_order is not None and pool_count is None:
        pool_count = validate_pool_order(pool_order, model.core.loss_process_group)
        model._validated_action_pool_count = pool_count
    copied = False
    if pool_count is not None and "action_loss_pool_count" not in sample:
        sample = dict(sample)
        sample["action_loss_pool_count"] = pool_count
        copied = True
    if sample.get("vlm_miss_indices") is not None:
        if not copied:
            sample = dict(sample)
        width = (
            model.spec.condition("vlm").width
            if "vlm" in model.spec.stream("action").cross_kv_slots
            else None
        )
        encoder = (
            None
            if width is None
            else model.get_lazy_tower(
                "vlm",
                device=device,
                dtype=model._dtype,
                validator=_validate_vlm_width(width),
            )
        )
        with torch.autocast(device_type=device.type, enabled=False):
            materialize_vlm_batch(
                sample,
                encoder=encoder,
                width=width,
                device=device,
                dtype=model._dtype,
            )
    return sample


def _validate_vlm_cache(
    model: InternW0DeltaArchModel,
    sample: Mapping[str, Any],
    *,
    batch_size: int,
) -> None:
    """Check cached VLM tensors against the recipe's action conditioning slot."""
    uses_vlm = "vlm" in model.spec.stream("action").cross_kv_slots
    hits = sample.get("vlm_cache_hit_mask")
    if uses_vlm:
        context = model._require(sample, "vlm_context_cache")
        mask = model._require(sample, "vlm_mask_cache")
        if context.ndim != 3 or context.shape[0] != batch_size:
            raise ValueError("vlm_context_cache must have shape [B,L,D] for the full batch")
        if mask.ndim != 2 or tuple(mask.shape) != tuple(context.shape[:2]):
            raise ValueError("vlm_mask_cache must have shape [B,L] matching vlm_context_cache")
        if hits is not None and (not isinstance(hits, Tensor) or hits.shape != (batch_size,)):
            raise ValueError("vlm_cache_hit_mask must have shape [B] for the full batch")
    elif any(sample.get(key) is not None for key in _VLM_CACHE_KEYS):
        raise ValueError("VLM cache input requires action_vlm_context_width in the model config")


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
        model.vae.eval()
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
    frames, height, width = geometry.latent_grid
    if (window.ndim != 5
            or tuple(window.shape[1:]) != (geometry.latent_channels, frames - 2, height, width)):
        raise ValueError("video latents must contain the window, excluding anchor/recent")
    for key, value in zip(_LATENT_SEGMENT_KEYS[1:], memories):
        if tuple(value.shape) != (window.shape[0], geometry.latent_channels, 1, height, width):
            raise ValueError(f"{key} must have shape [B,C,1,H,W] matching the window")
    video_latents = torch.cat((*memories, window), dim=2)
    _validate_vlm_cache(model, sample, batch_size=video_latents.shape[0])
    return video_latents


def internw0_condition_transform(
    model: InternW0DeltaArchModel,
    cond_spec: ConditionSpec,
    value: Tensor,
    sample: Mapping[str, Any],
    device: torch.device,
) -> Tensor:
    """Mask padded proprio dimensions before slicing the first action step."""
    del model
    if cond_spec.name != "proprio":
        return value[:, 0, :] if cond_spec.encoder is not None and value.ndim == 3 else value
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
    if value.ndim == 3:
        value = value[:, 0, :]
    return value

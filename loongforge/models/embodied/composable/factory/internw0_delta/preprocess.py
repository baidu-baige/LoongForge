# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta batch sources, noising and attention masks.

``VIDEO_SOURCE`` assembles the video stream's three latent segments. The
attention hook combines batch padding with the stream layout after noising.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from loongforge.models.embodied.input_masks import MaskInputs, mask_columns

from ...geometry.layout import TokenLayout
from ...geometry.spec import GeometrySpec
from ...spec.batch_inputs import BatchInputs, DeclaresBatchInputs
from ...streams.conditions import FeaturePadMask
from ...streams.source_cache import CachedSourceRows
from ...streams.sources import BatchSource, SourceContext, encode_latents
from ...visibility.mask import pack_key_masks

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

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
    "PROPRIO_VALUE_MASK",
    "VIDEO_SOURCE",
    "VIDEO_VALUE_MASK",
    "VLM_SOURCE_CACHE",
]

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


@dataclass(frozen=True)
class _ActionValueMask(DeclaresBatchInputs):
    """Action-cell validity from step padding, explicit cell masks and dimension padding."""

    @property
    def batch_inputs(self) -> BatchInputs:
        return tuple((key, torch.bool) for key in (ACTION_PAD_KEY, ACTION_VALID_KEY, ACTION_DIM_PAD_KEY))

    def __call__(self, batch: Mapping[str, Any], raw: Tensor) -> Tensor | None:
        return _action_valid(batch, raw)


@dataclass(frozen=True)
class _VideoValueMask(DeclaresBatchInputs):
    """Video pixel validity from the spatial canvas mask."""

    @property
    def batch_inputs(self) -> BatchInputs:
        return ((VIDEO_CANVAS_KEY, torch.bool),)

    def __call__(self, batch: Mapping[str, Any], raw: Tensor) -> Tensor | None:
        return _video_valid(batch, raw)


ACTION_VALUE_MASK = _ActionValueMask()
VIDEO_VALUE_MASK = _VideoValueMask()
# Both the text and the action VLM slot read the shared proprio field.
PROPRIO_VALUE_MASK = FeaturePadMask("proprio_dim_is_pad")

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


@dataclass(frozen=True)
class _InternW0AttentionMasks(DeclaresBatchInputs):
    """L1 key and query masks from memory, window, canvas and action padding."""

    @property
    def batch_inputs(self) -> BatchInputs:
        return (
            *((key, torch.bool) for key in _MEMORY_FRAME_PAD_KEYS),
            (VIDEO_FRAME_PAD_KEY, torch.bool),
            *VIDEO_VALUE_MASK.batch_inputs,
            *ACTION_VALUE_MASK.batch_inputs,
        )

    def __call__(
        self,
        batch: Mapping[str, Any],
        spec: WorldModelSpec,
        layout: TokenLayout,
        clean_streams: Mapping[str, Tensor],
    ) -> tuple[Tensor | None, Mapping[str, Tensor]]:
        return _internw0_attention_masks(batch, spec, layout, clean_streams)


ATTENTION_MASKS = _InternW0AttentionMasks()


VLM_SOURCE_CACHE = CachedSourceRows(
    indices_key="vlm_miss_indices",
    images_key="vlm_miss_images",
    view_mask_key="vlm_miss_view_valid_mask",
    prompts_key="vlm_miss_prompts",
    view_names_key="vlm_miss_view_names",
    hit_key="vlm_cache_hit_mask",
    encoder_hint=" (set model.action_vlm_encoder.model_path)",
)


@dataclass(frozen=True)
class _VideoSegments(BatchSource):
    """Replay cached video segments or VAE-encode the three raw segments.

    The tower is optional: a cache-only spec declares no VAE and reads the
    three latent fields.
    """

    def __call__(self, ctx: SourceContext) -> Tensor:
        sample = ctx.sample
        device = ctx.device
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
            window, *memories = (ctx.require(key).to(device=device, dtype=ctx.dtype) for key in _LATENT_SEGMENT_KEYS)
        elif all(present_raw):
            if not ctx.declares_tower:
                raise ValueError("InternW0 data.require_vae_cache requires all three latent segments")
            encoded = []
            for key in _RAW_SEGMENT_KEYS:
                pixels = ctx.require(key).to(device=device, dtype=ctx.dtype)
                if key != "video" and pixels.ndim == 4:
                    pixels = pixels.unsqueeze(2)
                encoded.append(encode_latents(ctx, pixels))
            window, *memories = encoded
        else:
            raise ValueError(
                "InternW0 requires either raw video/memory inputs or the three "
                "latent-cache fields"
            )

        geometry = ctx.geometry
        _, height, width = geometry.latent_grid
        expected = (geometry.latent_channels, geometry.window_latent_frames, height, width)
        if window.ndim != 5 or tuple(window.shape[1:]) != expected:
            raise ValueError("video latents must contain the window, excluding anchor/recent")
        for key, value in zip(_LATENT_SEGMENT_KEYS[1:], memories):
            if tuple(value.shape) != (window.shape[0], geometry.latent_channels, 1, height, width):
                raise ValueError(f"{key} must have shape [B,C,1,H,W] matching the window")
        return torch.cat((*memories, window), dim=2)


VIDEO_SOURCE = _VideoSegments()

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Declarative paired VAP topology, visibility and batch dependencies."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import torch

from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import DiffusionSpec
from ...diffusion.timesteps import TimestepSampler, UniformShift
from ...geometry import GeometrySpec, Phase, SegmentRange, TokenLayout
from ...heads import AdaLNLinearHead, HeadSpec, HiddenStateRef
from ...losses import LossSpec
from ...spec.core import Spec, register_provider
from ...spec.overrides import StreamShift, reject_config, resolve_diffusion, resolve_scalars
from ...spec.pairs import pairs
from ...spec.world import WorldModelSpec
from ...streams import AttentionGroup, ConditionSpec, InjectionKind
from ...streams.blocks import QwenTextEncoder
from ...streams.blocks.paired_streams import (
    ChunkedActionStream, PairedModality, PairedVideoTextStream,
)
from ...streams.blocks.wan_dit import FP32RMSNorm, RMSNorm
from ...streams.kernels import tiled_block64_flex
from ...streams.towers import build_wan_vae
from ...visibility.combine import Visibility
from ..families.video_stream_specs import _video_action_streams
from .config import (
    CAMERA_ID_VOCAB_SIZE, MEMORY_GRID, MEMORY_TOKENS_PER_SLOT, VAP_VIEWS, PtfConfig,
    resolve_vap_geometry, validate_vap_geometry,
)
from .noising import ACTION_REDUCER, CHUNK_AXIS, CHUNK_RNG, PairedNoising, PairedStagedLoss, Role
from .preprocess import PairedActions, PairedVisibility, PrefixAttentionMasks, PromptFeatures, VideoWindows

__all__ = ["VapLayoutTransform"]


@dataclass(frozen=True)
class VapLayoutTransform:
    """Extend the single-camera token labels in physical I-A0-V0-A1-V1 order."""

    text_capacity: int
    memory_slots: int
    robust_a0: bool

    @cached_property
    def action_blocks(self) -> tuple[tuple[int, Role], ...]:
        """Physical order for the two action chunks, with a separate A0 prefix when perturbed."""
        extra = ((0, Role.ROBUST),) if self.robust_a0 else ()
        return ((0, Role.CLEAN), *extra, (0, Role.NOISY), (1, Role.CLEAN), (1, Role.NOISY))

    def prefix_range(self, steps: int) -> tuple[int, int]:
        """Select the A0 branch that receives the locked embedding dropout."""
        branch = Role.ROBUST if self.robust_a0 else Role.CLEAN
        start = self.action_blocks.index((0, branch)) * steps
        return start, start + steps

    def __call__(self, layout: TokenLayout) -> TokenLayout:
        if layout.stream_names != ("video_text", "action"):
            raise ValueError("VAP requires streams in (video_text, action) order")
        video, action = layout.segments
        height = int(layout.labels_of("row").max()) + 1
        width = int(layout.labels_of("col").max()) + 1
        initial = torch.arange(height * width).repeat(VAP_VIEWS)
        v0, v1 = torch.arange(height * width, video.length).reshape(2, -1).repeat(1, VAP_VIEWS)
        steps = torch.arange(action.start, action.stop).reshape(2, -1)
        blocks = self.action_blocks
        windows = (initial, v0, v0, v1)
        source = torch.cat((*windows, *(steps[chunk] for chunk, _ in blocks)))

        memory_tokens = self.memory_slots * MEMORY_TOKENS_PER_SLOT
        prefix = self.text_capacity + memory_tokens
        first_future = prefix + initial.numel()
        noisy_start = first_future + v0.numel()
        video_end = noisy_start + v0.numel() + v1.numel()
        stop = prefix + source.numel()
        segments = (SegmentRange("video_text", 0, video_end), SegmentRange("action", video_end, stop))
        labels = {}
        for name, value in layout.labels:
            fill = 0 if name in ("stream_id", "is_padding") else -1
            labels[name] = torch.cat((value.new_full((prefix,), fill), value[source]))
        memory = slice(self.text_capacity, prefix)
        # A pooled memory patch keeps the spatial center of its source bin.
        rows, cols = MEMORY_GRID
        cells = torch.arange(memory_tokens) % (rows * cols)
        labels["row"][memory] = (2 * (cells // cols) + 1) * height // (2 * rows)
        labels["col"][memory] = (2 * (cells % cols) + 1) * width // (2 * cols)

        # Memory uses the first view. Text and actions have no camera.
        view = torch.full((stop,), -1, dtype=torch.long)
        view[memory] = 0
        cameras = torch.arange(VAP_VIEWS)
        view[prefix:video_end] = torch.cat([cameras.repeat_interleave(w.numel() // VAP_VIEWS) for w in windows])
        labels["view"] = view

        modality = torch.full((stop,), PairedModality.VIDEO, dtype=torch.long)
        modality[:self.text_capacity] = PairedModality.TEXT
        modality[memory] = PairedModality.MEMORY
        modality[video_end:] = PairedModality.ACTION

        stage = torch.full((stop,), -1, dtype=torch.long)
        role = torch.full_like(stage, Role.CONDITION)
        stage[first_future:noisy_start + v0.numel()] = 1
        stage[noisy_start + v0.numel():video_end] = 3
        role[first_future:noisy_start] = Role.CLEAN
        role[noisy_start:video_end] = Role.NOISY
        for i, (chunk, branch) in enumerate(blocks):
            start = video_end + i * steps.size(1)
            span = slice(start, start + steps.size(1))
            stage[span] = 2 * chunk
            role[span] = branch
        # V0c is a conditioning copy of a future frame. Only V0n and V1n feed the video head.
        phase = torch.full_like(stage, -1)
        phase[noisy_start:video_end] = Phase.FUTURE
        phase[video_end:] = Phase.ACTION
        # The public history rule already uses "role" for a binary history flag.
        # A0n/V0n and A1n/V1n use independent draws on the same two-slot axis.
        labels["ptf_chunk"] = torch.where(role == Role.NOISY, stage // 2, -1)
        labels.update(modality=modality, stage=stage, ptf_role=role, phase=phase)
        return TokenLayout(segments, pairs(labels))


@dataclass(frozen=True)
class _VapDiffusion:
    video_text: StreamShift = StreamShift(shift=5.0)
    action: StreamShift = StreamShift(shift=1.0)


@register_provider("wall_wm_2_0_vap")
def _wall_wm_2_0_vap(config: Any = None, *, geometry: Mapping[str, Any] | GeometrySpec | None = None,
                     diffusion: Mapping[str, Any] | None = None, text_capacity: int = 64,
                     video_frames_per_chunk: int | None = None, action_steps_per_chunk: int | None = None,
                     memory_slots: int = 0, robust_a0: bool = False, text_feature_hidden_dim: int = 4096,
                     rope_axes_dim: tuple[int, ...] = (8, 36, 42, 42), ptf: PtfConfig = PtfConfig(),
                     action_loss_dimension_weights: tuple[float, ...] = (),
                     online_text: bool = False, tiled_flex_64: bool = False, **scalars: int) -> WorldModelSpec:
    """Resolve the geometry before deriving physical supervision ranges."""
    name = "wall_wm_2_0_vap"
    reject_config(name, config)
    if isinstance(geometry, GeometrySpec):
        if video_frames_per_chunk is not None or action_steps_per_chunk is not None:
            raise ValueError("Cannot override chunk lengths on a resolved VAP geometry")
        grid = geometry
    else:
        grid = resolve_vap_geometry(
            geometry, video_frames_per_chunk=16 if video_frames_per_chunk is None else video_frames_per_chunk,
            action_steps_per_chunk=32 if action_steps_per_chunk is None else action_steps_per_chunk)
    validate_vap_geometry(grid, memory_slots)
    if type(text_capacity) is not int or text_capacity <= 0 or type(robust_a0) is not bool:
        raise ValueError("Expected a positive text_capacity and boolean robust_a0")
    if type(tiled_flex_64) is not bool:
        raise ValueError("tiled_flex_64 must be a boolean")
    if type(text_feature_hidden_dim) is not int or text_feature_hidden_dim <= 0:
        raise ValueError("text_feature_hidden_dim must be a positive integer")
    if len(rope_axes_dim) != 4 or any(type(d) is not int or d <= 0 or d % 2 for d in rope_axes_dim):
        raise ValueError("rope_axes_dim needs four positive even axis widths")
    defaults = {"video_text_residual_width": 3072, "video_text_ffn_width": 14336,
                "action_residual_width": 1024, "action_ffn_width": 4779}
    for stream in ("video_text", "action"):
        defaults.update({f"{stream}_num_layers": 30, f"{stream}_num_heads": 24, f"{stream}_head_dim": 128})
    sizes = resolve_scalars(name, defaults, scalars, frozenset(defaults))
    if any(type(n) is not int or n <= 0 for n in sizes.values()):
        raise ValueError("VAP stream widths, head counts and layer counts must be positive integers")
    for key in ("num_heads", "head_dim"):
        if sizes[f"video_text_{key}"] != sizes[f"action_{key}"]:
            raise ValueError(f"VAP joint streams must share {key}")
    if sum(rope_axes_dim) != sizes["video_text_head_dim"]:
        raise ValueError("rope_axes_dim must sum to head_dim")

    text_slot = "text"
    text_encoder = Spec(QwenTextEncoder, {"text_slot": text_slot}) if online_text else None
    video_impl = Spec(PairedVideoTextStream, dict(
        axes=rope_axes_dim, qk_norm_cls=FP32RMSNorm, text_slot=text_slot,
        camera_vocab_size=CAMERA_ID_VOCAB_SIZE, memory_grid=MEMORY_GRID))
    layout = VapLayoutTransform(text_capacity, memory_slots, robust_a0)
    action_impl = Spec(ChunkedActionStream, dict(
        axes=rope_axes_dim, qk_norm_cls=RMSNorm, prefix_range=layout.prefix_range(grid.action_video_freq_ratio)))
    video, action = _video_action_streams(
        video_impl=video_impl, action_impl=action_impl, cross_kv_slots=(),
        **{key.replace("video_text_", "video_"): value for key, value in sizes.items()})
    video = replace(
        video, name="video_text", raw_ndim=6, source_key="video", source=VideoWindows(memory_slots),
        source_encoder=Spec(build_wan_vae, {"strict": True, "batch_encode": True, "fp32_channel_norm": True}))
    action = replace(action, source=PairedActions(dimension_weights=action_loss_dimension_weights))
    rule = Visibility(PairedVisibility(robust_a0), "paired_ivava")
    shifts = resolve_diffusion(name, _VapDiffusion(), diffusion)
    return WorldModelSpec(
        model_type=name, geometry=grid, layout_transform=layout,
        staged_loss=PairedStagedLoss(ptf.ar_loss_scale),
        attention_backend="flex" if tiled_flex_64 else "dense",
        attention_block_size=64 if tiled_flex_64 else None,
        flex_kernel=tiled_block64_flex if tiled_flex_64 else None,
        attention_groups=(AttentionGroup((video, action), video.num_layers),),
        visibility=pairs({"video_text": rule, "action": rule}),
        attention_masks=PrefixAttentionMasks(text_capacity, memory_slots),
        conditions=(ConditionSpec(text_slot, InjectionKind.CONCAT_TOKENS, targets=("video_text",),
                                  source_key="text_hidden", width=text_feature_hidden_dim,
                                  source_encoder=text_encoder, source_cache=PromptFeatures(),
                                  token_capacity=text_capacity,
                                  mask_key="text_valid", require_mask=True),),
        diffusion=DiffusionSpec(
            timesteps=pairs({
                "video_text": TimestepSampler(UniformShift(shifts.video_text.shift), CHUNK_AXIS, CHUNK_RNG),
                "action": TimestepSampler(UniformShift(shifts.action.shift), CHUNK_AXIS, CHUNK_RNG),
            }),
            schedule=RectifiedFlow(num_train_timesteps=1000), joint_noising=PairedNoising(layout, ptf)),
        heads=(
            HeadSpec("video_flow", Spec(AdaLNLinearHead),
                     HiddenStateRef("video_text", phase=Phase.FUTURE),
                     output_width=math.prod(grid.patch_size) * grid.latent_channels,
                     needs_timestep_embedding=True),
            HeadSpec("action_flow", Spec(AdaLNLinearHead), HiddenStateRef("action"),
                     output_width=grid.action_dim, needs_timestep_embedding=True),
        ),
        losses=(
            LossSpec("video_flow", head="video_flow"),
            LossSpec("action_flow", head="action_flow", reducer=ACTION_REDUCER),
        ),
    )

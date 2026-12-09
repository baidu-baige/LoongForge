# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``internw0_delta`` provider: four base training objectives.

Its two streams match the dual-stream WAN family defaults field by field.
Track distillation belongs to a separate recipe. Delta queries occupy a
static appended region of the video stream.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...diffusion.loss import (
    Bsmntw,
    CosineDistance,
    FrameDeltaTarget,
    LossMaskSpec,
    LossSpec,
    MaskedMean,
    PooledMaskedMean,
    TimestepThresholdGate,
    TokenMeanSquaredError,
)
from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import DiffusionSpec, StreamNoisingSpec
from ...diffusion.stepping import EulerSampler, UniformSteps
from ...diffusion.timesteps import TimestepSampler, UniformShift
from ...geometry import GeometrySpec
from ...heads.flow import build_flow_head
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...layout import TokenLayout
from ...spec.core import Spec, register_provider
from ...spec.overrides import (StreamShift, reject_config, resolve_diffusion,
                               resolve_geometry, resolve_scalars)
from ...spec.world import WorldModelSpec
from ...streams.blocks import ActionStream, WanDeltaVideoStream, build_qwen_vl_encoder
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.encoders import TypedTokenEncoder, linear_token_encoder
from ...streams.engine import AttentionGroup
from ...streams.spec import TokenTimestep
from ...visibility.combine import Visibility
from ...visibility.mask import AttentionMasks, latent_canvas_valid, patch_canvas_valid
from ...visibility.phases import CONDITION, REAL_VIDEO, Phase, phase_labels
from ...visibility.rules import frame_causal, label_edge, same_stream
from ..families.dual_stream_wan_stream_specs import STREAM_SCALAR_KEYS, _dual_stream_wan_streams

__all__ = ["INTERNW0_CONDITION_FRAMES", "SEMANTIC_TEACHER_LAYER", "delta_token_slice"]

INTERNW0_CONDITION_FRAMES = 3
SEMANTIC_TEACHER_LAYER = 20

_INTERNW0_DELTA_STREAM_SCALARS: dict[str, int] = {}
"""InternW0-Delta's two streams match the family defaults field by field."""

_VIDEO_FRAME_MASK = LossMaskSpec("image_is_pad", unit="video_frame")
_ACTION_CELL_MASK = LossMaskSpec(
    "action_is_pad", valid_key="action_mask", dim_pad_key="action_dim_is_pad",
)
_ATTENTION_MASK_KEYS = (
    "image_is_pad",
    "memory_video_anchor_is_pad",
    "memory_video_recent_is_pad",
    "action_mask",
    "action_is_pad",
)


def _video_canvas_mask(batch: Mapping[str, Any], video: Tensor) -> Tensor | None:
    """Project the pixel canvas validity mask to a broadcastable ``[B,1,1,H,W]`` mask."""
    spatial = latent_canvas_valid(batch, video)
    return None if spatial is None else spatial[:, None, None]


def _action_cell_valid(batch: Mapping[str, Any], action: Tensor) -> Tensor | None:
    """Resolve combined ``[B,T,D]`` action cell validity, or ``None`` when unmasked."""
    return _ACTION_CELL_MASK.valid(batch, action, stream="action")


def _internw0_future_valid(
    batch: Mapping[str, Any],
    *,
    batch_size: int,
    future_frames: int,
    temporal_stride: int,
    device: torch.device,
) -> Tensor:
    """Fold pixel-level ``image_is_pad`` onto future latent frames ``[B, future_frames]``."""
    window = torch.empty((batch_size, 1, future_frames + 1, 1, 1), device=device)
    padded = _VIDEO_FRAME_MASK.padded(
        batch, window, stream="video", temporal_stride=temporal_stride,
    )
    if padded is None:
        return torch.ones((batch_size, future_frames), dtype=torch.bool, device=device)
    return ~padded[:, 1:]


@dataclass(frozen=True)
class _InternW0VideoLossMask:
    """Per-term L3 loss mask combining ``image_is_pad`` and ``video_spatial_valid_mask``."""

    mode: Literal["video", "future_delta", "semantic_future"]
    future_frames: int
    latent_hw: tuple[int, int]
    patch_size: tuple[int, int]
    batch_keys: tuple[str, ...] = ("image_is_pad", "video_spatial_valid_mask")

    def valid(
        self,
        batch: Mapping[str, Any],
        raw: Tensor,
        *,
        stream: str,
        temporal_stride: int = 1,
    ) -> Tensor:
        del stream
        future_valid = _internw0_future_valid(
            batch,
            batch_size=raw.shape[0],
            future_frames=self.future_frames,
            temporal_stride=temporal_stride,
            device=raw.device,
        )
        if self.mode == "video":
            spatial = latent_canvas_valid(batch, raw)
            valid = future_valid[:, None, :, None, None].expand_as(raw)
            return valid if spatial is None else valid & spatial[:, None, None]
        spatial = latent_canvas_valid(batch, raw, spatial_size=self.latent_hw)
        token_valid = None if spatial is None else patch_canvas_valid(spatial, self.patch_size)
        tokens_per_frame = (
            (self.latent_hw[0] // self.patch_size[0])
            * (self.latent_hw[1] // self.patch_size[1])
        )
        delta_valid = future_valid[:, :, None].expand(-1, -1, tokens_per_frame)
        if token_valid is not None:
            delta_valid = delta_valid & token_valid[:, None]
        if self.mode == "future_delta":
            return delta_valid.flatten(1)
        return delta_valid[:, -1]


def _internw0_attention_masks(
    batch: Mapping[str, Any],
    spec: WorldModelSpec,
    layout: TokenLayout,
    clean_streams: Mapping[str, Tensor],
) -> AttentionMasks:
    """Build InternW0-Delta per-batch L1 attention key and query validity masks."""
    del layout
    video = clean_streams["video"]
    action = clean_streams["action"]
    geometry = spec.geometry

    spatial = latent_canvas_valid(batch, video)
    token_valid = (
        None if spatial is None else patch_canvas_valid(spatial, geometry.patch_size[1:])
    )
    if (
        token_valid is None
        and all(batch.get(name) is None for name in _ATTENTION_MASK_KEYS)
    ):
        return AttentionMasks()

    size = video.shape[0]
    valid = torch.ones((size, 1), device=video.device, dtype=torch.bool)
    memory_valid = []
    for name in ("memory_video_anchor_is_pad", "memory_video_recent_is_pad"):
        pad = batch.get(name)
        if isinstance(pad, Tensor) and pad.shape == (size,):
            pad = pad.unsqueeze(1)
        if pad is not None and (not isinstance(pad, Tensor) or pad.shape != (size, 1)):
            raise ValueError(f"{name} must have shape [B] or [B,1]")
        memory_valid.append(valid if pad is None else ~pad.to(valid))
    image_pad = batch.get("image_is_pad")
    current = valid if image_pad is None else ~image_pad[:, :1].to(valid)
    future_valid = _internw0_future_valid(
        batch,
        batch_size=size,
        future_frames=video.shape[2] - INTERNW0_CONDITION_FRAMES,
        temporal_stride=geometry.vae_temporal_stride,
        device=video.device,
    )
    count = geometry.tokens_per_frame
    align = geometry.padded_seq_len - geometry.video_seq_len
    frames = torch.cat((*memory_valid, current, future_valid), dim=1)
    video_keys = torch.cat((
        F.pad(frames.repeat_interleave(count, dim=1), (0, align), value=False),
        valid.expand(-1, count),
    ), dim=1)
    query_valid: dict[str, Tensor] = {}
    if token_valid is not None:
        video_queries = torch.cat((
            F.pad(token_valid.repeat(1, frames.shape[1]), (0, align), value=False),
            token_valid,
        ), dim=1)
        video_keys = video_keys & video_queries
        query_valid = {"video": video_queries}
    if batch.get("action_mask") is not None:
        resolved_action = _action_cell_valid(batch, action)
        action_keys = (
            valid.expand(-1, action.shape[1])
            if resolved_action is None else resolved_action.any(dim=-1)
        )
    else:
        step_pad = batch.get("action_is_pad")
        action_keys = (
            valid.expand(-1, action.shape[1])
            if step_pad is None else ~step_pad.to(valid)
        )
    return AttentionMasks(
        key_valid=torch.cat((video_keys, action_keys), dim=1),
        query_valid=query_valid,
    )


def delta_token_slice(geometry: GeometrySpec) -> slice:
    """Return the static one-frame query range after the real video range."""
    start = geometry.padded_seq_len
    return slice(start, start + geometry.tokens_per_frame)


def _append_delta_tokens(layout: TokenLayout, *, count: int) -> TokenLayout:
    """Extend the video segment with one labelled delta-query frame."""
    return layout.append_stream_tokens(
        "video",
        count,
        label_overrides={"phase": Phase.DELTA, "frame": -1},
        copy_from_prefix=True,
    )


def _internw0_delta_visibility() -> dict[str, Visibility]:
    """Compose InternW0-Delta's frame-attention rules from phase labels.

    Clean video is frame-causal. Future video reads all real video. Delta
    queries read recent, current, and delta tokens. Action queries read all
    clean video, delta tokens, and the action stream.
    """
    return {
        "video": ((label_edge("phase", CONDITION, CONDITION) & frame_causal())
                  | label_edge("phase", REAL_VIDEO, (Phase.FUTURE,))
                  | label_edge("phase", (Phase.RECENT, Phase.CURRENT, Phase.DELTA),
                               (Phase.DELTA,))),
        "action": (same_stream()
                   | label_edge("phase", CONDITION + (Phase.DELTA,), (Phase.ACTION,))),
    }


@dataclass(frozen=True)
class _InternW0DeltaDiffusion:
    """YAML-overridable diffusion parameters for InternW0-Delta (``diffusion.<stream>.shift``)."""

    video: StreamShift = StreamShift(shift=6.0)
    action: StreamShift = StreamShift(shift=1.0)


@register_provider("internw0_delta")
def _internw0_delta(config: Any = None, *,
                    geometry: Mapping[str, Any] | None = None,
                    condition_frames: int = INTERNW0_CONDITION_FRAMES,
                    inference_steps: int = 10,
                    action_width: int = 80,
                    proprio_dim: int = 80,
                    action_vlm_context_width: int | None = None,
                    diffusion: Mapping[str, Any] | None = None,
                    **stream_scalars: Any) -> WorldModelSpec:
    """Build the InternW0-Delta spec; ``--model-name internw0_delta``."""
    reject_config("internw0_delta", config)
    if condition_frames != INTERNW0_CONDITION_FRAMES:
        raise ValueError(
            f"InternW0 training requires anchor/recent/current (clean_prefix={INTERNW0_CONDITION_FRAMES}). "
            f"Got condition_frames={condition_frames}."
        )
    use_vlm = action_vlm_context_width is not None
    if use_vlm and (type(action_vlm_context_width) is not int or action_vlm_context_width <= 0):
        raise ValueError("action_vlm_context_width must be a positive integer")

    scalars = resolve_scalars("internw0_delta",
                              _INTERNW0_DELTA_STREAM_SCALARS, stream_scalars,
                              STREAM_SCALAR_KEYS)
    norm_cls = nn.LayerNorm
    block_params = {"norm_cls": norm_cls, "cross_attn_contiguous_mask": True}
    action_params = {
        **block_params,
        "timestep_first": True,
        "context_proj": {"vlm": "identity"} if use_vlm else {},
    }
    video, action = _dual_stream_wan_streams(
        video_impl=Spec(WanDeltaVideoStream, block_params),
        action_impl=Spec(ActionStream, action_params),
        cross_kv_slots=("vlm",) if use_vlm else ("text",),
        video_cross_kv_slots=("text",),
        video_token_timestep=TokenTimestep(clean_prefix=condition_frames),
        **scalars,
    )
    if video.num_layers <= SEMANTIC_TEACHER_LAYER:
        raise ValueError(
            f"semantic_future requires video capture layer {SEMANTIC_TEACHER_LAYER}. "
            f"Got video.num_layers={video.num_layers}."
        )
    group = AttentionGroup(streams=(video, action),
                           num_layers=video.num_layers)

    # num_frames=17 yields 5 latent frames (anchor 1 + recent 1 + window 3)
    # under Wan2.2 VAE temporal stride 4, matching 5 x 96 = 480 video tokens.
    geometry = resolve_geometry("internw0_delta", dict(
        frame_height=384,
        frame_width=256,
        num_frames=17,
        num_views=1,
        latent_channels=48,
        action_horizon=32,
        action_video_freq_ratio=4,
        action_dim=action_width,
    ), geometry)

    diffusion_values = resolve_diffusion(
        "internw0_delta", _InternW0DeltaDiffusion(), diffusion)
    diffusion = DiffusionSpec(
        timesteps={
            "video": TimestepSampler(UniformShift(shift=diffusion_values.video.shift)),
            "action": TimestepSampler(UniformShift(shift=diffusion_values.action.shift)),
        },
        schedule=RectifiedFlow(num_train_timesteps=1000),
        sampling_gate=UniformSteps(num_steps=inference_steps,
                                   skip=frozenset({"video"})),
        solver=EulerSampler(),
        noise_levels=(0.0, 1.0),
        stream_noising={
            "video": StreamNoisingSpec(frame_start=2, value_mask=_video_canvas_mask),
            "action": StreamNoisingSpec(value_mask=_action_cell_valid),
        },
    )

    delta_tokens = delta_token_slice(geometry)
    future_frames = geometry.latent_grid[0] - condition_frames
    if geometry.patch_size[0] != 1 or future_frames <= 0:
        raise ValueError("future_delta requires spatial patches and future latent frames")
    delta_patch_width = geometry.latent_channels * prod(geometry.patch_size)
    teacher_end = geometry.video_seq_len
    teacher_start = teacher_end - geometry.tokens_per_frame

    latent_hw = geometry.latent_grid[1:]
    spatial_patch = geometry.patch_size[1:]
    losses = (
        LossSpec(
            name="video_flow",
            head="video_flow",
            weight=0.5,
            weight_of=Bsmntw(),
            loss_mask=_InternW0VideoLossMask("video", future_frames, latent_hw, spatial_patch),
            reducer=MaskedMean(distributed=True),
        ),
        LossSpec(
            name="action_flow",
            head="action_flow",
            weight=1.0,
            weight_of=Bsmntw(),
            loss_mask=_ACTION_CELL_MASK,
            reducer=PooledMaskedMean(),
        ),
        LossSpec(
            name="future_delta",
            head="future_delta",
            weight=0.5,
            objective=TokenMeanSquaredError(axis=1),
            target_fn=FrameDeltaTarget(stream="video", frame_start=2),
            loss_mask=_InternW0VideoLossMask("future_delta", future_frames, latent_hw, spatial_patch),
            reducer=MaskedMean(distributed=True),
        ),
        LossSpec(
            name="semantic_future",
            head="semantic_future",
            objective=CosineDistance(eps=1e-6),
            weight=0.1,
            loss_mask=_InternW0VideoLossMask("semantic_future", future_frames, latent_hw, spatial_patch),
            reducer=MaskedMean(distributed=True),
            gate=TimestepThresholdGate("video", 0.5 * diffusion.schedule.num_train_timesteps),
            prediction_range=(delta_tokens.start, delta_tokens.stop),
            target_ref=HiddenStateRef(
                stream="video",
                layer=SEMANTIC_TEACHER_LAYER,
                token_range=(teacher_start, teacher_end),
                detach=True,
            ),
        ),
    )

    heads = (
        HeadSpec(name="video_flow",
                 impl=Spec(build_flow_head, {"form": "patch_flow", "token_range": (0, geometry.video_seq_len),
                                             "norm_cls": norm_cls}),
                 source=HiddenStateRef(stream="video"),
                 output_width=geometry.latent_channels,
                 needs_timestep_embedding=True),
        HeadSpec(name="action_flow",
                 impl=Spec(build_flow_head, {"form": "linear"}),
                 source=HiddenStateRef(stream="action"),
                 output_width=geometry.action_dim),
        HeadSpec(name="future_delta",
                 impl=Spec(build_flow_head, {"form": "norm_linear", "output_groups": future_frames,
                                             "token_range": (delta_tokens.start, delta_tokens.stop)}),
                 source=HiddenStateRef(stream="video"),
                 output_width=delta_patch_width),
        HeadSpec(name="semantic_future",
                 impl=Spec(build_flow_head, {"form": "identity"}),
                 source=HiddenStateRef(stream="video", layer=8),
                 output_width=video.residual_width),
    )

    text_targets = ("video",) if use_vlm else ("video", "action")
    conditions = (
        ConditionSpec(name="text", kind=InjectionKind.CROSS_ATTENTION,
                      targets=text_targets, width=4096,
                      source_key="context", mask_key="context_mask"),
        ConditionSpec(name="proprio", kind=InjectionKind.APPEND_TO_SLOT,
                      targets=text_targets, width=4096, append_to="text",
                      source_width=proprio_dim,
                      encoder=Spec(linear_token_encoder, {"encoder_cls": TypedTokenEncoder}),
                      source_key="proprio"),
    )
    if use_vlm:
        conditions += (
            ConditionSpec(name="vlm", kind=InjectionKind.CROSS_ATTENTION,
                          targets=("action",), width=action_vlm_context_width,
                          source_encoder=Spec(build_qwen_vl_encoder),
                          source_key="vlm_context_cache", mask_key="vlm_mask_cache",
                          require_mask=True),
            ConditionSpec(name="action_proprio", kind=InjectionKind.APPEND_TO_SLOT,
                          targets=("action",), width=action_vlm_context_width,
                          append_to="vlm", source_width=proprio_dim,
                          encoder=Spec(linear_token_encoder, {"encoder_cls": TypedTokenEncoder}), source_key="proprio"),
        )

    return WorldModelSpec(
        model_type="internw0_delta",
        geometry=geometry,
        attention_groups=(group,),
        diffusion=diffusion,
        heads=heads,
        losses=losses,
        conditions=conditions,
        visibility=_internw0_delta_visibility(),
        token_labels=phase_labels(condition_frames=condition_frames, anchor_frames=1),
        layout_transform=partial(_append_delta_tokens, count=geometry.tokens_per_frame),
        attention_masks=_internw0_attention_masks,
        attention_backend="flex",
        attention_block_size=128,
    )

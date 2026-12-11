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
from typing import Any

import torch
from torch import Tensor, nn

from ...batch_inputs import BatchInputHook
from ...diffusion.loss import (
    Bsmntw,
    CosineDistance,
    FrameDeltaTarget,
    LossMaskSpec,
    LossSpec,
    MaskedMean,
    TimestepThresholdGate,
    TokenMeanSquaredError,
    VideoLossMask,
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
from ...streams.blocks import ActionStream, QwenVLEncoder, WanDeltaVideoStream
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.encoders import TypedTokenEncoder, linear_token_encoder
from ...streams.engine import AttentionGroup
from ...streams.spec import TokenTimestep
from ...visibility.combine import Visibility
from ...visibility.mask import (
    AttentionMasks,
    fold_causal_frame_padding,
    latent_canvas_valid,
    mask_columns,
    patch_canvas_valid,
    video_canvas_valid,
    video_token_masks,
)
from ...visibility.phases import CONDITION, REAL_VIDEO, Phase, phase_labels
from ...visibility.rules import frame_causal, label_edge, same_stream
from ..families.dual_stream_wan_stream_specs import STREAM_SCALAR_KEYS, _dual_stream_wan_streams
from .losses import PooledMaskedMean

__all__ = ["INTERNW0_CONDITION_FRAMES", "SEMANTIC_TEACHER_LAYER", "delta_token_slice"]

INTERNW0_CONDITION_FRAMES = 3
SEMANTIC_TEACHER_LAYER = 20

_INTERNW0_DELTA_STREAM_SCALARS: dict[str, int] = {}
"""InternW0-Delta's two streams match the family defaults field by field."""

_VIDEO_FRAME_PAD_KEY = "image_is_pad"
_VIDEO_CANVAS_KEY = "video_spatial_valid_mask"
_MEMORY_FRAME_PAD_KEYS = (
    "memory_video_anchor_is_pad",
    "memory_video_recent_is_pad",
)
_ACTION_PAD_KEY = "action_is_pad"
_ACTION_VALID_KEY = "action_mask"
_ACTION_CELL_MASK = LossMaskSpec(
    _ACTION_PAD_KEY, valid_key=_ACTION_VALID_KEY, dim_pad_key="action_dim_is_pad",
)
_ACTION_CELL_INPUTS = tuple((key, torch.bool) for key in _ACTION_CELL_MASK.batch_keys)
_ATTENTION_MASK_KEYS = (
    _VIDEO_FRAME_PAD_KEY,
    *_MEMORY_FRAME_PAD_KEYS,
    _ACTION_VALID_KEY,
    _ACTION_PAD_KEY,
)


def _internw0_attention_masks(
    batch: Mapping[str, Any],
    spec: WorldModelSpec,
    layout: TokenLayout,
    clean_streams: Mapping[str, Tensor],
) -> AttentionMasks:
    """Combine InternW0-Delta memory/window/action pad flags into L1 attention masks."""
    video, action = clean_streams["video"], clean_streams["action"]
    geometry = spec.geometry

    spatial = latent_canvas_valid(batch, video, key=_VIDEO_CANVAS_KEY)
    token_valid = (
        None if spatial is None else patch_canvas_valid(spatial, geometry.patch_size[1:])
    )
    if (
        token_valid is None
        and all(batch.get(name) is None for name in _ATTENTION_MASK_KEYS)
    ):
        return AttentionMasks()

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
    window_frames = video.shape[2] - len(memory_valid)
    window_pad = fold_causal_frame_padding(
        batch.get(_VIDEO_FRAME_PAD_KEY),
        video,
        key=_VIDEO_FRAME_PAD_KEY,
        stream="video",
        latent_frames=window_frames,
        temporal_stride=geometry.vae_temporal_stride,
    )
    window_valid = ones.expand(-1, window_frames) if window_pad is None else ~window_pad
    frames = torch.cat((*memory_valid, window_valid), dim=1)
    video_keys, video_queries = video_token_masks(
        geometry, frames, token_valid=token_valid, appended_frames=1,
    )
    if batch.get(_ACTION_VALID_KEY) is not None:
        resolved_action = _ACTION_CELL_MASK.valid(batch, action, stream="action")
        action_keys = (
            ones.expand(-1, action.shape[1])
            if resolved_action is None else resolved_action.any(dim=-1)
        )
    else:
        step_pad = batch.get(_ACTION_PAD_KEY)
        action_keys = (
            ones.expand(-1, action.shape[1])
            if step_pad is None
            else ~mask_columns(step_pad, action, key=_ACTION_PAD_KEY, stream="action")
        )
    return AttentionMasks.from_stream_masks(
        layout,
        {"video": video_keys, "action": action_keys},
        query_valid={} if video_queries is None else {"video": video_queries},
    )


def delta_token_slice(geometry: GeometrySpec) -> slice:
    """Return the static one-frame query range after the real video range."""
    start = geometry.padded_seq_len
    return slice(start, start + geometry.tokens_per_frame)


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
            "video": StreamNoisingSpec(
                frame_start=2,
                value_mask=BatchInputHook(
                    partial(video_canvas_valid, key=_VIDEO_CANVAS_KEY),
                    ((_VIDEO_CANVAS_KEY, torch.bool),),
                ),
            ),
            "action": StreamNoisingSpec(
                value_mask=BatchInputHook(
                    partial(_ACTION_CELL_MASK.valid, stream="action"), _ACTION_CELL_INPUTS,
                ),
            ),
        },
    )

    delta_tokens = delta_token_slice(geometry)
    future_frames = geometry.latent_grid[0] - condition_frames
    if geometry.patch_size[0] != 1 or future_frames <= 0:
        raise ValueError("future_delta requires spatial patches and future latent frames")
    delta_patch_width = geometry.latent_channels * prod(geometry.patch_size)
    teacher_end = geometry.video_seq_len
    teacher_start = teacher_end - geometry.tokens_per_frame
    window_frames = future_frames + 1

    losses = (
        LossSpec(
            name="video_flow",
            head="video_flow",
            weight=0.5,
            weight_of=Bsmntw(),
            loss_mask=VideoLossMask(
                geometry, window_frames=window_frames, frame_range=(1, None), output="latent",
            ),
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
            loss_mask=VideoLossMask(
                geometry, window_frames=window_frames, frame_range=(1, None), output="patch",
            ),
            reducer=MaskedMean(distributed=True),
        ),
        LossSpec(
            name="semantic_future",
            head="semantic_future",
            weight=0.1,
            objective=CosineDistance(eps=1e-6),
            loss_mask=VideoLossMask(
                geometry, window_frames=window_frames, frame_range=(-1, None), output="patch",
            ),
            reducer=MaskedMean(distributed=True),
            gate=TimestepThresholdGate("video", 0.5 * diffusion.schedule.num_train_timesteps),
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
                 impl=Spec(build_flow_head, {"form": "patch_flow", "norm_cls": norm_cls}),
                 source=HiddenStateRef(stream="video", token_range=(0, geometry.video_seq_len)),
                 output_width=geometry.latent_channels,
                 needs_timestep_embedding=True),
        HeadSpec(name="action_flow",
                 impl=Spec(build_flow_head, {"form": "linear"}),
                 source=HiddenStateRef(stream="action"),
                 output_width=geometry.action_dim),
        HeadSpec(name="future_delta",
                 impl=Spec(build_flow_head, {"form": "norm_linear", "output_groups": future_frames}),
                 source=HiddenStateRef(stream="video", token_range=(delta_tokens.start, delta_tokens.stop)),
                 output_width=delta_patch_width),
        HeadSpec(name="semantic_future",
                 impl=Spec(build_flow_head, {"form": "identity"}),
                 source=HiddenStateRef(stream="video", layer=8,
                                       token_range=(delta_tokens.start, delta_tokens.stop)),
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
                          source_encoder=Spec(QwenVLEncoder),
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
        layout_transform=partial(
            TokenLayout.append_stream_tokens,
            stream="video",
            count=geometry.tokens_per_frame,
            label_overrides={"phase": Phase.DELTA, "frame": -1},
            copy_from_prefix=True,
        ),
        attention_masks=BatchInputHook(
            _internw0_attention_masks,
            (
                *((key, torch.bool) for key in _MEMORY_FRAME_PAD_KEYS),
                (_VIDEO_FRAME_PAD_KEY, torch.bool),
                (_VIDEO_CANVAS_KEY, torch.bool),
                *_ACTION_CELL_INPUTS,
            ),
        ),
        attention_backend="flex",
        attention_block_size=128,
    )

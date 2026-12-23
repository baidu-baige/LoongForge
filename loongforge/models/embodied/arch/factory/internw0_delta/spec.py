# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``internw0_delta`` provider: four base training objectives.

Its two streams match the dual-stream WAN family defaults field by field.
Track distillation belongs to a separate recipe. Delta queries occupy a
static appended region of the video stream.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import prod
from typing import Any

import torch
from torch import nn

from ...diffusion.loss import Bsmntw, TimestepThresholdGate
from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import DiffusionSpec, StreamNoising
from ...diffusion.stepping import EulerSampler, UniformSteps
from ...diffusion.timesteps import TimestepSampler, UniformShift
from ...geometry.layout import TokenLayout
from ...geometry.phases import CONDITION, REAL_VIDEO, Phase, phase_labels
from ...geometry.spec import GeometrySpec
from ...heads.flow import build_flow_head
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...losses.loss import (
    CosineDistance, FrameDeltaTarget, LossMaskSpec, LossSpec, MaskedMean, PooledMaskedMean,
    TokenMeanSquaredError, VideoLossMask,
)
from ...spec.core import Spec, register_provider
from ...spec.overrides import (StreamShift, reject_config, resolve_diffusion,
                               resolve_geometry, resolve_scalars)
from ...spec.pairs import pairs
from ...spec.world import WorldModelSpec
from ...streams.blocks import ActionStream, QwenVLEncoder, WanVideoStream
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.encoders import TypedTokenEncoder, linear_token_encoder
from ...streams.engine import AttentionGroup
from ...streams.spec import TokenTimestep
from ...visibility.combine import Visibility
from ...visibility.rules import frame_causal, label_edge, same_stream
from ..families.video_stream_specs import STREAM_SCALAR_KEYS, _video_action_streams
from . import preprocess

__all__ = ["INTERNW0_CONDITION_FRAMES", "SEMANTIC_TEACHER_LAYER"]

_MEMORY_FRAMES = 2  # One anchor and one recent frame, each encoded independently.
INTERNW0_CONDITION_FRAMES = _MEMORY_FRAMES + 1
SEMANTIC_TEACHER_LAYER = 20

_INTERNW0_DELTA_STREAM_SCALARS: dict[str, int] = {}
"""InternW0-Delta's two streams match the family defaults field by field."""


@dataclass(frozen=True)
class _AppendDeltaTokens:
    """Append one frame of delta queries while retaining spatial labels."""

    count: int

    def __call__(self, layout: TokenLayout) -> TokenLayout:
        return layout.append_stream_tokens(
            "video", self.count, label_overrides={"phase": Phase.DELTA, "frame": -1})


def _teacher_token_range(geometry: GeometrySpec) -> tuple[int, int]:
    """Select the last real video frame before any alignment slots."""
    return geometry.video_seq_len - geometry.tokens_per_frame, geometry.video_seq_len


def _delta_projection_shape(geometry: GeometrySpec, frame_start: int) -> tuple[int, int]:
    """Return one group per future frame and one channel vector per spatial patch."""
    groups = geometry.latent_grid[0] - frame_start - 1
    return groups, geometry.latent_channels * prod(geometry.patch_size[1:])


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
                    rope_base_dtype: torch.dtype = torch.float64,
                    inference_steps: int = 10,
                    action_width: int = 80,
                    proprio_dim: int = 80,
                    action_vlm_context_width: int | None = None,
                    cached_video_only: bool = False,
                    online_vlm: bool = False,
                    vae_scale_dtype: torch.dtype | None = None,
                    diffusion: Mapping[str, Any] | None = None,
                    **stream_scalars: Any) -> WorldModelSpec:
    """Build the InternW0-Delta spec; ``--model-name internw0_delta``."""
    reject_config("internw0_delta", config)
    use_vlm = action_vlm_context_width is not None

    geometry = resolve_geometry("internw0_delta", dict(
        frame_height=384,
        frame_width=256,
        num_frames=9,
        prefix_latent_frames=_MEMORY_FRAMES,
        num_views=1,
        latent_channels=48,
        action_horizon=32,
        action_video_freq_ratio=4,
        action_dim=action_width,
    ), geometry)

    current_frame = geometry.prefix_latent_frames
    scalars = resolve_scalars("internw0_delta",
                              _INTERNW0_DELTA_STREAM_SCALARS, stream_scalars,
                              STREAM_SCALAR_KEYS)
    norm_cls = nn.LayerNorm
    stream_params = {
        "norm_cls": norm_cls,
        "cross_attn_contiguous_mask": True,
        "timestep_first": True,
    }
    action_params = {
        **stream_params,
        "context_proj": {"vlm": "identity"} if use_vlm else {},
    }
    video, action = _video_action_streams(
        video_impl=Spec(WanVideoStream, {**stream_params, "rope_base_dtype": rope_base_dtype,
                                         "rope_on_device": True}),
        action_impl=Spec(ActionStream, action_params),
        cross_kv_slots=("vlm",) if use_vlm else ("text",),
        video_cross_kv_slots=("text",),
        video_token_timestep=TokenTimestep(clean_prefix=INTERNW0_CONDITION_FRAMES),
        **scalars,
    )
    video = replace(video, source=preprocess.VIDEO_SOURCE)
    if cached_video_only:
        video = replace(video, source_encoder=None)
    elif vae_scale_dtype is not None:
        video = replace(video, source_encoder=video.source_encoder.with_params(scale_dtype=vae_scale_dtype))
    if video.num_layers <= SEMANTIC_TEACHER_LAYER:
        raise ValueError(
            f"semantic_future requires video capture layer {SEMANTIC_TEACHER_LAYER}. "
            f"Got video.num_layers={video.num_layers}."
        )
    group = AttentionGroup(streams=(video, action),
                           num_layers=video.num_layers)

    diffusion_values = resolve_diffusion(
        "internw0_delta", _InternW0DeltaDiffusion(), diffusion)
    diffusion = DiffusionSpec(
        timesteps=pairs({
            "video": TimestepSampler(UniformShift(shift=diffusion_values.video.shift)),
            "action": TimestepSampler(UniformShift(shift=diffusion_values.action.shift)),
        }),
        schedule=RectifiedFlow(num_train_timesteps=1000),
        sampling_gate=UniformSteps(num_steps=inference_steps,
                                   skip=frozenset({"video"})),
        solver=EulerSampler(),
        noise_levels=(0.0, 1.0),
        stream_noising=(
            ("video", StreamNoising(frame_start=current_frame, value_mask=preprocess.VIDEO_VALUE_MASK)),
            ("action", StreamNoising(value_mask=preprocess.ACTION_VALUE_MASK)),
        ),
    )

    future_frames, delta_patch_width = _delta_projection_shape(geometry, current_frame)
    if geometry.patch_size[0] != 1 or future_frames <= 0:
        raise ValueError("future_delta requires spatial patches and future latent frames")
    window_frames = geometry.window_latent_frames

    # Flow targets use the stream masks. The two auxiliary targets have their own patch windows.
    loss_masks = (
        ("video", VideoLossMask(
            geometry, frame_pad_key=preprocess.VIDEO_FRAME_PAD_KEY, canvas_key=preprocess.VIDEO_CANVAS_KEY,
            window_frames=window_frames, frame_range=(1, None), output="latent",
        )),
        ("action", LossMaskSpec(
            preprocess.ACTION_PAD_KEY, valid_key=preprocess.ACTION_VALID_KEY, dim_pad_key=preprocess.ACTION_DIM_PAD_KEY,
        )),
    )
    losses = (
        LossSpec(
            name="video_flow",
            head="video_flow",
            weight=0.5,
            weight_of=Bsmntw(),
            reducer=MaskedMean(distributed=True),
        ),
        LossSpec(
            name="action_flow",
            head="action_flow",
            weight=1.0,
            weight_of=Bsmntw(),
            reducer=PooledMaskedMean(
                dim_weight_key="action_dim_loss_weight",
                sample_weight_key="action_loss_weight",
                weighted_cells_key="action_loss_weighted_valid_cells",
                pool_key=preprocess.ACTION_POOL_KEY,
                pool_count_key=preprocess.ACTION_POOL_COUNT_KEY,
                nonunit_sample_overrides_dim=True,
                distributed=True,
            ),
        ),
        LossSpec(
            name="future_delta",
            head="future_delta",
            weight=0.5,
            objective=TokenMeanSquaredError(axis=1),
            target_fn=FrameDeltaTarget(stream="video", frame_start=current_frame),
            loss_mask=VideoLossMask(
                geometry, frame_pad_key=preprocess.VIDEO_FRAME_PAD_KEY, canvas_key=preprocess.VIDEO_CANVAS_KEY,
                window_frames=window_frames,
                frame_range=(1, None), output="patch",
            ),
            reducer=MaskedMean(distributed=True),
        ),
        LossSpec(
            name="semantic_future",
            head="semantic_future",
            weight=0.1,
            objective=CosineDistance(eps=1e-6),
            loss_mask=VideoLossMask(
                geometry, frame_pad_key=preprocess.VIDEO_FRAME_PAD_KEY, canvas_key=preprocess.VIDEO_CANVAS_KEY,
                window_frames=window_frames,
                frame_range=(-1, None), output="patch",
            ),
            reducer=MaskedMean(distributed=True),
            gate=TimestepThresholdGate("video", 0.5 * diffusion.schedule.num_train_timesteps),
            target_ref=HiddenStateRef(
                stream="video",
                layer=SEMANTIC_TEACHER_LAYER,
                token_range=_teacher_token_range(geometry),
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
                 source=HiddenStateRef(stream="video", phase=Phase.DELTA),
                 output_width=delta_patch_width),
        HeadSpec(name="semantic_future",
                 impl=Spec(build_flow_head, {"form": "identity"}),
                 source=HiddenStateRef(stream="video", layer=8, phase=Phase.DELTA),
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
                      source_key="proprio", value_mask=preprocess.PROPRIO_VALUE_MASK),
    )
    if use_vlm:
        conditions += (
            ConditionSpec(name="vlm", kind=InjectionKind.CROSS_ATTENTION,
                          targets=("action",), width=action_vlm_context_width,
                          source_cache=preprocess.VLM_SOURCE_CACHE,
                          source_encoder=Spec(QwenVLEncoder) if online_vlm else None,
                          source_key="vlm_context_cache", mask_key="vlm_mask_cache",
                          require_mask=True),
            ConditionSpec(name="action_proprio", kind=InjectionKind.APPEND_TO_SLOT,
                          targets=("action",), width=action_vlm_context_width,
                          append_to="vlm", source_width=proprio_dim,
                          encoder=Spec(linear_token_encoder, {"encoder_cls": TypedTokenEncoder}),
                          source_key="proprio", value_mask=preprocess.PROPRIO_VALUE_MASK),
        )

    return WorldModelSpec(
        model_type="internw0_delta",
        geometry=geometry,
        attention_groups=(group,),
        diffusion=diffusion,
        heads=heads,
        losses=losses,
        loss_masks=loss_masks,
        conditions=conditions,
        visibility=pairs(_internw0_delta_visibility()),
        token_labels=phase_labels(condition_frames=INTERNW0_CONDITION_FRAMES, anchor_frames=1),
        layout_transform=_AppendDeltaTokens(geometry.tokens_per_frame),
        attention_masks=preprocess.ATTENTION_MASKS,
        attention_backend="flex",
        attention_block_size=128,
    )

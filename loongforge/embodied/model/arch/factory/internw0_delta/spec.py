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
from itertools import chain
from math import prod
from typing import Any

from torch import nn

from ...batch_inputs import unwrap_batch_hook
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
    VideoLossMask,
)
from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import DiffusionSpec, StreamNoising
from ...diffusion.stepping import EulerSampler, UniformSteps
from ...diffusion.timesteps import TimestepSampler, UniformShift
from ...geometry import GeometrySpec
from ...heads.flow import build_flow_head, flow_head_form
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...layout import TokenLayout
from ...pairs import pairs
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
from ...visibility.phases import CONDITION, REAL_VIDEO, Phase, phase_labels
from ...visibility.rules import frame_causal, label_edge, same_stream
from ..families.dual_stream_wan_stream_specs import STREAM_SCALAR_KEYS, _dual_stream_wan_streams
from . import preprocess

__all__ = ["INTERNW0_CONDITION_FRAMES", "SEMANTIC_TEACHER_LAYER", "delta_token_slice",
           "validate_internw0_layout", "validate_internw0_spec"]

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


def validate_internw0_spec(spec: WorldModelSpec) -> None:
    """Check stream, condition and auxiliary supervision contracts before allocating the core."""
    video = spec.stream("video")
    if spec.geometry.prefix_latent_frames != _MEMORY_FRAMES:
        raise ValueError("InternW0 requires one anchor and one recent latent frame")
    scope = video.token_timestep
    if scope is None or scope.clean_prefix != INTERNW0_CONDITION_FRAMES:
        raise ValueError(
            f"InternW0 training requires anchor/recent/current (clean_prefix={INTERNW0_CONDITION_FRAMES})"
        )
    # The shared padding field covers the current frame and the future, excluding memory.
    frames = spec.geometry.latent_grid[0]
    window = spec.geometry.window_latent_frames
    future_frames = window - 1
    term_masks = ((term.name, term.loss_mask) for term in spec.losses)
    for name, mask in chain(spec.loss_masks, term_masks):
        if (isinstance(mask, VideoLossMask) and mask.frame_pad_key == preprocess.VIDEO_FRAME_PAD_KEY
                and mask.resolved_window_frames != window):
            raise ValueError(
                f"{name} uses {mask.frame_pad_key} for {mask.resolved_window_frames} latent frames, "
                f"but the input window contains {window} (L3/V6)")
    flow_mask = spec.loss_mask_of("video")
    if isinstance(flow_mask, VideoLossMask):
        size = flow_mask.resolved_window_frames
        start, stop = flow_mask.resolved_frame_range
        full_stream = size == frames and start == 0
        if size > frames or stop != size or (not full_stream and stop - start != future_frames):
            raise ValueError("video flow mask frame_range must cover the full stream or all future frames (L3/V6)")
    validate_internw0_layout(spec, spec.build_layout())
    _check_auxiliary_heads(spec)
    if "vlm" in spec.stream("action").cross_kv_slots:
        condition = spec.condition("vlm")
        if not condition.source_key or not condition.require_mask or condition.width is None:
            raise ValueError("InternW0 action VLM requires a source_key, width and mandatory mask")


def validate_internw0_layout(spec: WorldModelSpec, layout: TokenLayout) -> None:
    """Require exactly one delta query frame after the aligned video tokens."""
    expected = delta_token_slice(spec.geometry).stop
    actual = layout.range_of("video").length
    if actual != expected:
        raise ValueError(
            f"InternW0 requires the static video.delta segment, expected {expected} video tokens, got {actual}")


def delta_token_slice(geometry: GeometrySpec) -> slice:
    """Return the static one-frame query range after the real video range."""
    start = geometry.padded_seq_len
    return slice(start, start + geometry.tokens_per_frame)


def _teacher_token_range(geometry: GeometrySpec) -> tuple[int, int]:
    """Select the last real video frame before any alignment slots."""
    return geometry.video_seq_len - geometry.tokens_per_frame, geometry.video_seq_len


def _delta_projection_shape(geometry: GeometrySpec, frame_start: int) -> tuple[int, int]:
    """Return one group per future frame and one channel vector per spatial patch."""
    groups = geometry.latent_grid[0] - frame_start - 1
    return groups, geometry.latent_channels * prod(geometry.patch_size[1:])


def _check_patch_mask(term: LossSpec, geometry: GeometrySpec, frames: int) -> None:
    """Both auxiliary targets end at the last real frame of the input window."""
    mask = term.loss_mask
    if not isinstance(mask, VideoLossMask):
        return
    window = mask.resolved_window_frames
    start, stop = mask.resolved_frame_range
    if window > geometry.latent_grid[0] or (start, stop) != (window - frames, window):
        raise ValueError(f"{term.head} mask frame_range must select the final {frames} frame(s) (L3/V6)")
    if (mask.output != "patch" or mask.geometry.patch_size != geometry.patch_size
            or mask.geometry.latent_grid[1:] != geometry.latent_grid[1:]):
        raise ValueError(f"{term.head} requires a mask matching the target patch grid (L3/V6)")


def _check_query_head(head: HeadSpec, geometry: GeometrySpec, width: int, *, groups: int | None = None) -> None:
    """Check the delta query slice and the built-in projection for an auxiliary target."""
    source = head.source
    query = delta_token_slice(geometry)
    if source.stream != "video" or source.token_range != (query.start, query.stop):
        raise ValueError(f"{head.name} token_range must select the delta queries {query} (L4/V8)")
    if source.detach:
        raise ValueError(f"{head.name} student requires detach=False (L4/V8)")
    if type(head.output_width) is not int or head.output_width != width:
        raise ValueError(f"{head.name} output_width must match the target width {width} (L4/V8)")

    # A custom head owns its projection. Only built-in forms share the grouping contract.
    form = flow_head_form(head)
    if form is None:
        return
    expected = "identity" if groups is None else "norm_linear"
    if form != expected:
        raise ValueError(f"{head.name} requires form={expected!r} (L4/V8)")
    if groups is not None and head.impl.params.get("output_groups", 1) != groups:
        raise ValueError(f"{head.name} output_groups must match {groups} future frames (L4/V8)")


def _check_auxiliary_heads(spec: WorldModelSpec) -> None:
    """Validate only projections bound to the recipe's auxiliary supervision."""
    geo = spec.geometry
    for term in spec.losses_of(head="future_delta"):
        target = unwrap_batch_hook(term.target_fn)
        if not isinstance(target, FrameDeltaTarget):
            continue
        head = spec.head(term.head)
        if target.stream != "video" or not head.source.is_final:
            raise ValueError("future_delta requires the final video layer (L4/V8)")
        groups, width = _delta_projection_shape(geo, target.frame_start)
        _check_query_head(head, geo, width, groups=groups)
        _check_patch_mask(term, geo, groups)
    for term in spec.losses_of(head="semantic_future"):
        teacher = term.target_ref
        if teacher is None:
            continue
        head = spec.head(term.head)
        if teacher.stream != "video" or teacher.token_range != _teacher_token_range(geo):
            raise ValueError("semantic_future teacher token_range must select the last real video frame (L3/V6)")
        if head.source.is_final or teacher.is_final:
            raise ValueError("semantic_future student and teacher must reference captured layers (L3/V6)")
        if not teacher.detach:
            raise ValueError("semantic_future teacher requires detach=True (L3/V6)")
        _check_query_head(head, geo, spec.stream("video").residual_width)
        _check_patch_mask(term, geo, 1)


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
                    cached_video_only: bool = False,
                    online_vlm: bool = False,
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
    if not isinstance(online_vlm, bool):
        raise ValueError("online_vlm must be a bool")
    if online_vlm and not use_vlm:
        raise ValueError("online_vlm requires action_vlm_context_width")
    if use_vlm and (type(action_vlm_context_width) is not int or action_vlm_context_width <= 0):
        raise ValueError("action_vlm_context_width must be a positive integer")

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
    video, action = _dual_stream_wan_streams(
        video_impl=Spec(WanDeltaVideoStream, stream_params),
        action_impl=Spec(ActionStream, action_params),
        cross_kv_slots=("vlm",) if use_vlm else ("text",),
        video_cross_kv_slots=("text",),
        video_token_timestep=TokenTimestep(clean_prefix=condition_frames),
        **scalars,
    )
    if cached_video_only:
        video = replace(video, source_encoder=None)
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

    delta_tokens = delta_token_slice(geometry)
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
                          preprocess_source=True,
                          source_encoder=Spec(QwenVLEncoder) if online_vlm else None,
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
        loss_masks=loss_masks,
        conditions=conditions,
        visibility=pairs(_internw0_delta_visibility()),
        token_labels=phase_labels(condition_frames=condition_frames, anchor_frames=1),
        layout_transform=_AppendDeltaTokens(geometry.tokens_per_frame),
        attention_masks=preprocess.ATTENTION_MASKS,
        attention_backend="flex",
        attention_block_size=128,
    )

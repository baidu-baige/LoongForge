# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``lingbot_va_composable`` provider: LingBot-VA on the ``video_stream`` family.

LingBot-VA runs one transformer over video and action tokens. Here that is the
family's two streams with one trunk: the video stream owns the blocks, the
text projector and the output norm, the action stream only its entry and
timestep embedding, and ``AttentionGroup(shared_trunk=...)`` runs both through
the video blocks as one packed sequence. Every sample is packed into that one
sequence, next to a condition copy of itself (``ConditionCopy``); the chunk and
window that shape the attention mask are drawn every step
(``ChunkWindowLayout``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from torch import nn

from ...diffusion.loss import GridWeight
from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import ConditionCopy, DiffusionSpec, StreamNoising
from ...diffusion.timesteps import RngPolicy, ShiftedGrid, TimestepSampler
from ...geometry.phases import Phase
from ...heads.flow import LinearHead
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...losses.broadcast import BroadcastSpec
from ...losses.loss import FrameMean, LossSpec
from ...spec.core import Spec, register_provider
from ...spec.overrides import StreamShift, reject_config, resolve_diffusion, resolve_geometry, resolve_scalars
from ...spec.pairs import pairs
from ...spec.world import WorldModelSpec
from ...streams.blocks import ActionStream, WanVideoStream
from ...streams.blocks.wan_dit import PackedRope3D, diffusers_sinusoidal_embedding
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.engine import AttentionGroup
from ...streams.kernels import block64_flex, te_rms_norm, triton_rope_pair
from ...streams.step_layout import ChunkWindowLayout
from ...visibility.combine import Visibility
from ...visibility.rules import frame_causal, label_edge, same_sample
from ..families.video_stream_specs import STREAM_SCALAR_KEYS, _video_action_streams
from . import preprocess

__all__ = ["MODEL_TYPE"]

MODEL_TYPE = "lingbot_va_composable"

_LINGBOT_STREAM_SCALARS: dict[str, int] = {
    "video_residual_width": 3072, "video_num_heads": 24, "video_head_dim": 128,
    "video_num_layers": 30, "video_ffn_width": 14336,
    "action_residual_width": 3072, "action_num_heads": 24, "action_head_dim": 128,
    "action_num_layers": 30, "action_ffn_width": 14336,
}
"""Both streams share one trunk, so the action scalars repeat the video ones; the trunk check rejects a mismatch."""


@dataclass(frozen=True)
class _LingBotDiffusion:
    """YAML-overridable diffusion parameters (``diffusion.<stream>.shift``)."""

    video: StreamShift = StreamShift(shift=5.0)
    action: StreamShift = StreamShift(shift=1.0)


@register_provider(MODEL_TYPE)
def _lingbot_va(config: Any = None, *,
                geometry: Mapping[str, Any] | None = None,
                diffusion: Mapping[str, Any] | None = None,
                noisy_cond_prob: float = 0.5,
                action_noisy_cond_prob: float = 0.0,
                chunk_size: int = 4,
                window_size: int = 64,
                text_width: int = 4096,
                fused_kernels: bool = True,
                **stream_scalars: Any) -> WorldModelSpec:
    """Build the LingBot-VA spec, the ``lingbot_va_composable`` provider.

    The geometry is nominal: every step takes its frame and grid sizes from the
    batch, and the geometry only sizes the construction-time layout checks.

    Args:
        config: Positional config object, rejected (see ``reject_config``).
        geometry: The YAML ``geometry:`` section, merged over the defaults.
        diffusion: The YAML ``diffusion:`` section (``<stream>.shift``).
        noisy_cond_prob: Probability that the video condition copy is noised.
        action_noisy_cond_prob: Probability that the action condition copy is noised.
        chunk_size: Largest latent-frame chunk drawn per step.
        window_size: Largest attention window, in frame labels, drawn per step.
        text_width: Width of the cached text embeddings.
        fused_kernels: Use the Transformer Engine q/k norm, the Triton RoPE and
            the compiled 64-token-tile FlexAttention; ``False`` keeps the
            portable implementations (uncompiled FlexAttention).
        **stream_scalars: Per-stream width and depth overrides.

    Returns:
        The validated ``WorldModelSpec``.
    """
    reject_config(MODEL_TYPE, config)
    scalars = resolve_scalars(MODEL_TYPE, _LINGBOT_STREAM_SCALARS, stream_scalars, STREAM_SCALAR_KEYS)
    geometry = resolve_geometry(MODEL_TYPE, dict(
        frame_height=256, frame_width=256, num_frames=5, latent_channels=48,
        action_horizon=8, action_video_freq_ratio=4, action_dim=30,
    ), geometry)
    kernels = dict(qk_norm_cls=te_rms_norm, rope_apply_fn=triton_rope_pair) if fused_kernels else {}
    common = dict(packed=True, norm_cls=nn.LayerNorm, sinusoid_fn=diffusers_sinusoidal_embedding, **kernels)
    head_dim = scalars["video_head_dim"]
    video, action = _video_action_streams(
        video_impl=Spec(WanVideoStream, dict(
            common, patch_embed="linear", output_norm=True,
            rope_fn=PackedRope3D(head_dim, patch=geometry.patch_size))),
        action_impl=Spec(ActionStream, dict(
            common, channels_first=True, owns_trunk=False,
            rope_fn=PackedRope3D(head_dim, action=True))),
        **scalars)
    video = replace(video, source_encoder=None, source=preprocess.VIDEO_SOURCE)
    action = replace(action, raw_ndim=5, source=preprocess.ACTION_SOURCE)
    group = AttentionGroup(streams=(video, action), num_layers=video.num_layers,
                           shared_trunk=("video", "action"))

    shifts = resolve_diffusion(MODEL_TYPE, _LingBotDiffusion(), diffusion)
    rng = RngPolicy(order="t_first", sigma_dtype="float32", timestep_device="cpu")
    per_frame = BroadcastSpec(axes=("frame",), batch_shared=True)

    def sampler(shift: float, low: float = 0.0) -> TimestepSampler:
        return TimestepSampler(ShiftedGrid(shift=shift, low=low), broadcast=per_frame, rng=rng)

    diffusion_spec = DiffusionSpec(
        timesteps=pairs({"video": sampler(shifts.video.shift), "action": sampler(shifts.action.shift)}),
        schedule=RectifiedFlow(num_train_timesteps=1000),
        stream_noising=pairs({
            "video": StreamNoising(frame_dim=2, condition_copy=ConditionCopy(
                noisy_cond_prob, sampler(shifts.video.shift, low=0.5))),
            "action": StreamNoising(frame_dim=2, value_mask=preprocess.ACTION_VALUE_MASK, condition_copy=ConditionCopy(
                action_noisy_cond_prob, sampler(shifts.action.shift, low=0.5))),
        }),
    )
    per_frame_loss = BroadcastSpec(axes=("frame",))
    losses = (
        LossSpec(name="video_flow", head="video_flow", broadcast=per_frame_loss, weight_of=GridWeight(),
                 reducer=FrameMean(patch=geometry.patch_size)),
        LossSpec(name="action_flow", head="action_flow", broadcast=per_frame_loss, weight_of=GridWeight(),
                 reducer=FrameMean(patch=(1, 1, 1))),
    )
    heads = (
        HeadSpec(name="video_flow", impl=Spec(LinearHead),
                 source=HiddenStateRef(stream="video", phase=Phase.FUTURE),
                 output_width=geometry.latent_channels * math.prod(geometry.patch_size)),
        HeadSpec(name="action_flow", impl=Spec(LinearHead),
                 source=HiddenStateRef(stream="action", phase=Phase.ACTION),
                 output_width=geometry.action_dim),
    )

    noisy, clean = (ChunkWindowLayout.NOISY,), (ChunkWindowLayout.CLEAN,)

    def visibility_of(window: int) -> Visibility:
        # Within one sample and at most `window` frame labels back: clean tokens see clean tokens of the same
        # or earlier frames, noisy tokens see clean tokens of strictly earlier frames and noisy tokens of their
        # own frame. Padding carries noise=-1 and sees nothing.
        return same_sample() & frame_causal(window + 1) & (
            label_edge("noise", src=clean, dst=clean)
            | (label_edge("noise", src=clean, dst=noisy) & ~frame_causal(1))
            | (label_edge("noise", src=noisy, dst=noisy) & frame_causal(1)))

    step_layout = ChunkWindowLayout(
        visibility_of, video=video.name, action=action.name,
        phases=(Phase.FUTURE, Phase.CURRENT, Phase.ACTION, Phase.ACTION_CONDITION),
        chunk_size=chunk_size, window_size=window_size, patch=geometry.patch_size)
    frames = geometry.latent_grid[0]
    nominal = step_layout.build(
        (1, geometry.latent_channels, *geometry.latent_grid),
        (1, geometry.action_dim, frames, geometry.action_horizon // frames, 1), chunk=chunk_size)
    visibility = visibility_of(window_size)

    return WorldModelSpec(
        model_type=MODEL_TYPE,
        geometry=geometry,
        attention_groups=(group,),
        diffusion=diffusion_spec,
        heads=heads,
        losses=losses,
        loss_masks=pairs({"action": preprocess.ACTION_LOSS_MASK}),
        conditions=(
            ConditionSpec(name="text", kind=InjectionKind.CROSS_ATTENTION, targets=("video", "action"),
                          width=text_width, source_key="text_emb"),
        ),
        visibility=pairs({"video": visibility, "action": visibility}),
        layout_transform=lambda _layout: nominal,
        step_layout=step_layout,
        attention_backend="flex",
        attention_block_size=64,
        flex_kernel=block64_flex if fused_kernels else None,
    )

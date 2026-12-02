# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``internw0_delta`` provider: four base training objectives.

Its two streams match the dual-stream WAN family defaults field by field.
Track distillation belongs to a separate recipe. Delta queries occupy a
static region of the video stream.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor, nn

from ....diffusion.schedule import RectifiedFlow
from ....diffusion.spec import DiffusionSpec
from ....diffusion.stepping import EulerSampler, UniformSteps
from ....diffusion.timesteps import TimestepSampler, UniformShift
from ....diffusion.weights import Bsmntw
from ....geometry import GeometrySpec
from ....heads.flow import build_flow_head
from ....heads.hidden_ref import HiddenStateRef
from ....heads.spec import HeadSpec
from ....layout import TokenLayout
from ....losses import CosineDistance, LossSpec
from ....streams.conditions import ConditionSpec, InjectionKind
from ....streams.engine import AttentionGroup
from ....streams.spec import TokenTimestep
from ....visibility.combine import Visibility
from ....visibility.phases import (CONDITION, REAL_VIDEO, Phase, phase_labels)
from ....visibility.rules import frame_causal, label_edge, same_stream
from ...core import Spec, register_provider
from ...overrides import (StreamShift, reject_config, resolve_diffusion,
                          resolve_geometry, resolve_scalars)
from ...world import WorldModelSpec
from ..dual_stream_wan import STREAM_SCALAR_KEYS, _dual_stream_wan_streams
from .conditioning import (InternW0ActionStream, InternW0ProprioEncoder,
                           InternW0VLMActionStream)
from .video import InternW0DeltaVideoStream, InternW0VideoFlowHead, delta_token_slice


INTERNW0_CONDITION_FRAMES = 3
SEMANTIC_TEACHER_LAYER = 20

_INTERNW0_DELTA_STREAM_SCALARS: dict[str, int] = {}
"""InternW0-Δ's two streams match the family defaults **field by field**.

The legacy InternW0-Delta WAM configuration specifies that video
uses hidden width 3072, FFN width 14336, 24 heads, head dimension
128, and 30 layers. Action uses hidden width 1024, FFN width 4096,
24 heads, head dimension 128, and 30 layers.

**Important detail**: the legacy factory does not rewrite the action
stream's attention width to ``num_heads x attn_head_dim``. It only **validates**
that the two streams have equal head
count and head dimension, raising when they differ. So the action stream's
residual width of 1024 next to an attention width of 24 x 128 = 3072 is kept
**as is** here, which is exactly why ``residual_width`` and the attention
width have to be two separate fields.
"""


class _InternW0DeltaSpec(WorldModelSpec):
    def build_layout(self) -> TokenLayout:
        """Extend the video range with a labelled query map, then pack action."""
        base = super().build_layout()
        video, action = base.segments
        count = self.geometry.tokens_per_frame
        query = delta_token_slice(self.geometry)
        spatial = slice(video.start, video.start + count)
        labels = {}
        for name, values in base.labels.items():
            query_values = values[spatial]
            if name == "phase":
                query_values = torch.full_like(query_values, Phase.DELTA)
                values = values.clone()
                values[spatial] = Phase.ANCHOR
            elif name == "frame":
                # Only real latent frames participate in frame-axis broadcasts.
                query_values = torch.full_like(query_values, -1)
            labels[name] = torch.cat((values[:video.stop], query_values, values[video.stop:]))
        return TokenLayout(segments=(
            replace(video, stop=query.stop),
            replace(action, start=query.stop, stop=action.stop + count),
        ), labels=labels)


class FutureDeltaHead(nn.Module):
    """Project one spatial query map onto all future latent differences.

    Args:
        spec: Head declaration; output_width is the width of one latent patch.
        geometry: Real-video geometry, excluding delta queries.
        world: Supplies the source width and clean condition-frame count.
    """

    def __init__(self, *, spec: HeadSpec, geometry: GeometrySpec,
                 world: WorldModelSpec) -> None:
        super().__init__()
        source = world.stream(spec.source_stream)
        self.output_width = spec.output_width
        self.query_slice = delta_token_slice(geometry)
        self.query_tokens = geometry.tokens_per_frame
        prefix = source.token_timestep.clean_prefix
        self.future_frames = geometry.latent_grid[0] - prefix
        if geometry.patch_size[0] != 1 or self.future_frames <= 0:
            raise ValueError("future_delta requires spatial patches and future latent frames")
        self.norm = nn.LayerNorm(source.residual_width, eps=1e-6)
        self.head = nn.Linear(source.residual_width,
                              self.future_frames * self.output_width)

    def forward(self, hidden: Tensor, *, timestep_embedding: Tensor | None = None,
                conditions: Mapping[str, Any] | None = None) -> Tensor:
        """Read real-video plus delta hidden; reject an absent query segment."""
        del conditions
        if timestep_embedding is not None:
            raise ValueError("future_delta has no timestep modulation")
        expected = self.query_slice.stop
        if (hidden.ndim != 3 or hidden.shape[1] != expected
                or hidden.shape[2] != self.head.in_features):
            raise ValueError(
                "future_delta requires a static video.delta segment after the "
                f"{self.query_slice.start} video slots: expected "
                f"[B,{expected},{self.head.in_features}], got {tuple(hidden.shape)}")
        prediction = self.head(self.norm(hidden[:, self.query_slice]))
        return prediction.view(
            hidden.shape[0], self.query_tokens, self.future_frames,
            self.output_width).permute(0, 2, 1, 3).reshape(
                hidden.shape[0], self.future_frames * self.query_tokens,
                self.output_width)


def _internw0_delta_visibility() -> dict[str, Visibility]:
    """Build InternW0-Δ's L1 visibility.

    The visibility below follows the legacy InternW0-Delta frame-attention
    implementation.

    Current layout (single camera, 96 tokens per frame): video 0-479 =
    anchor 0-95 + recent 96-191 + current-clean 192-287 +
    noisy-future 288-479; **delta 480-575**; action 576-607.

    The seven writes in the code: ``:27-31`` per-frame causality over the
    three condition frames; ``:35`` ``mask[288:480, :480] = True`` (the noisy
    future is **fully bidirectional** over all real video and sees neither
    delta nor action); ``:38-46`` delta reads ``[96, 288)`` (recent plus
    current-clean, **excluding anchor**); ``:47-50`` delta reads delta;
    ``:52`` action reads ``[0, 288)`` (condition frames only, so it **never**
    sees the noisy future); ``:53-54`` action reads delta; ``:55`` action
    reads action.

    Both halves of the mask are written as phase edges rather than as token
    counts:

      - the condition rows are causal among themselves while the noisy-future
        rows are bidirectional over all real video. That is two different
        intra-stream rules inside one stream, which needs a query-side
        selector; ``frame_causal()`` alone measured 48/784 cells too strict;
      - "the action rows read the condition frames" was previously
        ``prefix_only(condition_frames x tokens_per_frame)``, equal to
        ``[0, 288)`` only because the condition frames happen to sit at the
        front of the joint sequence. The phase edge says what is meant, and
        takes no token count, so the expression no longer depends on geometry.

    Returns:
        ``{"video": ..., "action": ...}`` visibility rules.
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
    """Build the InternW0-Δ spec; ``--model-name internw0_delta``.

    Its two streams are assembled with exactly the family default values (see
    ``_INTERNW0_DELTA_STREAM_SCALARS``). The four base losses include an online
    semantic teacher; the model-specific core requests its layer-20 capture.

    First-hand facts live in ``projects/InternW0-Delta/``, cited by line
    number at each use.

    Args:
        config: Positional config object, rejected (see ``reject_config``).
        geometry: The YAML ``geometry:`` section, merged over the defaults.
        condition_frames: Three clean frames: anchor, recent, and current.
        inference_steps: Euler steps at inference.
        action_width: Canonical action width, 80 in the community pose80 contract.
        proprio_dim: Raw proprioception width, 80 here.
        action_vlm_context_width: Frozen VLM hidden width for the action slot.
        diffusion: The YAML ``diffusion:`` section, resolved over this
            provider's defaults before the samplers are built
            (``resolve_diffusion``); ``None`` when YAML has none.
        **stream_scalars: Per-stream width and depth overrides.

    Returns:
        The validated ``WorldModelSpec`` for InternW0-Δ.

    Raises:
        NotImplementedError: ``config`` is not ``None``.
        ValueError: An unknown scalar or geometry key, or an invalid model
            specification.
    """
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
    video, action = _dual_stream_wan_streams(
        video_impl=Spec(InternW0DeltaVideoStream),
        action_impl=Spec(InternW0VLMActionStream if use_vlm else InternW0ActionStream),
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

    # Geometry. First-hand numbers: ``configs/data/pretrain.yaml:10``
    # ``video_size (384, 256)`` = (H, W), ``:33`` ``num_output_cameras: 1``,
    # ``configs/pretrain/dataset.yaml:320`` ``action_size 32`` and
    # ``:322`` ``action_video_freq_ratio 4``. The VAE is the same as fastwam's,
    # Wan2.2 ``WanVideoVAE38`` (``wan_video_vae.py:1358-1387``, 16/4/z_dim 48),
    # with ``patch_size [1,2,2]`` (``configs/model/wam.yaml:16-19``).
    #
    # **``num_frames=17`` is not any number in the config; noting why**:
    # the config says ``num_frames 33`` (``dataset.yaml:319``) and decodes
    # 9 RGB frames (``range(0, 33, 4)`` at
    # ``robot_video_dataset.py:130``), so the noised window is
    # 1 + (9-1)/4 = **3 latent frames**. But the video prefix entering MoT is
    # ``cat([anchor_latents, recent_latents, noisy_window], dim=2)``
    # (``losses.py:598-600``) = anchor 1 + recent 1 + window 3 = **5 latent
    # frames** = 5 x 96 = **480 tokens** (``wan_video_dit.py:814``).
    # ``GeometrySpec`` has **no field for "concatenate N extra condition latent
    # frames"**, and ``padded_seq_len`` is the only source of the static shape
    # (INV-2), so it has to come out as 480. 17 is the equivalent pre-
    # compression frame count that yields 5 latent frames (1 + 16/4 = 5).
    # Cost: ``num_frames`` in this provider no longer equals the frame count on
    # the data side. The real fix is to give ``GeometrySpec`` a condition-frame
    # count field so this contrived 17 disappears. That belongs to Lane A.
    # Derived: latent (5, 24, 16) -> patch (5, 12, 8), so 96 tokens per frame
    # and 480 tokens total; ``num_chunks = 32 / 4 = 8``.
    geometry = resolve_geometry("internw0_delta", dict(
        frame_height=384,
        frame_width=256,
        num_frames=17,
        num_views=1,
        latent_channels=48,
        action_horizon=32,
        action_video_freq_ratio=4,
        # Action stream entry width = ``action_flow`` head output width
        # (same note as in the vpp2 provider).
        # InternW0-Δ uses the canonical pose80 action representation.
        action_dim=action_width,
    ), geometry)

    # Each stream samples its own t using ``UniformShift``, with different
    # shift values: video 6.0 and action 1.0. These values are shared by
    # training and inference in the legacy WAM configuration.
    #
    # **``seperated_timestep: true`` in the legacy WAM configuration is not
    # per-frame
    # sampling.** This follows the legacy loss construction:
    #   ``cat([zeros(B, num_condition_frames - 1),
    #          timestep_video[:, None].expand(B, future_latent_frames)], dim=1)``
    # so a **single ``[B]`` draw** is broadcast over the future frames while
    # the condition frames are pinned to 0. Broadcast therefore stays at the
    # default per-sample, **not** ``sample_shape=("batch","frame")``, which
    # would mean F independent draws and does not match the code. The declared
    # ``noise_levels`` describe the clean and noisy cases, while assigning a
    # level to each token remains part of the training data path.
    # A separate ``[B, T]`` per-action-token path exists in the legacy RTC
    # branch, but it is disabled in the default topology.
    #
    # YAML may set the two shifts as ``diffusion.<stream>.shift``; any other
    # key raises (§1.15).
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
        # Declare the clean and noisy levels used by the visibility rules.
        # The training path still has to attach the corresponding labels to
        # individual tokens.
        noise_levels=(0.0, 1.0),
    )

    # Base recipe only; track parameters are not constructed when unused.
    losses = (
        LossSpec(name="video_flow", head="video_flow", weight=0.5,
                 weight_of=Bsmntw()),
        LossSpec(name="action_flow", head="action_flow", weight=1.0,
                 weight_of=Bsmntw()),
        LossSpec(name="future_delta", head="future_delta", weight=0.5),
        LossSpec(name="semantic_future", head="semantic_future",
                 objective=CosineDistance(eps=1e-6), weight=0.1),
    )

    # The first two heads predict flow; the other two support delta/semantic.
    # Supervision weights are read from ``LossSpec`` only; non-default
    # ``HeadSpec.weight`` values are rejected by ``WorldModel.compute_losses``.
    heads = (
        # 48 = ``out_dim`` (the legacy WAM model configuration), whose source is
        # ``geometry.latent_channels``: entry channels and exit channels are
        # the same number, so this reads the geometry instead of repeating a
        # literal. The actual Linear width inside the head is
        # 48 x prod(patch) = 192, which does not go
        # into output_width.
        HeadSpec(name="video_flow",
                 impl=Spec(InternW0VideoFlowHead),
                 source=HiddenStateRef(stream="video"),
                 output_width=geometry.latent_channels,
                 needs_timestep_embedding=True),
        # The action head is a bare ``Linear(1024, 80)`` using the packed
        # action width. It has no modulation and therefore
        # ``needs_timestep_embedding=False``.
        HeadSpec(name="action_flow",
                 impl=Spec(build_flow_head, {"form": "linear"}),
                 source=HiddenStateRef(stream="action"),
                 output_width=geometry.action_dim),
        # future_delta: ``Sequential(LayerNorm(3072), Linear(3072, 384))``
        # (the legacy future-delta projection) reshaped to
        # ``(2, 192)``, where ``patch_dim = 48 x 1 x 2 x 2 = 192``
        # (the legacy action-model projection) and ``future_delta_num_frames =
        # (33-1)//4//4 = 2``, so output_width is **192** (the
        # per-frame width); the frame count 2 is a separate axis and does not
        # go into this field. No modulation, so needs_timestep_embedding=False.
        #
        # FutureDeltaHead selects the trailing query map and preserves the
        # future-frame axis.
        HeadSpec(name="future_delta",
                 impl=Spec(FutureDeltaHead),
                 source=HiddenStateRef(stream="video"),
                 output_width=geometry.latent_channels
                              * geometry.patch_size[1] * geometry.patch_size[2]),
        # semantic_future: **no projection layer**, ``1 - cos`` computed
        # directly on the raw 3072-dim hidden states.
        # student = the delta segment ``[480:576]`` of **layer 8**,
        # teacher = ``[384:480]`` of **layer 20**, detached
        # (the legacy semantic loss construction and its configured capture layers).
        #
        # The private core requests layer 20, selects the last future frame,
        # detaches the teacher and applies the native timestep/spatial gate.
        HeadSpec(name="semantic_future",
                 impl=Spec(build_flow_head, {"form": "identity"}),
                 source=HiddenStateRef(stream="video", layer=8),
                 output_width=video.residual_width),
    )

    text_targets = ("video",) if use_vlm else ("video", "action")
    conditions = (
        ConditionSpec(name="text", kind=InjectionKind.CROSS_ATTENTION,
                      targets=text_targets, width=4096, source_key="context"),
        ConditionSpec(name="proprio", kind=InjectionKind.APPEND_TO_SLOT,
                      targets=text_targets, width=4096, append_to="text",
                      source_width=proprio_dim, encoder=Spec(InternW0ProprioEncoder),
                      source_key="proprio"),
    )
    if use_vlm:
        conditions += (
            ConditionSpec(name="vlm", kind=InjectionKind.CROSS_ATTENTION,
                          targets=("action",), width=action_vlm_context_width,
                          source_key="vlm_context_cache"),
            ConditionSpec(name="action_proprio", kind=InjectionKind.APPEND_TO_SLOT,
                          targets=("action",), width=action_vlm_context_width,
                          append_to="vlm", source_width=proprio_dim,
                          encoder=Spec(InternW0ProprioEncoder), source_key="proprio"),
        )

    return _InternW0DeltaSpec(
        model_type="internw0_delta",
        geometry=geometry,
        attention_groups=(group,),
        diffusion=diffusion,
        heads=heads,
        losses=losses,
        conditions=conditions,
        visibility=_internw0_delta_visibility(),
        token_labels=phase_labels(condition_frames=condition_frames),
        # The only member of the family that uses flex:
        # ``mot_attention_backend: flex`` at ``wam.yaml:9``.
        # Block size **128**: ``wam.yaml:10`` says 64, but
        # ``configs/task/pretrain.yaml:17`` overrides it to 128, and the mask
        # side has yet another hardcoded ``self.flex_mask_block_size = 128``
        # (``:113``). Three places for one number, two distinct values; 128 is
        # taken because it is the value that takes effect. Noted: this is
        # exactly why V9 requires flex to be given an explicit positive
        # block_size.
        # Also noted: ``mixture_of_transformers.py:593-603`` has a **silent**
        # fallback (``force_sdpa = not bool(key_mask_all.all().item())``),
        # which is both a D2H sync and a way to make "which backend am I using"
        # unknowable at runtime.
        attention_backend="flex",
        attention_block_size=128,
    )

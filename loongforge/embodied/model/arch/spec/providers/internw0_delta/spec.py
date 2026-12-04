# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``internw0_delta`` provider: four base training objectives.

Its two streams match the dual-stream WAN family defaults field by field.
Track distillation belongs to a separate recipe. Delta queries occupy a
static region of the video stream.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from typing import Any

from torch import nn

from ....diffusion.schedule import RectifiedFlow
from ....diffusion.spec import DiffusionSpec
from ....diffusion.stepping import EulerSampler, UniformSteps
from ....diffusion.timesteps import TimestepSampler, UniformShift
from ....diffusion.weights import Bsmntw
from ....heads.flow import build_flow_head
from ....heads.hidden_ref import HiddenStateRef
from ....heads.spec import HeadSpec
from ....layout import TokenLayout
from ....losses import CosineDistance, DistributedMaskedMean, LossSpec
from ....streams.blocks.wan_internw0_delta import (
    InternW0ActionStream, InternW0CrossAttention, InternW0DeltaVideoStream,
)
from ....streams.conditions import ConditionSpec, InjectionKind
from ....streams.encoders import TypedTokenEncoder, linear_token_encoder
from ....streams.engine import AttentionGroup
from ....streams.spec import TokenTimestep
from ....visibility.phases import phase_labels
from ...core import Spec, register_provider
from ...overrides import (StreamShift, reject_config, resolve_diffusion,
                          resolve_geometry, resolve_scalars)
from ...world import WorldModelSpec
from ..dual_stream_wan import STREAM_SCALAR_KEYS, _dual_stream_wan_streams
from .losses import InternW0ActionLossReducer, SemanticFutureGate
from .visibility import (
    build_internw0_delta_layout,
    internw0_delta_visibility,
    delta_token_slice,
)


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
        return build_internw0_delta_layout(super().build_layout(), self.geometry)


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
    norm_cls = nn.LayerNorm
    block_params = {"norm_cls": norm_cls, "cross_attn_cls": InternW0CrossAttention}
    action_params = {
        **block_params,
        "context_proj": {"vlm": "identity"} if use_vlm else {},
    }
    video, action = _dual_stream_wan_streams(
        video_impl=Spec(InternW0DeltaVideoStream, block_params),
        action_impl=Spec(InternW0ActionStream, action_params),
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
                 weight_of=Bsmntw(), reducer=DistributedMaskedMean()),
        LossSpec(name="action_flow", head="action_flow", weight=1.0,
                 weight_of=Bsmntw(), reducer=InternW0ActionLossReducer()),
        LossSpec(name="future_delta", head="future_delta", weight=0.5, reducer=DistributedMaskedMean()),
        LossSpec(name="semantic_future", head="semantic_future",
                 objective=CosineDistance(eps=1e-6), weight=0.1, reducer=DistributedMaskedMean(),
                 gate=SemanticFutureGate(0.5 * diffusion.schedule.num_train_timesteps)),
    )

    delta_tokens = delta_token_slice(geometry)
    future_frames = geometry.latent_grid[0] - condition_frames
    if geometry.patch_size[0] != 1 or future_frames <= 0:
        raise ValueError("future_delta requires spatial patches and future latent frames")
    delta_patch_width = geometry.latent_channels * prod(geometry.patch_size)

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
                 impl=Spec(build_flow_head, {"form": "patch_flow", "token_range": (0, geometry.video_seq_len),
                                             "norm_cls": norm_cls}),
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
        # Each query predicts one spatial patch per future latent frame.
        HeadSpec(name="future_delta",
                 impl=Spec(build_flow_head, {"form": "norm_linear", "output_groups": future_frames,
                                             "token_range": (delta_tokens.start, delta_tokens.stop)}),
                 source=HiddenStateRef(stream="video"),
                 output_width=delta_patch_width),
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
                      source_width=proprio_dim,
                      encoder=Spec(linear_token_encoder, {"encoder_cls": TypedTokenEncoder}),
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
                          encoder=Spec(linear_token_encoder, {"encoder_cls": TypedTokenEncoder}), source_key="proprio"),
        )

    return _InternW0DeltaSpec(
        model_type="internw0_delta",
        geometry=geometry,
        attention_groups=(group,),
        diffusion=diffusion,
        heads=heads,
        losses=losses,
        conditions=conditions,
        visibility=internw0_delta_visibility(),
        token_labels=phase_labels(condition_frames=condition_frames, anchor_frames=1),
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

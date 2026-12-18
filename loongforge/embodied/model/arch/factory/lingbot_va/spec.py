# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``arch_lingbot_va`` provider: video and action through one shared Wan trunk.

LingBot-VA (``model/lingbot_va/modules/wan_model.py``) runs four token
segments through one stack of 30 Wan blocks: noisy video, clean video, noisy
action, clean action. In arch terms:

* two streams, ``video`` and ``action``, own only their entries (patch or
  action ``Linear``, timestep embedding, RoPE coordinates);
* one ``TrunkSpec`` owns the layers, the text projector and the output norm
  that both modalities share;
* the clean segments are each stream's teacher-forcing ``ContextCopy``. With
  probability ``context_noisy_prob`` per step (one draw per batch) the copy is
  noised at a timestep from the lower half of the grid;
* every latent frame draws its own timestep from the float32 1000-step shift
  grid, shared across the batch;
* visibility depends on a chunk size and a window drawn each step
  (``_ChunkWindowSampler``), and the latent frame count varies per batch
  (``GeometrySpec.dynamic_frames``).

The action stream reads token-major ``[B, F * T, action_dim]`` actions; the
model shell turns the dataset's ``[B, action_dim, F, T, 1]`` into that layout.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor

from ...broadcast import BroadcastSpec
from ...diffusion.loss import BatchKeyMask, Bsmntw, LossSpec, MeanSquaredError, UnitMaskedMean
from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import ContextCopy, DiffusionSpec, StreamNoising
from ...diffusion.timesteps import DiscreteUniformShift, RngPolicy, TimestepSampler
from ...heads.flow import build_flow_head
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...layout import LabelView
from ...pairs import pairs
from ...spec.core import Spec, register_provider
from ...spec.overrides import reject_config, resolve_diffusion, resolve_geometry
from ...spec.world import WorldModelSpec
from ...streams.blocks import (FP32LayerNorm, RMSNorm, WanSharedTrunk,
                               WanTrunkActionEntry, WanTrunkVideoEntry)
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.engine import AttentionGroup, TrunkSpec
from ...streams.spec import StreamSpec, TokenTimestep
from ...visibility.combine import Visibility, from_predicate

__all__ = ["lingbot_va_visibility"]

_FRAME = BroadcastSpec(axes=("frame",))
_FP32_TIMESTEPS = RngPolicy(sigma_dtype="float32")


def lingbot_va_visibility(chunk: int, window: int) -> Visibility:
    """LingBot-VA's teacher-forcing mask for one chunk size and window.

    Every token gets an order ``o = (frame // chunk) * 2 + stream_id``: video
    (stream 0) of a chunk precedes its action (stream 1). With ``clean`` the
    context-copy tokens (``noise_level == 1``):

    - a clean query reads clean keys with ``o_k <= o_q``;
    - a noisy query reads clean keys with ``o_k < o_q``, and noisy keys of the
      same order, i.e. its own modality in its own chunk;
    - every edge also needs ``|o_q - o_k| <= window``.

    This is ``FlexAttnFunc.init_mask`` of the reference cell for cell; the
    reference's ``sequence_ids`` separate the samples it packs into one
    sequence, which the batch axis does here.

    Args:
        chunk: Latent frames per chunk.
        window: Largest order distance an edge may span.

    Returns:
        The query-side rule, the same for both streams.
    """

    @from_predicate(f"lingbot_va(chunk={chunk}, window={window})")
    def rule(q: LabelView, k: LabelView) -> Tensor:
        order_q = q.get("frame").div(chunk, rounding_mode="floor") * 2 + q.get("stream_id")
        order_k = k.get("frame").div(chunk, rounding_mode="floor") * 2 + k.get("stream_id")
        clean_q = q.get("noise_level") == 1
        clean_k = k.get("noise_level") == 1
        edges = ((clean_q & clean_k & (order_k <= order_q))
                 | (~clean_q & clean_k & (order_k < order_q))
                 | (~clean_q & ~clean_k & (order_k == order_q)))
        return edges & ((order_q - order_k).abs() <= window)

    return rule


@dataclass(frozen=True)
class _ChunkWindowSampler:
    """Draw ``chunk`` in ``[1, max_chunk]`` and ``window`` in ``[min_window, max_window]``.

    Two host draws per step, chunk first, as the reference does.
    """

    max_chunk: int
    max_window: int
    min_window: int = 4

    def __post_init__(self) -> None:
        if self.max_chunk < 1 or not 0 < self.min_window <= self.max_window:
            raise ValueError(
                f"chunk/window ranges must be non-empty, got max_chunk={self.max_chunk}, "
                f"window=[{self.min_window}, {self.max_window}]")

    def draw(self) -> Hashable:
        chunk = int(torch.randint(1, self.max_chunk + 1, (1,)).item())
        window = int(torch.randint(self.min_window, self.max_window + 1, (1,)).item())
        return chunk, window

    def visibility(self, key: Hashable) -> Mapping[str, Visibility]:
        chunk, window = key
        rule = lingbot_va_visibility(chunk, window)
        return {"video": rule, "action": rule}


@dataclass(frozen=True)
class _StreamNoise:
    """YAML ``diffusion.<stream>`` keys: the grid shift and the context noising probability."""

    shift: float = 1.0
    context_noisy_prob: float = 0.0


@dataclass(frozen=True)
class _LingbotDiffusion:
    video: _StreamNoise = _StreamNoise(shift=5.0, context_noisy_prob=0.5)
    action: _StreamNoise = _StreamNoise(shift=1.0, context_noisy_prob=0.0)


def _sampler(shift: float, *, low: float = 0.0, high: float = 1.0) -> TimestepSampler:
    return TimestepSampler(DiscreteUniformShift(shift=shift, low=low, high=high),
                           broadcast=_FRAME, rng=_FP32_TIMESTEPS, batch_shared=True)


def _noising(values: _StreamNoise, *, value_mask: Any = None) -> StreamNoising:
    # The reference noises its context with grid indices in [0.5, 1): the
    # lower half of the noise range.
    context = ContextCopy(noisy_prob=values.context_noisy_prob,
                          sampler=_sampler(values.shift, low=0.5, high=1.0))
    return StreamNoising(value_mask=value_mask, context=context)


@register_provider("arch_lingbot_va")
def _lingbot_va(config: Any = None, *,
                geometry: Mapping[str, Any] | None = None,
                diffusion: Mapping[str, Any] | None = None,
                hidden_size: int = 3072,
                num_heads: int = 24,
                ffn_width: int = 14336,
                num_layers: int = 30,
                eps: float = 1e-6,
                cross_attn_norm: bool = True,
                freq_dim: int = 256,
                text_dim: int = 4096,
                latent_channels: int = 48,
                action_dim: int = 30,
                chunk_size: int = 4,
                window_size: int = 64) -> WorldModelSpec:
    """Build the LingBot-VA spec; ``--model-name arch_lingbot_va_{libero,robotwin}``.

    Numbers default to the released checkpoints
    (``transformer/config.json``: 24 x 128 heads, 30 layers, FFN 14336, 48
    latent channels, 30 action channels, text 4096, ``freq_dim`` 256).

    Args:
        config: Positional config object, rejected.
        geometry: YAML ``geometry:`` section: the latent grid
            (``frame_height`` / ``frame_width`` are latent rows and columns),
            ``action_video_freq_ratio`` (action steps per latent frame) and a
            nominal ``num_frames``.
        diffusion: YAML ``diffusion:`` section, ``{video|action: {shift,
            context_noisy_prob}}``.
        hidden_size: Trunk width.
        num_heads: Attention heads.
        ffn_width: FFN width.
        num_layers: Trunk depth.
        eps: Norm epsilon.
        cross_attn_norm: Whether the cross-attention norm is affine.
        freq_dim: Sinusoidal timestep feature width.
        text_dim: Width of the cached text embeddings.
        latent_channels: Video latent channels.
        action_dim: Packed action width.
        chunk_size: Largest chunk size drawn per step.
        window_size: Largest window drawn per step.

    Returns:
        The validated ``WorldModelSpec``.

    Raises:
        NotImplementedError: ``config`` is not ``None``.
        ValueError: Widths that do not split into heads, or a bad section.
    """
    reject_config("arch_lingbot_va", config)
    if num_heads <= 0 or hidden_size % num_heads:
        raise ValueError(f"provider('arch_lingbot_va'): hidden_size={hidden_size} must split into "
                         f"num_heads={num_heads} heads")
    # Cached latents: no VAE stride, so ``frame_height`` / ``frame_width`` are
    # the latent grid and ``num_frames`` counts latent frames (a nominal value;
    # the batch decides). The action horizon is derived, never configured.
    overrides = dict(geometry or {})
    if "action_horizon" in overrides:
        raise ValueError("provider('arch_lingbot_va'): action_horizon follows the frame count; "
                         "set action_video_freq_ratio instead")
    defaults: dict[str, Any] = dict(
        frame_height=8, frame_width=16, num_frames=4, num_views=1,
        vae_spatial_stride=1, vae_temporal_stride=1,
        latent_channels=latent_channels, patch_size=(1, 2, 2),
        action_video_freq_ratio=4, action_dim=action_dim, dynamic_frames=True)
    merged = {**defaults, **overrides}
    defaults["action_horizon"] = int(merged["num_frames"]) * int(merged["action_video_freq_ratio"])
    geometry = resolve_geometry("arch_lingbot_va", defaults, overrides)
    if geometry.vae_temporal_stride != 1 or geometry.prefix_latent_frames:
        raise ValueError("provider('arch_lingbot_va') reads cached latents: vae_temporal_stride must be 1")

    entry = {"timestep_precision": "float32", "rope_dtype": torch.complex64}
    shapes = dict(residual_width=hidden_size, num_heads=num_heads, head_dim=hidden_size // num_heads,
                  num_layers=num_layers, ffn_width=ffn_width, token_timestep=TokenTimestep(),
                  timestep_embed_width=freq_dim)
    video = StreamSpec(name="video", impl=Spec(WanTrunkVideoEntry, entry), source_key="latents",
                       raw_ndim=5, **shapes)
    action = StreamSpec(name="action", impl=Spec(WanTrunkActionEntry, entry), source_key="actions",
                        raw_ndim=3, **shapes)
    trunk = TrunkSpec(
        impl=Spec(WanSharedTrunk, {
            "eps": eps, "cross_attn_norm": cross_attn_norm, "norm_cls": FP32LayerNorm,
            # TransformerEngine RMSNorm semantics: weight applied in float32.
            "qk_norm_cls": partial(RMSNorm, weight_in_fp32=True),
        }),
        cross_kv_slots=("text",))
    group = AttentionGroup(streams=(video, action), num_layers=num_layers, trunk=trunk)

    values = resolve_diffusion("arch_lingbot_va", _LingbotDiffusion(), diffusion)
    actions_mask = BatchKeyMask("actions_mask")
    diffusion_spec = DiffusionSpec(
        timesteps=pairs({"video": _sampler(values.video.shift),
                         "action": _sampler(values.action.shift)}),
        schedule=RectifiedFlow(num_train_timesteps=1000),
        stream_noising=pairs({"video": _noising(values.video),
                              "action": _noising(values.action, value_mask=actions_mask)}),
    )
    # Per (sample, latent frame): fp32 MSE x bsmntw on the fp32 grid, then
    # sum / (count + 1e-6); the term is the mean over frames and samples.
    reduce = dict(objective=MeanSquaredError(), broadcast=_FRAME,
                  weight_of=Bsmntw(grid_dtype=torch.float32), reducer=UnitMaskedMean(eps=1e-6))
    losses = (LossSpec(name="video_flow", head="video_flow", **reduce),
              LossSpec(name="action_flow", head="action_flow", **reduce))
    heads = (
        HeadSpec(name="video_flow", impl=Spec(build_flow_head, {"form": "patch_linear"}),
                 source=HiddenStateRef(stream="video"), output_width=geometry.latent_channels),
        HeadSpec(name="action_flow", impl=Spec(build_flow_head, {"form": "linear"}),
                 source=HiddenStateRef(stream="action"), output_width=geometry.action_dim),
    )
    return WorldModelSpec(
        model_type="arch_lingbot_va",
        geometry=geometry,
        attention_groups=(group,),
        diffusion=diffusion_spec,
        heads=heads,
        losses=losses,
        loss_masks=pairs({"action": actions_mask}),
        conditions=(ConditionSpec(name="text", kind=InjectionKind.CROSS_ATTENTION,
                                  targets=("video", "action"), width=text_dim, source_key="text_emb"),),
        visibility_sampler=_ChunkWindowSampler(max_chunk=chunk_size, max_window=window_size),
        attention_backend="flex",
        attention_block_size=128,
    )

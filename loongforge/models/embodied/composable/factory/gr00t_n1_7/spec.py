# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""A frozen vision-language tower conditioning a category-aware action stream."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import DiffusionSpec
from ...diffusion.timesteps import BetaDist, TimestepSampler
from ...heads.flow import CategoryFlowHead
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...losses.loss import LossSpec, MaskedElementMSE, MaskedMean
from ...spec.arch import ArchSpec
from ...spec.core import Spec, register_provider
from ...spec.overrides import reject_config, resolve_diffusion, resolve_geometry, resolve_scalars
from ...streams.blocks.vl_dit import CategoryDiTStream, VlConditionEncoder
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.engine import AttentionGroup
from ...streams.sources import ConditionedChunk
from ...streams.spec import ModulationSlots, StreamSpec
from ...streams.towers import build_qwen3_vl
from .preprocess import ActionMask, Gr00tVlSource

_MODEL = "gr00t_n1_7_composable"
_DEFAULTS = {"action_num_layers": 32, "action_num_heads": 32, "vl_num_layers": 4, "vl_num_heads": 32}


@dataclass(frozen=True)
class _Noise:
    alpha: float = 1.5
    beta: float = 1.0
    scale: float = 0.999


@dataclass(frozen=True)
class _Diffusion:
    action: _Noise = _Noise()


@register_provider(_MODEL)
def gr00t_n1_7_spec(config: Any = None, *, geometry: Mapping[str, Any] | None = None,
                    diffusion: Mapping[str, Any] | None = None, max_state_dim: int = 132,
                    state_history_length: int = 1, max_num_embodiments: int = 32, max_seq_len: int = 1024,
                    hidden_size: int = 1024, input_embedding_dim: int = 1536, backbone_embedding_dim: int = 2048,
                    attend_text_every_n_blocks: int = 2, state_dropout_prob: float = 0.2,
                    attn_dropout: float = 0.2, num_timestep_buckets: int = 1000, **overrides: int) -> ArchSpec:
    reject_config(_MODEL, config)
    sizes = resolve_scalars(_MODEL, _DEFAULTS, overrides, frozenset(_DEFAULTS))
    horizon = (geometry or {}).get("action_horizon", 40)
    geom = resolve_geometry(_MODEL, dict(num_frames=0, vae_spatial_stride=0, vae_temporal_stride=0,
                                         latent_channels=0, action_dim=132, action_horizon=horizon,
                                         static_seq_len=horizon), geometry)
    if geom.has_video or geom.static_seq_len != horizon or not 0 < horizon <= max_seq_len:
        raise ValueError("Expected a single action sequence within max_seq_len and no video stream")
    if min(max_state_dim, state_history_length, max_num_embodiments, hidden_size, input_embedding_dim,
           backbone_embedding_dim, attend_text_every_n_blocks, num_timestep_buckets, *sizes.values()) <= 0:
        raise ValueError("Stream dimensions, attention interval and bucket count must be positive")
    if input_embedding_dim % sizes["action_num_heads"] or input_embedding_dim % 2 or (
        backbone_embedding_dim % sizes["vl_num_heads"]
    ):
        raise ValueError("Expected an even action width and whole attention heads in both stacks")
    if not 0 <= state_dropout_prob <= 1 or not 0 <= attn_dropout <= 1:
        raise ValueError("Dropout probabilities must be in [0, 1]")
    common = dict(categories=max_num_embodiments, hidden_size=hidden_size)
    action = StreamSpec(
        name="action", source=ConditionedChunk(), raw_ndim=3, cross_kv_slots=("vlm_features",),
        residual_width=input_embedding_dim, timestep_embed_width=input_embedding_dim,
        modulation_slots=ModulationSlots(("scale", "shift")), num_layers=sizes["action_num_layers"],
        num_heads=sizes["action_num_heads"], head_dim=input_embedding_dim // sizes["action_num_heads"],
        impl=Spec(CategoryDiTStream, dict(**common, state_dim=max_state_dim, history=state_history_length,
                                         max_seq_len=max_seq_len, dropout=attn_dropout,
                                         state_dropout=state_dropout_prob,
                                         num_timestep_buckets=num_timestep_buckets,
                                         attend_text_every_n_blocks=attend_text_every_n_blocks)),
    )
    condition = ConditionSpec(
        "vlm_features", InjectionKind.CROSS_ATTENTION, (action.name,), width=backbone_embedding_dim,
        source_key="backbone_features", mask_key="backbone_attention_mask", require_mask=True,
        source=Gr00tVlSource(), source_encoder=Spec(build_qwen3_vl),
        encoder=Spec(VlConditionEncoder, dict(heads=sizes["vl_num_heads"], depth=sizes["vl_num_layers"],
                                              dropout=attn_dropout)),
    )
    knobs = resolve_diffusion(_MODEL, _Diffusion(), diffusion).action
    sampler = TimestepSampler(BetaDist(knobs.alpha, knobs.beta, one_minus=True, scale=knobs.scale))
    return ArchSpec(
        _MODEL, geom, (AttentionGroup(streams=(action,), num_layers=action.num_layers),),
        conditions=(condition,), attention_backend="sdpa",
        diffusion=DiffusionSpec(timesteps=((action.name, sampler),), schedule=RectifiedFlow(velocity_sign=-1)),
        heads=(HeadSpec("flow", Spec(CategoryFlowHead, common), HiddenStateRef(stream=action.name),
                        output_width=geom.action_dim),),
        losses=(LossSpec("action", head="flow", objective=MaskedElementMSE(), reducer=MaskedMean(eps=1e-6),
                         loss_mask=ActionMask()),),
    )

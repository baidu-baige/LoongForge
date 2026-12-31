# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pi05's two Gemma streams, prefix visibility and flow-matching objective."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ...diffusion.schedule import RectifiedFlow
from ...diffusion.spec import DiffusionSpec
from ...diffusion.timesteps import BetaDist, RngPolicy, TimestepSampler
from ...heads.flow import build_flow_head
from ...heads.hidden_ref import HiddenStateRef
from ...heads.spec import HeadSpec
from ...losses.loss import ActionDimMaskedMSE, ElementMean, LossSpec
from ...spec.core import Spec, register_provider
from ...spec.overrides import reject_config, resolve_diffusion, resolve_geometry, resolve_scalars
from ...spec.pairs import pairs
from ...spec.arch import ArchSpec
from ...streams.blocks.gemma import GemmaVlmStream
from ...streams.engine import AttentionGroup
from ...streams.sources import SampleTensor
from ...streams.spec import ModulationSlots, StreamSpec
from ...visibility.rules import same_stream, stream_edge
from .preprocess import Pi05AttentionMasks, Pi05VlmSource

__all__ = ["pi05_spec"]

_STREAM_DEFAULTS = {
    "vlm_residual_width": 2048, "vlm_ffn_width": 16384,
    "vlm_num_heads": 8, "vlm_num_kv_heads": 1, "vlm_head_dim": 256, "vlm_num_layers": 18,
    "action_residual_width": 1024, "action_ffn_width": 4096,
    "action_num_heads": 8, "action_num_kv_heads": 1, "action_head_dim": 256, "action_num_layers": 18,
    "vlm_vocab_size": 257152, "vlm_vision_hidden_size": 1152,
    "vlm_vision_intermediate_size": 4304, "vlm_vision_layers": 27, "vlm_vision_heads": 16,
    "vlm_vision_patch_size": 14, "vlm_vision_image_size": 224,
}


@dataclass(frozen=True)
class _ActionDiffusion:
    alpha: float = 1.5
    beta: float = 1.0
    scale: float = 0.999
    offset: float = 0.001


@dataclass(frozen=True)
class _Diffusion:
    action: _ActionDiffusion = _ActionDiffusion()


@register_provider("pi05_composable")
def pi05_spec(config: Any = None, *, geometry: Mapping[str, Any] | None = None,
              diffusion: Mapping[str, Any] | None = None,
              action_dim: int = 7, max_token_len: int = 200, num_images: int = 2,
              **stream_scalars: Any) -> ArchSpec:
    """Assemble Pi05; static input sizes and stream widths may be reduced for parity tests."""
    reject_config("pi05_composable", config)
    for key, value in (("action_dim", action_dim), ("max_token_len", max_token_len), ("num_images", num_images)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    scalars = resolve_scalars("pi05_composable", _STREAM_DEFAULTS, stream_scalars, frozenset(_STREAM_DEFAULTS))
    image_size, patch_size = scalars["vlm_vision_image_size"], scalars["vlm_vision_patch_size"]
    if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
        raise ValueError("vision image size must be a positive multiple of patch size")
    prefix_length = num_images * (image_size // patch_size) ** 2 + max_token_len
    geom = resolve_geometry("pi05_composable", {
        "num_frames": 0, "vae_spatial_stride": 0, "vae_temporal_stride": 0, "latent_channels": 0,
        "static_seq_len": prefix_length, "action_dim": 32, "action_horizon": 50,
    }, geometry)
    if geom.has_video or geom.static_seq_len != prefix_length:
        raise ValueError("Pi05 geometry must have no video and match the image/text prefix length")
    if action_dim > geom.action_dim:
        raise ValueError("action_dim must not exceed geometry.action_dim")
    if scalars["vlm_num_layers"] != scalars["action_num_layers"]:
        raise ValueError("Pi05 VLM and action streams must have equal layer counts")
    vlm = StreamSpec(
        name="vlm",
        impl=Spec(GemmaVlmStream, {
            "vocab_size": scalars["vlm_vocab_size"], "build_vision": True,
            **{name.removeprefix("vlm_"): scalars[name] for name in scalars if name.startswith("vlm_vision_")},
            "images_key": "images", "pad_mask_key": "prefix_pad",
        }),
        source=Pi05VlmSource(), source_key="input_ids", raw_ndim=2,
        needs_timestep=False,
        **{key: scalars[f"vlm_{key}"] for key in
           ("residual_width", "ffn_width", "num_heads", "num_kv_heads", "head_dim", "num_layers")},
    )
    action = StreamSpec(
        name="action",
        impl=Spec(GemmaVlmStream, {"position_offset_key": "prefix_length"}),
        source=SampleTensor(key="actions", cast=False), source_key="actions", raw_ndim=3,
        needs_timestep=True, timestep_embed_width=scalars["action_residual_width"],
        modulation_slots=ModulationSlots(("scale", "shift", "gate")),
        **{key: scalars[f"action_{key}"] for key in
           ("residual_width", "ffn_width", "num_heads", "num_kv_heads", "head_dim", "num_layers")},
    )
    knobs = resolve_diffusion("pi05_composable", _Diffusion(), diffusion).action
    return ArchSpec(
        model_type="pi05_composable", geometry=geom,
        attention_groups=(AttentionGroup(streams=(vlm, action), num_layers=vlm.num_layers),),
        visibility=pairs({"vlm": same_stream(), "action": same_stream() | stream_edge("vlm", "action")}),
        token_labels=None,
        attention_masks=Pi05AttentionMasks(),
        symmetric_padding=True,
        attention_backend="flex", attention_block_size=128,
        diffusion=DiffusionSpec(
            timesteps=pairs({"action": TimestepSampler(
                BetaDist(knobs.alpha, knobs.beta, scale=knobs.scale, offset=knobs.offset),
                rng=RngPolicy(sigma_dtype="float32"),
            )}),
            schedule=RectifiedFlow(),
        ),
        heads=(HeadSpec(
            "action_flow", Spec(build_flow_head, {"form": "linear", "cast_input_to_weight": True}),
            HiddenStateRef(stream="action", token_range=(0, geom.action_horizon)),
            output_width=geom.action_dim,
        ),),
        losses=(LossSpec(
            "action", head="action_flow", objective=ActionDimMaskedMSE(action_dim), reducer=ElementMean(),
        ),),
    )

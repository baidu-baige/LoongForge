# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing InternW0-Delta model on the dual-stream Wan shell.

The shell binds runtime options and frozen towers to the declared topology.
Preprocessing hooks live in ``preprocess.py`` and checkpoint remapping in
``transfer.py``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Optional

import torch

from loongforge.embodied.model.registry import register_model

from ...builder import WorldModel
from ...spec.core import Spec
from ...streams.blocks import WanDiTStream, WanVaeEncoder
from ...streams.engine import JointAttentionEngine
from ..base import ArchCore, ArchModelConfig, TowerSource, resolve_dtype
from ..families import DualStreamWanBase
from .config import InternW0DeltaConfig
from .preprocess import (
    internw0_condition_transform,
    internw0_target_latents,
    prepare_internw0_sample,
)
from .spec import validate_internw0_layout, validate_internw0_spec
from .transfer import internw0_delta_to_arch

__all__ = ["InternW0DeltaArchModel"]


def _require_config(config: ArchModelConfig) -> InternW0DeltaConfig:
    if not isinstance(config, InternW0DeltaConfig):
        raise TypeError(f"InternW0-Delta requires InternW0DeltaConfig, got {type(config).__name__}")
    return config


@register_model("internw0_delta")
class InternW0DeltaArchModel(DualStreamWanBase):
    """The InternW0-Delta world model."""

    config_cls = InternW0DeltaConfig
    transfer = staticmethod(internw0_delta_to_arch)
    core_options = {
        **DualStreamWanBase.core_options,
        "engine_options": {"compiled_flex": True, "flex_dense_fallback": True},
        "layout_check": validate_internw0_layout,
    }
    tower_sources = {
        **DualStreamWanBase.tower_sources,
        "vae": replace(DualStreamWanBase.tower_sources["vae"], required=False, path_field=None),
        "vlm": TowerSource(condition="vlm", required=False, path_field=None, rank_local=True),
    }
    allow_latent_video = True
    _action_pool_schema: tuple[torch.distributed.ProcessGroup | None, bool, tuple[str, ...] | None, int] | None = None

    @classmethod
    def tower_options_for(cls, name: str, config: ArchModelConfig, *, encoder: Spec) -> Optional[Dict[str, Any]]:
        config = _require_config(config)
        if name == "vlm":
            return {"config": config.action_vlm_encoder} if config.has_online_vlm else None
        if name != "vae":
            return super().tower_options_for(name, config, encoder=encoder)

        for key, path in (("vae_weight_path", config.vae_weight_path), ("model_id", config.model_id)):
            if path is not None and not isinstance(path, str):
                raise ValueError(f"InternW0 {key} must be a string")
        if not isinstance(config.require_vae_weights, bool):
            raise ValueError("InternW0 require_vae_weights must be a bool")
        options: Dict[str, Any] = {
            "path": config.vae_weight_path or config.model_id or "",
            "require_weights": config.require_vae_weights,
            "strict": config.require_vae_weights,
        }
        if encoder.impl is WanVaeEncoder:
            options["scale_dtype"] = resolve_dtype(config.dtype)
        return options

    @property
    def vlm(self) -> torch.nn.Module | None:
        """Frozen online encoder, absent when training exclusively from cached features."""
        return self._rank_local_towers.get("vlm")

    @classmethod
    def core_options_for(cls, config: Optional[ArchModelConfig]) -> Dict[str, Any]:
        options = super().core_options_for(config)
        engine = dict(options.get("engine_options", {}))
        blocks = {name: dict(params) for name, params in options.get("block_options", {}).items()}
        if config is not None:
            config = _require_config(config)
            engine["checkpoint_mixed_attn"] = config.mot_checkpoint_mixed_attn
            blocks.setdefault("video", {})["rope_base_dtype"] = cls._rope_base_dtype_for(config)
        options["engine_options"] = engine
        if blocks:
            options["block_options"] = blocks
        return options

    @staticmethod
    def _rope_base_dtype_for(config: InternW0DeltaConfig) -> torch.dtype:
        """Return the RoPE base precision for ``config`` (reduced precision quantizes bases; FP32 stays FP64)."""
        dtype = resolve_dtype(config.dtype)
        return torch.float64 if dtype is torch.float32 else dtype

    def validate_core(self, core: ArchCore, config: ArchModelConfig) -> None:
        config = _require_config(config)
        if (core.spec.stream("video").source_encoder is None) != config.cached_video_only:
            raise ValueError("InternW0 video source_encoder disagrees with the cached video input contract")
        uses_vlm = "vlm" in core.spec.stream("action").cross_kv_slots
        width = core.spec.condition("vlm").width if uses_vlm else None
        if width != config.action_vlm_context_width:
            raise ValueError(
                f"Action VLM width {width} disagrees with config.action_vlm_context_width="
                f"{config.action_vlm_context_width}")
        if self.vlm is not None:
            if self.vlm.context_dim != width:
                raise ValueError(f"Online VLM hidden width {self.vlm.context_dim} does not match action width {width}")
        elif config.has_online_vlm:
            raise ValueError("Online VLM requires a built encoder. Use from_pretrained(config) or pass vlm=encoder")

        if not isinstance(core, WorldModel):
            return
        # A directly supplied core can carry a layout built outside from_spec.
        validate_internw0_layout(core.spec, core.layout)
        hint = "Use build_core(spec, config=config) or from_pretrained(config)"
        engine = core.engine
        if (isinstance(engine, JointAttentionEngine)
                and engine.checkpoint_mixed_attn != config.mot_checkpoint_mixed_attn):
            raise ValueError(
                f"Core checkpoint_mixed_attn={engine.checkpoint_mixed_attn} disagrees with "
                f"config.mot_checkpoint_mixed_attn={config.mot_checkpoint_mixed_attn}. {hint}")
        video = core.blocks["video"]
        expected = self._rope_base_dtype_for(config)
        if isinstance(video, WanDiTStream) and video.rope_base_dtype != expected:
            raise ValueError(
                f"Video rope_base_dtype={video.rope_base_dtype} disagrees with "
                f"config.dtype={config.dtype} (expected {expected}). {hint}")

    # Preprocessing hooks: bound as methods, so each receives the model.
    prepare_sample = prepare_internw0_sample
    target_latents = internw0_target_latents
    condition_transform = internw0_condition_transform

    # Opt-in declarations read by ArchModelBase.
    spec_checks = (validate_internw0_spec,)

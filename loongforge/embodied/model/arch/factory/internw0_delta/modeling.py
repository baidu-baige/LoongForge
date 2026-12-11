# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing InternW0-Delta model on the dual-stream Wan shell.

The class is a declaration only, matching ``factory/vpp2/modeling.py``:
shared engine policies, stream blocks, noising/masking orchestration, DP loss
reducers and frozen towers live in the ``arch`` framework; preprocessing hooks
live in ``preprocess.py``; and checkpoint remapping lives in ``transfer.py``.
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
    validate_internw0_spec,
)
from .transfer import internw0_delta_to_arch

__all__ = ["InternW0DeltaArchModel"]


@register_model("internw0_delta")
class InternW0DeltaArchModel(DualStreamWanBase):
    """The InternW0-Delta world model."""

    config_cls = InternW0DeltaConfig
    transfer = staticmethod(internw0_delta_to_arch)
    core_options = {
        "engine_cls": JointAttentionEngine,
        "engine_options": {"compiled_flex": True, "flex_dense_fallback": True},
    }
    tower_sources = {
        **DualStreamWanBase.tower_sources,
        "vae": replace(
            DualStreamWanBase.tower_sources["vae"],
            path_field="vae_weight_path",
            fallback_path_field="model_id",
            require_weights_field="require_vae_weights",
        ),
        "vlm": TowerSource(
            condition="vlm",
            required=False,
            lazy=True,
            config_field="action_vlm_encoder",
        ),
    }
    allow_latent_video = True
    passthrough_keys = {
        "memory_video_anchor_is_pad": torch.bool,
        "memory_video_recent_is_pad": torch.bool,
        "action_loss_weighted_valid_cells": torch.bool,
        "action_loss_weighted_valid_cells_pool": torch.bool,
        "action_dim_loss_weight": torch.float32,
        "action_loss_weight": torch.float32,
        "action_loss_pool_count": None,
    }
    _validated_action_pool_count: Optional[int] = None

    @classmethod
    def tower_options_for(cls, name: str, config: ArchModelConfig, *, encoder: Spec) -> Dict[str, Any]:
        if name == "vae" and encoder.impl is WanVaeEncoder:
            return {"scale_dtype": resolve_dtype(config.dtype)}
        return {}

    @classmethod
    def core_options_for(cls, config: Optional[ArchModelConfig]) -> Dict[str, Any]:
        options = dict(cls.core_options)
        engine_options = dict(options.get("engine_options", {}))
        options["engine_options"] = engine_options
        if not isinstance(config, InternW0DeltaConfig):
            return options
        engine_options["checkpoint_mixed_attn"] = bool(config.mot_checkpoint_mixed_attn)
        options["block_options"] = {
            "video": {"rope_base_dtype": cls._rope_base_dtype_for(config)},
        }
        return options

    @staticmethod
    def _rope_base_dtype_for(config: InternW0DeltaConfig) -> torch.dtype:
        """Return the RoPE base precision for ``config`` (reduced precision quantizes bases; FP32 stays FP64)."""
        dtype = resolve_dtype(config.dtype)
        return torch.float64 if dtype is torch.float32 else dtype

    def validate_core(self, core: ArchCore, config: ArchModelConfig) -> None:
        if not isinstance(core, WorldModel) or not isinstance(config, InternW0DeltaConfig):
            return
        if isinstance(core.engine, JointAttentionEngine):
            expected_ckpt = bool(config.mot_checkpoint_mixed_attn)
            if core.engine.checkpoint_mixed_attn != expected_ckpt:
                raise ValueError(
                    f"{type(self).__name__}: core.engine.checkpoint_mixed_attn="
                    f"{core.engine.checkpoint_mixed_attn} disagrees with "
                    f"config.mot_checkpoint_mixed_attn={expected_ckpt}; "
                    "build the core with build_core(spec, config=config) or from_pretrained(config)"
                )
        if "video" in core.blocks:
            video_block = core.blocks["video"]
            expected_rope = self._rope_base_dtype_for(config)
            if isinstance(video_block, WanDiTStream) and video_block.rope_base_dtype != expected_rope:
                raise ValueError(
                    f"{type(self).__name__}: video stream rope_base_dtype={video_block.rope_base_dtype} "
                    f"disagrees with config.dtype={resolve_dtype(config.dtype)} (expected {expected_rope}); "
                    "build the core with build_core(spec, config=config) or from_pretrained(config)"
                )

    # Preprocessing hooks: bound as methods, so each receives the model.
    prepare_sample = prepare_internw0_sample
    target_latents = internw0_target_latents
    condition_transform = internw0_condition_transform

    # Opt-in declarations read by ArchModelBase.
    spec_checks = (validate_internw0_spec,)

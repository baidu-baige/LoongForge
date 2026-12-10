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

from loongforge.embodied.model.registry import register_model

from ...streams.engine import JointAttentionEngine
from ..base import TowerSource
from ..families import DualStreamWanBase
from .config import InternW0DeltaConfig
from .preprocess import (
    cast_wan_vae_scale,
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
            post_build=cast_wan_vae_scale,
        ),
        "vlm": TowerSource(
            condition="vlm",
            required=False,
            lazy=True,
            config_field="action_vlm_encoder",
        ),
    }
    quantize_rope_base = True
    checkpoint_mixed_attn_field = "mot_checkpoint_mixed_attn"
    allow_latent_video = True
    passthrough_keys = (
        "memory_video_anchor_is_pad",
        "memory_video_recent_is_pad",
        "action_loss_weighted_valid_cells",
        "action_loss_weighted_valid_cells_pool",
    )
    float_passthrough_keys = (
        "action_dim_loss_weight",
        "action_loss_weight",
    )
    metadata_passthrough_keys = (
        "action_loss_pool_count",
    )

    # Preprocessing hooks: bound as methods, so each receives the model.
    prepare_sample = prepare_internw0_sample
    target_latents = internw0_target_latents
    condition_transform = internw0_condition_transform

    # Opt-in declarations read by ArchModelBase.
    spec_checks = (validate_internw0_spec,)

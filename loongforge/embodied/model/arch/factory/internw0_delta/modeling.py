# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing InternW0-Delta model on the dual-stream Wan shell.

The shell binds runtime options and frozen towers to the declared topology.
Preprocessing hooks live in ``preprocess.py`` and checkpoint remapping in
``transfer.py``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from loongforge.embodied.model.registry import register_model

from ...spec.core import Spec
from ...towers import build_wan_vae
from ..base import ArchCore, ArchModelConfig, resolve_dtype
from ..families import DualStreamWanBase
from .config import InternW0DeltaConfig
from .preprocess import (
    internw0_condition_transform,
    internw0_target_latents,
    prepare_internw0_sample,
)
from .transfer import internw0_delta_to_arch

__all__ = ["InternW0DeltaArchModel"]


@register_model("internw0_delta")
class InternW0DeltaArchModel(DualStreamWanBase):
    """The InternW0-Delta world model."""

    config_cls = InternW0DeltaConfig
    transfer = staticmethod(internw0_delta_to_arch)
    core_options = {
        **DualStreamWanBase.core_options,
        "engine_options": {"compiled_flex": True, "flex_dense_fallback": True},
    }
    allow_latent_video = True

    @classmethod
    def tower_options_for(cls, name: str, config: ArchModelConfig, *, encoder: Spec) -> Optional[Dict[str, Any]]:
        if name == "vlm":
            return {"config": config.action_vlm_encoder}
        if name != "vae":
            return super().tower_options_for(name, config, encoder=encoder)
        options: Dict[str, Any] = {
            "path": config.vae_weight_path or config.model_id or "",
            "require_weights": config.require_vae_weights,
            "strict": config.require_vae_weights,
        }
        if encoder.impl is build_wan_vae:
            options["scale_dtype"] = resolve_dtype(config.dtype)
        return options

    @property
    def vlm(self) -> torch.nn.Module | None:
        """Frozen online encoder, absent when training exclusively from cached features."""
        return self._rank_local_towers.get("vlm")

    @classmethod
    def core_options_for(cls, config: Optional[ArchModelConfig]) -> Dict[str, Any]:
        options = super().core_options_for(config)
        if config is not None:
            options["engine_options"] = {**options.get("engine_options", {}),
                                         "checkpoint_mixed_attn": config.mot_checkpoint_mixed_attn}
        return options

    def __init__(self, config: InternW0DeltaConfig, core: ArchCore | None = None,
                 **towers: torch.nn.Module | None) -> None:
        super().__init__(config, core, **towers)
        if self.vlm is None:
            if config.has_online_vlm:
                raise ValueError("Online VLM requires a built encoder. Use from_pretrained(config) or pass vlm=encoder")
        elif self.vlm.context_dim != config.action_vlm_context_width:
            raise ValueError(
                f"Online VLM hidden width {self.vlm.context_dim} does not match action width "
                f"{config.action_vlm_context_width}")

    # Preprocessing hooks: bound as methods, so each receives the model.
    prepare_sample = prepare_internw0_sample
    target_latents = internw0_target_latents
    condition_transform = internw0_condition_transform

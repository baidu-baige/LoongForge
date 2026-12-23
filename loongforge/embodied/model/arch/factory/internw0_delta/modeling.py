# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's arch model, registered under the ``internw0_delta`` key.

Everything that runs lives in ``DualStreamWanBase``. The batch hooks live in
``preprocess.py`` and the checkpoint rename table in ``transfer.py``. The
model only declares which config fields feed its towers and its engine.
"""

from __future__ import annotations

from loongforge.embodied.model.registry import register_model

from ..families import DualStreamWanBase
from .config import InternW0DeltaConfig
from .preprocess import internw0_target_latents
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
    engine_option_fields = {"checkpoint_mixed_attn": "mot_checkpoint_mixed_attn"}
    tower_config_fields = {
        "vae": {
            "path": ("vae_weight_path", "model_id"),
            "require_weights": "require_vae_weights",
            "strict": "require_vae_weights",
        },
        "vlm": {"config": "action_vlm_encoder"},
    }
    allow_latent_video = True
    target_latents = internw0_target_latents

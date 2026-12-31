# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""InternW0-Delta's composable model, registered under the ``internw0_delta`` key.

Everything that runs lives in ``VideoStreamFamilyBase``. The batch sources are
declared on the spec (``preprocess.py``) and the checkpoint rename table lives
in ``transfer.py``. The model only declares which config fields feed its
towers and its engine.
"""

from __future__ import annotations

from loongforge.models.embodied.registry import register_model

from ..families import VideoStreamFamilyBase
from .config import InternW0DeltaConfig
from .transfer import internw0_delta_to_arch

__all__ = ["InternW0DeltaArchModel"]


@register_model("internw0_delta")
class InternW0DeltaArchModel(VideoStreamFamilyBase):
    """The InternW0-Delta world model."""

    config_cls = InternW0DeltaConfig
    transfer = staticmethod(internw0_delta_to_arch)
    core_options = {
        **VideoStreamFamilyBase.core_options,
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

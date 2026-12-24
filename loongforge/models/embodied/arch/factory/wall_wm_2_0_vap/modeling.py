# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""WALL-WM 2.0 VAP training declarations."""

import torch

from loongforge.models.embodied.registry import register_model

from ..base import TowerSource
from ..families import VideoStreamFamilyBase
from ..families.video_stream_parallel import SplitLayerPlan
from .config import WallWm20VapConfig
from .preprocess import validate_vap_spec
from .transfer import load_vap_checkpoint

__all__ = ["WallWm20VapArchModel"]


@register_model("wall_wm_2_0_vap")
class WallWm20VapArchModel(VideoStreamFamilyBase):
    """VAP training shell with the VAE owned by the composite video stream."""

    config_cls = WallWm20VapConfig
    spec_checks = (validate_vap_spec,)
    sharding_plan = SplitLayerPlan()
    checkpoint_loader = staticmethod(load_vap_checkpoint)
    core_options = {
        **VideoStreamFamilyBase.core_options,
        "engine_options": {
            "invalid_query_self_loop": True,
            "checkpoint_scope": "joint_layer",
            "compiled_flex": True,
        },
    }
    tower_sources = {"vae": TowerSource(stream="video_text")}
    tower_dtypes = {"vae": torch.bfloat16, "text": torch.bfloat16}
    engine_option_fields = {
        "checkpoint_mixed_attn": "mot_checkpoint_mixed_attn",
        "flex_kernel_options": "flex_kernel_options",
    }
    tower_config_fields = {
        "vae": {"require_weights": "require_vae_weights"},
        "text": {
            "path": "qwen35_model_path",
            "model_id": "qwen35_model_id",
            "length": "tokenizer_max_len",
            "micro_batch": "qwen35_encode_micro_batch",
        },
    }

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pi05 model declaration; all networks are selected by its spec."""

import torch

from loongforge.models.embodied.registry import register_model

from ..families.vlm_stream import VlmStreamFamilyBase
from .config import Pi05ArchConfig
from .preprocess import Pi05BatchSource
from .transfer import pi05_to_arch

__all__ = ["Pi05ArchModel"]


@register_model("pi05_composable")
class Pi05ArchModel(VlmStreamFamilyBase):
    """Train a joint Gemma VLM/action expert through the shared stream core."""

    config_cls = Pi05ArchConfig
    transfer = staticmethod(pi05_to_arch)
    batch_source = Pi05BatchSource()
    module_dtypes = {
        "core.blocks.vlm.vision_tower": torch.float32,
        "core.blocks.vlm.multi_modal_projector": torch.float32,
        "core.blocks.*.blocks.*.input_layernorm": torch.float32,
        "core.blocks.*.blocks.*.post_attention_layernorm": torch.float32,
        "core.blocks.*.norm": torch.float32,
        "core.blocks.action.action_in_proj": torch.float32,
        "core.blocks.action.time_mlp_in": torch.float32,
        "core.blocks.action.time_mlp_out": torch.float32,
        "core.heads.action_flow.head": torch.float32,
    }
    metric_aliases = {"action_loss": "loss_action"}

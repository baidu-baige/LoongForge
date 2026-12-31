# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training declaration for the frozen Qwen3-VL recipe."""

import torch

from loongforge.models.embodied.registry import register_model

from ..base import TowerSource
from ..families.vlm_tower_dit import VlmTowerDitFamilyBase
from .config import Gr00tN1d7ArchConfig
from .preprocess import Gr00tBatchSource
from .transfer import gr00t_n1_7_to_arch


@register_model("gr00t_n1_7_composable")
class Gr00tN1d7ArchModel(VlmTowerDitFamilyBase):
    config_cls = Gr00tN1d7ArchConfig
    transfer = staticmethod(gr00t_n1_7_to_arch)
    batch_source = Gr00tBatchSource()
    tower_sources = {"vlm": TowerSource(condition="vlm_features", path_field=None)}
    tower_config_fields = {"vlm": {"model_name": "model_name", "select_layer": "select_layer"}}
    tower_dtypes = {"vlm": torch.float32}
    metric_aliases = {"action_loss": "loss_action"}

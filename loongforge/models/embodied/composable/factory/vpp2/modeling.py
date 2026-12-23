# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing VPP2 action-stage training on the video-stream family shell.

The class is a declaration only. The video stream and its head are frozen
(``frozen_streams`` / ``active_streams``, applied by ``ArchModelBase``); the
batch sources live on the spec and, with the invariant checks, in
``preprocess.py``; the i2v
channel block is built by core step 2 from ``cond_latent``'s encoder; the
split warm start comes from ``SplitCheckpointMixin``.
"""

from __future__ import annotations

import torch

from loongforge.models.embodied.registry import register_model

from ..checkpoint import SplitCheckpointMixin
from ..families import VideoStreamFamilyBase
from .config import Vpp2Config
from .preprocess import ACTION_LOSS_IS_PAD, REQUIRE_CONTEXT_MASK, validate_vpp2_action_spec
from .transfer import (VPP2_PROJECTION_MODULE_PATHS, vpp2_split_to_arch,
                       vpp2_to_arch)

__all__ = ["Vpp2ArchModel"]


@register_model("vpp2_composable")
class Vpp2ArchModel(SplitCheckpointMixin, VideoStreamFamilyBase):
    """The VPP2 world model, action stage."""

    config_cls = Vpp2Config
    transfer = staticmethod(vpp2_to_arch)
    frozen_streams = ("video",)
    active_streams = ("action",)
    tower_dtypes = {"vae": torch.float32, "image_encoder": torch.float16}

    # Opt-in declarations read by ArchModelBase.
    spec_checks = (validate_vpp2_action_spec,)
    batch_checks = (REQUIRE_CONTEXT_MASK, ACTION_LOSS_IS_PAD)
    metric_aliases = {"loss_action": "loss"}
    zero_metrics = ("loss_video",)

    # SplitCheckpointMixin declarations.
    split_sources = {"video": "dit", "action": "backbone_state_dict"}
    split_transfer = staticmethod(vpp2_split_to_arch)
    preserved_module_paths = VPP2_PROJECTION_MODULE_PATHS

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-facing VPP2 action-stage training on the dual-stream Wan shell.

The class is a declaration only. The video stream and its head are frozen
(``frozen_streams`` / ``active_streams``, applied by ``ArchModelBase``); the
pixel selection and invariant checks live in ``preprocess.py``; the i2v
channel block is built by core step 2 from ``cond_latent``'s encoder; the
split warm start comes from ``SplitCheckpointMixin``.
"""

from __future__ import annotations

import torch

from loongforge.embodied.model.registry import register_model

from ..checkpoint import SplitCheckpointMixin
from ..families import DualStreamWanBase
from ...streams.blocks.wan_clip import bind_wan_clip_contract
from .config import Vpp2Config
from .preprocess import (action_loss_is_pad, require_context_mask,
                         validate_vpp2_action_spec, vpp2_condition_clips,
                         vpp2_target_latents)
from .transfer import (VPP2_PROJECTION_MODULE_PATHS, vpp2_split_to_arch,
                       vpp2_to_arch)

__all__ = ["Vpp2ArchModel"]


@register_model("vpp2")
class Vpp2ArchModel(SplitCheckpointMixin, DualStreamWanBase):
    """The VPP2 world model, action stage."""

    config_cls = Vpp2Config
    transfer = staticmethod(vpp2_to_arch)
    frozen_streams = ("video",)
    active_streams = ("action",)
    tower_dtypes = {"vae": torch.float32, "image_encoder": torch.float16}
    passthrough_keys = ("action_is_pad", "action_loss_is_pad",
                        "action_terminal_mask", "context_mask")
    bind_image_encoder = staticmethod(bind_wan_clip_contract)

    # Preprocessing hooks: bound as methods, so each receives the model.
    condition_clips = vpp2_condition_clips
    target_latents = vpp2_target_latents

    # Opt-in declarations read by ArchModelBase.
    spec_checks = (validate_vpp2_action_spec,)
    batch_checks = (require_context_mask, action_loss_is_pad)
    unsupported_config_flags = ("gradient_checkpointing",)
    metric_aliases = {"loss_action": "loss"}
    zero_metrics = ("loss_video",)

    # SplitCheckpointMixin declarations.
    split_sources = {"video": ("video_checkpoint_path", "dit"),
                     "action": ("action_dit_pretrained_path",
                                "backbone_state_dict")}
    split_transfer = staticmethod(vpp2_split_to_arch)
    preserved_module_paths = VPP2_PROJECTION_MODULE_PATHS
    preserved_source_field = "projection_init_checkpoint"

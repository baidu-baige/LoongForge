# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LoongForge regional compilation for RLinf's LingBot-VLA 2.0 policy."""

import os

import torch
from omegaconf import DictConfig
from rlinf.models.embodiment.lingbotvlav2.lingbotvlav2_action_model import (
    LingbotVLAV2ActionModel,
)


def build_policy(cfg: DictConfig, torch_dtype: torch.dtype) -> LingbotVLAV2ActionModel:
    """Use the native PPO contract with compiled vision MLPs."""
    policy = LingbotVLAV2ActionModel(cfg, torch_dtype=torch_dtype)
    # The vision attention splits inputs using runtime sequence lengths.
    # Compile the MLP in place so parameter names and FSDP ownership stay intact.
    disable_mlp_compile = os.environ.get("LINGBOT_DISABLE_MLP_COMPILE", "").lower()
    if disable_mlp_compile not in {"1", "true", "yes"}:
        for block in policy.vla_model.model.qwenvl_with_expert.qwenvl.visual.blocks:
            block.mlp.compile(dynamic=False)
    return policy

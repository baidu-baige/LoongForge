# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
# Adapted from Megatron-Bridge under the Apache-2.0 License:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/src/megatron/bridge/models/kimi/kimi_k3_layers.py

"""Kimi K3 latent-MoE extension."""

from copy import copy

import torch
from megatron.core.transformer.moe.moe_layer import MoELayer

from .kimi_k3_ops import RMSNorm, sum_grads_across_tp


class KimiK3MoELayer(MoELayer):
    """MCore MoE layer with K3's latent projections and post-combine RMSNorm."""

    def __init__(self, config, *args, **kwargs) -> None:
        latent_size = config.moe_latent_size
        if not latent_size:
            raise ValueError("Kimi K3 MoE layers require a non-zero moe_latent_size")
        config = copy(config)
        config.moe_use_norm_before_up_proj = False
        super().__init__(config, *args, **kwargs)
        config.moe_use_norm_before_up_proj = True
        self.routed_expert_norm = RMSNorm(latent_size, self.config.layernorm_epsilon).to(
            device=torch.cuda.current_device(), dtype=self.config.params_dtype
        )
        sum_grads_across_tp(self.routed_expert_norm)

    @property
    def fc2_norm(self):
        """Expose the checkpoint's routed-expert norm at the MCore post-combine site."""
        return self.routed_expert_norm


__all__ = ["KimiK3MoELayer"]

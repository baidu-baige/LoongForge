# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's arch model under the ``lingbot_va`` registry key.

Everything that executes lives in ``SingleStreamBase`` / ``SingleStreamCore``.
This module only binds the registry key, config class, checkpoint rename table,
and FP8 target pattern. Legacy ``legacy_lingbot_va`` remains owned by
``LingBotVAEmbodiedModel``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import Tensor

from loongforge.embodied.model.lingbot_va.features import feature_enabled
from loongforge.embodied.model.registry import register_model

from ..families.single_stream import SingleStreamBase
from .config import LingbotVaConfig
from .transfer import (
    LINGBOT_VA_DROP,
    LINGBOT_VA_OPTIONAL_DROP,
    LINGBOT_VA_RENAME_RULES,
    lingbot_va_to_arch,
)

__all__ = ["LingbotVaModel"]


@register_model("lingbot_va")
class LingbotVaModel(SingleStreamBase):
    """LingBot-VA world-action model on the ``single_stream`` arch stack."""

    config_cls = LingbotVaConfig
    transfer = staticmethod(lingbot_va_to_arch)
    safetensors_rules = LINGBOT_VA_RENAME_RULES
    safetensors_drop = LINGBOT_VA_DROP
    safetensors_optional_drop = LINGBOT_VA_OPTIONAL_DROP

    @staticmethod
    def default_fp8_targets() -> Dict[str, Any]:
        """Target the shared Wan trunk blocks under ``core.trunk.blocks``."""
        return {
            "module_patterns": ["core.trunk.blocks"],
            "skip_modules": [],
        }

    def stochastic_generators(
        self, latents: Tensor
    ) -> Tuple[Optional[torch.Generator], Optional[torch.Generator]]:
        """Reproduce legacy's per-microbatch RNG protocol when the switch is on.

        Mirrors ``LingBotVAEmbodiedModel._prepare_input_dict``: seed ``42 +
        microbatch``, reseed the global streams, and hand the core explicit
        generators so timesteps, noise, chunk and window sizes are a pure function
        of the microbatch index and can be compared step by step against legacy.
        """
        if not feature_enabled("LINGBOT_VA_FIXED_MICROBATCH_RNG"):
            return None, None
        microbatch = getattr(self, "_microbatch_index", 0)
        self._microbatch_index = microbatch + 1
        seed = 42 + microbatch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
        cuda_gen = None
        if latents.is_cuda:
            cuda_gen = torch.Generator(device=latents.device).manual_seed(seed)
        return cpu_gen, cuda_gen

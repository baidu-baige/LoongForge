# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's arch model, registered under the ``arch_lingbot_va`` key.

It sits in the Wan family and changes three things there: the engine is
``SharedTrunkEngine``, the video stream reads cached latents (no VAE), and the
action stream keeps the dataset's FP32 actions, which the reference noises in
FP32 before its BF16 entry.

The dataset yields actions and their mask as ``[B, action_dim, F, T, 1]``;
``prepare_sample`` rearranges both to the token-major ``[B, F * T,
action_dim]`` the action stream, its head and its loss read.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional

from torch import Tensor

from loongforge.embodied.model.registry import register_model

from ...streams.engine import SharedTrunkEngine
from ..base import ArchModelConfig
from ..families import DualStreamWanBase
from .config import LingbotVaConfig
from .transfer import lingbot_va_to_arch, read_lingbot_va_checkpoint

__all__ = ["LingbotVaModel"]

logger = logging.getLogger(__name__)


def _token_major(value: Tensor) -> Tensor:
    """``[B, C, F, T, 1]`` to ``[B, F * T, C]``, the reference's ``b c f t 1 -> b (f t) c``."""
    if value.ndim != 5 or value.shape[-1] != 1:
        raise ValueError(f"LingBot-VA actions must be [B, action_dim, F, T, 1], got {tuple(value.shape)}")
    return value.squeeze(-1).permute(0, 2, 3, 1).flatten(1, 2)


@register_model("arch_lingbot_va")
class LingbotVaModel(DualStreamWanBase):
    """The LingBot-VA world-action model on the arch stack."""

    config_cls = LingbotVaConfig
    engine_cls = SharedTrunkEngine
    transfer = staticmethod(lingbot_va_to_arch)
    allow_latent_video = True
    preserve_input_dtype = ("action",)

    @classmethod
    def core_options_for(cls, config: Optional[ArchModelConfig]) -> Dict[str, Any]:
        options = super().core_options_for(config)
        if isinstance(config, LingbotVaConfig):
            options["engine_options"] = {**options.get("engine_options", {}),
                                         "compiled_flex": config.compiled_flex,
                                         "checkpoint_layers": config.checkpoint_layers}
        return options

    def prepare_sample(self, sample: Mapping[str, Any], device: Any) -> Dict[str, Any]:
        """Rearrange actions and their mask to the token-major stream layout."""
        out = dict(sample)
        for key in ("actions", "actions_mask"):
            out[key] = _token_major(self._require(sample, key))
        return out

    def target_latents(self, sample: Mapping[str, Any], video: Optional[Tensor]) -> Tensor:
        """The cached ``[B, C, F, H, W]`` latents, on the model's device and dtype."""
        del video
        device = next(self.core.parameters()).device
        return self._require(sample, "latents").to(device=device, dtype=self._dtype)

    def load_pretrained(self, path: str, device: Any = None) -> Optional[int]:
        """Strictly load a Diffusers ``transformer/`` checkpoint directory.

        Args:
            path: The model directory or its ``transformer/`` subdirectory.
            device: Optional device to move the model to afterwards.

        Returns:
            ``None``: the checkpoint records no optimizer step.
        """
        mapped = lingbot_va_to_arch(read_lingbot_va_checkpoint(path), target_spec=self.spec)
        self.core.load_state_dict(mapped, strict=True)
        logger.info("[arch] LingBot-VA weights loaded from %s", path)
        if device is not None:
            self.to(device)
        return None

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's arch model, registered under the ``lingbot_va_arch`` key.

Everything that runs lives in ``DualStreamWanBase``. The batch hooks live in
``preprocess.py`` and the checkpoint rename table in ``transfer.py``. The shell
keeps the action dtype so that noising runs in the dataset's precision, as
upstream does.
"""

from __future__ import annotations

from loongforge.embodied.model.registry import register_model

from ...streams.blocks.wan_fused_kernels import block64_flex
from ..families import DualStreamWanBase
from .config import LingBotVAConfig
from .preprocess import lingbot_target_latents, prepare_lingbot_sample
from .transfer import lingbot_va_to_arch

__all__ = ["LingBotVAArchModel"]


@register_model("lingbot_va_arch")
class LingBotVAArchModel(DualStreamWanBase):
    """The LingBot-VA world model on the arch stack."""

    config_cls = LingBotVAConfig
    transfer = staticmethod(lingbot_va_to_arch)
    core_options = {**DualStreamWanBase.core_options, "engine_options": {"flex_kernel": block64_flex}}
    allow_latent_video = True
    cast_streams = False
    target_latents = lingbot_target_latents
    prepare_sample = prepare_lingbot_sample

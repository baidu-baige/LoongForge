# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LingBot-VA's arch model, registered under the ``lingbot_va_arch`` key.

Everything that runs lives in ``VideoStreamFamilyBase``. The batch sources are
declared on the spec (``preprocess.py``) and the checkpoint rename table lives
in ``transfer.py``.
"""

from __future__ import annotations

from loongforge.models.embodied.registry import register_model

from ...streams.blocks.wan_fused_kernels import block64_flex
from ..families import VideoStreamFamilyBase
from .config import LingBotVAConfig
from .transfer import lingbot_va_to_arch

__all__ = ["LingBotVAArchModel"]


@register_model("lingbot_va_arch")
class LingBotVAArchModel(VideoStreamFamilyBase):
    """The LingBot-VA world model on the arch stack."""

    config_cls = LingBotVAConfig
    transfer = staticmethod(lingbot_va_to_arch)
    core_options = {**VideoStreamFamilyBase.core_options, "engine_options": {"flex_kernel": block64_flex}}

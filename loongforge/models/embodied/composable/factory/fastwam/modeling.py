# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FastWAM's composable model, registered under the ``fastwam`` key.

Everything that runs lives in ``VideoStreamFamilyBase``. What this module adds is
the registry key and the config class ``from_pretrained`` accepts; the rename
table is this package's own ``fastwam_to_arch``.

The shell deliberately declares no ``frozen_streams`` / ``active_streams`` and
binds no preprocessing hook: FastWAM trains the video and the action stream
jointly, so the family default path (full-video VAE encoding, first-frame
condition source) is what it wants.
"""

from __future__ import annotations

from loongforge.models.embodied.registry import register_model

from ..families import VideoStreamFamilyBase
from .config import FastwamConfig
from .transfer import fastwam_to_arch

__all__ = ["FastwamModel"]


@register_model("fastwam_composable")
class FastwamModel(VideoStreamFamilyBase):
    """The FastWAM world model on the composable stack."""

    config_cls = FastwamConfig
    transfer = staticmethod(fastwam_to_arch)

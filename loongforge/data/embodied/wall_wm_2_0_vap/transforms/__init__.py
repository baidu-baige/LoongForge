# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batch preparation for WALL-WM 2.0 VAP."""

from ...transforms.registry import register_transform_builder
from .data_configuration_wall_wm_2_0_vap import WallWm20VapDataConfig
from .wall_wm_2_0_vap_collator import WallWm20VapPreparedBatch, WallWm20VapPreprocessor


@register_transform_builder("wall_wm_2_0_vap")
def build_vap_transforms(_context):
    """x2robot processes its own samples and synthetic windows are already prepared."""
    return []


__all__ = ["WallWm20VapDataConfig", "WallWm20VapPreparedBatch", "WallWm20VapPreprocessor"]

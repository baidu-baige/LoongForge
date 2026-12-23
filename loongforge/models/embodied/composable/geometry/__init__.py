# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L0 geometry: token-grid arithmetic, the label and segment tables, and the ``phase`` label (Lane A)."""

from __future__ import annotations

from .layout import LabelView, SegmentRange, TokenLayout
from .phases import CONDITION, REAL_VIDEO, Phase, condition_phases, phase_labels
from .spec import GeometrySpec

__all__ = [
    # spec
    "GeometrySpec",
    # layout
    "SegmentRange", "TokenLayout", "LabelView",
    # phases
    "Phase", "CONDITION", "REAL_VIDEO", "condition_phases", "phase_labels",
]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO-Long: one Franka arm, agentview as ``video`` and eye_in_hand as ``wrist``.

The parallel gripper is annotated with FLORA's ``yam`` gripper profile.
"""

from .base import DatasetProfile

SPEC = DatasetProfile(
    name="libero_long",
    annotation_profile="yam",
    score_task_fields=("task", "instruction"),
    instruction_fields=("instruction",),
)

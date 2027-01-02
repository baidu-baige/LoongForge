# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""PhysicalAI Human-1M egocentric human videos: single view, ``human`` profile."""

from .base import DatasetProfile

SPEC = DatasetProfile(
    name="human1m",
    annotation_profile="human",
    score_task_fields=("task", "task_summary_from_subtasks"),
    instruction_fields=("instruction",),
)

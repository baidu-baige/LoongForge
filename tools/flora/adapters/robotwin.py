# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboTwin bimanual robot videos, annotated with the ``yam`` profile."""

from .base import DatasetProfile

SPEC = DatasetProfile(
    name="robotwin",
    annotation_profile="yam",
    score_task_fields=("task", "instruction"),
    instruction_fields=("instruction",),
)

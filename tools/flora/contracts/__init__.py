# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Versioned data contracts used between adapters and pipeline steps."""

from .jobs import AnnotationJob, ScoreJob

__all__ = ["AnnotationJob", "ScoreJob"]

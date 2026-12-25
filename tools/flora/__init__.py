# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FLORA orchestration helpers for LoongForge.

The upstream FLORA checkout remains an external dependency.  Code here only
adapts manifests, schedules work, and invokes the upstream public or pinned
model entry points without storing data or weights in the repository.
"""

__version__ = "0.1.0"

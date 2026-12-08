# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""fastwam: spec provider and checkpoint rename table; no model class of its own."""

from . import spec  # noqa: F401  importing is registering
from .transfer import fastwam_to_arch

__all__ = ["fastwam_to_arch"]

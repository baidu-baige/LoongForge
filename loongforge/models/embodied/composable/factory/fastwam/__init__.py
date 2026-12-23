# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""fastwam: the whole composable model -- spec provider, config, model, rename table."""

from . import spec  # noqa: F401  importing is registering
from .config import FastwamConfig
from .modeling import FastwamModel
from .transfer import fastwam_to_arch

__all__ = ["FastwamConfig", "FastwamModel", "fastwam_to_arch"]

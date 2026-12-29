# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Locate configuration files in a wheel or in the source checkout."""

from pathlib import Path

_package_dir = Path(__file__).resolve().parent
_packaged_configs = _package_dir / "configs"
CONFIGS_DIR = _packaged_configs if _packaged_configs.is_dir() else _package_dir.parent / "configs"

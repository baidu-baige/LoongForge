# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Register a LeRobot config without importing the policy or opening resources."""

from importlib.util import find_spec
from typing import TYPE_CHECKING

__all__: list[str] = []

# The transport-only installation intentionally has no LeRobot. LeRobot's
# plugin discovery imports this package after the control extra is installed.
if TYPE_CHECKING or find_spec("lerobot") is not None:
    from .configuration_loongforge import LoongForgeConfig

    __all__ = ["LoongForgeConfig"]

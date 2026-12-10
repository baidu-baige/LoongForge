# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""lingbot_va: spec provider, config, model shell, and checkpoint rename table."""

from . import spec  # noqa: F401  importing is registering
from .config import LingbotVaConfig
from .modeling import LingbotVaModel
from .transfer import (
    LINGBOT_VA_DROP,
    LINGBOT_VA_OPTIONAL_DROP,
    LINGBOT_VA_RENAME_RULES,
    lingbot_va_to_arch,
)

__all__ = [
    "LINGBOT_VA_DROP",
    "LINGBOT_VA_OPTIONAL_DROP",
    "LINGBOT_VA_RENAME_RULES",
    "LingbotVaConfig",
    "LingbotVaModel",
    "lingbot_va_to_arch",
]

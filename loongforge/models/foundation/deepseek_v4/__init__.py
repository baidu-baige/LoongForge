# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 model implementation."""

from .deepseek_v4_config import DeepseekV4Config

__all__ = ["DeepseekV4Config", "DeepseekV4Model"]


def __getattr__(name):
    if name == "DeepseekV4Model":
        from .deepseek_v4_model import DeepseekV4Model

        globals()[name] = DeepseekV4Model
        return DeepseekV4Model
    raise AttributeError(name)

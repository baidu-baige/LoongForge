# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

from .errors import ConfigError


def require(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"missing required field: {context}.{key}")
    return mapping[key]


def positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{name} must be a positive integer, got {value!r}")
    return value


def nonnegative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be numeric, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ConfigError(f"{name} must be finite and nonnegative, got {value!r}")
    return result


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result

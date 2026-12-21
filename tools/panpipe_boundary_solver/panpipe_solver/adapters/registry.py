# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Callable

from ..errors import ConfigError
from .inline import InlineModelAdapter
from .loongforge import LoongForgeAdapter

AdapterFactory = Callable[[], Any]
_ADAPTERS: dict[str, AdapterFactory] = {
    "inline": InlineModelAdapter,
    "loongforge": LoongForgeAdapter,
}


def register_model_adapter(name: str, factory: AdapterFactory) -> None:
    if not name:
        raise ValueError("model adapter name cannot be empty")
    _ADAPTERS[name] = factory


def create_model_adapter(name: str) -> Any:
    try:
        return _ADAPTERS[name]()
    except KeyError as error:
        choices = ", ".join(sorted(_ADAPTERS))
        raise ConfigError(
            f"unknown model loader {name!r}; registered loaders: {choices or 'none'}"
        ) from error

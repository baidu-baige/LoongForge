# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..config import InputConfig
from ..errors import ConfigError
from ..utils import deep_merge
from .layer_types import derive_layer_types, derive_mtp_layer_type


class InlineModelAdapter:
    """Load canonical model parameters declared directly in the input YAML."""

    def load_model(self, config: InputConfig) -> dict[str, Any]:
        section = config.section("model")
        if section.get("loader") != "inline":
            raise ConfigError("InlineModelAdapter requires model.loader: inline")
        parameters = section.get("parameters", {})
        if not isinstance(parameters, dict) or not parameters:
            raise ConfigError("inline model requires a non-empty model.parameters mapping")
        overrides = section.get("runtime_overrides", {})
        if not isinstance(overrides, dict):
            raise ConfigError("model.runtime_overrides must be a mapping")
        model = deep_merge(parameters, overrides)
        expected = section.get("expected", {})
        if not isinstance(expected, dict):
            raise ConfigError("model.expected must be a mapping")
        aliases = {"family": "model_type", "num_decoder_layers": "num_layers"}
        for key, expected_value in expected.items():
            actual = model.get(aliases.get(key, key))
            if actual != expected_value:
                raise ConfigError(
                    f"model expected {key}={expected_value!r}, but inline parameters contain {actual!r}"
                )
        model["_source_path"] = f"inline:{Path(os.path.relpath(config.path, config.path.parent)).as_posix()}"
        return model

    @staticmethod
    def layer_types(model: dict[str, Any]) -> list[str] | None:
        return derive_layer_types(model)

    @staticmethod
    def mtp_layer_type(model: dict[str, Any]) -> str | None:
        return derive_mtp_layer_type(model)

    @staticmethod
    def indexer_owner(layer_index: int, model: dict[str, Any]) -> bool:
        return True

    @staticmethod
    def validate_partition(boundaries: list[int], model: dict[str, Any]) -> None:
        layers = int(model["num_layers"])
        if boundaries[0] != 0 or boundaries[-1] != layers:
            raise ConfigError("pipeline decoder boundaries must start at 0 and end at num_layers")
        if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
            raise ConfigError("pipeline decoder boundaries must be strictly increasing")

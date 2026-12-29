# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from ..config import InputConfig
from ..errors import ConfigError
from ..utils import deep_merge
from .layer_types import derive_layer_types, derive_mtp_layer_type


class LoongForgeAdapter:
    """Load the architecture subset needed by the analytic cost builder."""

    def load_model(self, config: InputConfig) -> dict[str, Any]:
        section = config.section("model")
        if section.get("loader") != "loongforge":
            raise ConfigError("LoongForgeAdapter requires model.loader: loongforge")
        path = Path(str(section.get("config_path", ""))).expanduser()
        if not path.is_absolute():
            path = (config.path.parent / path).resolve()
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ConfigError(f"LoongForge model config does not exist: {path}") from error
        except yaml.YAMLError as error:
            raise ConfigError(f"invalid LoongForge model YAML: {error}") from error
        if not isinstance(raw, dict):
            raise ConfigError("LoongForge model config root must be a mapping")
        overrides = section.get("runtime_overrides", {})
        if not isinstance(overrides, dict):
            raise ConfigError("model.runtime_overrides must be a mapping")
        model = deep_merge(raw, overrides)
        expected = section.get("expected", {})
        aliases = {
            "family": "model_type",
            "num_decoder_layers": "num_layers",
        }
        for key, expected_value in expected.items():
            actual = model.get(aliases.get(key, key))
            if actual != expected_value:
                raise ConfigError(
                    f"model expected {key}={expected_value!r}, but source contains {actual!r}"
                )
        # Record the model config path relative to the input YAML so the
        # emitted metadata stays portable across machines.
        model["_source_path"] = Path(os.path.relpath(path, config.path.parent)).as_posix()
        return model

    @staticmethod
    def layer_types(model: dict[str, Any]) -> list[str] | None:
        return derive_layer_types(model)

    @staticmethod
    def mtp_layer_type(model: dict[str, Any]) -> str | None:
        return derive_mtp_layer_type(model)

    @staticmethod
    def indexer_owner(layer_index: int, model: dict[str, Any]) -> bool:
        frequency = int(model.get("dsa_indexer_topk_freq", 1))
        offset = max(int(model.get("dsa_indexer_skip_topk_offset", 0)), 1)
        number = layer_index + 1
        return frequency <= 1 or number <= offset or (number - offset) % frequency == 0

    def validate_partition(self, boundaries: list[int], model: dict[str, Any]) -> None:
        layers = int(model["num_layers"])
        if boundaries[0] != 0 or boundaries[-1] != layers:
            raise ConfigError("pipeline decoder boundaries must start at 0 and end at num_layers")
        if any(left >= right for left, right in zip(boundaries, boundaries[1:])):
            raise ConfigError("pipeline decoder boundaries must be strictly increasing")
        if int(model.get("dsa_indexer_topk_freq", 1)) > 1:
            for start in boundaries[:-1]:
                if not self.indexer_owner(start, model):
                    raise ConfigError(f"pipeline stage beginning at decoder layer {start} violates IndexShare")

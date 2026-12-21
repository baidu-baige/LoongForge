# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError
from .utils import require

SUPPORTED_SCHEMA = "panpipe-boundary-input/v1"


@dataclass(frozen=True)
class InputConfig:
    path: Path
    raw: dict[str, Any]

    def section(self, name: str) -> dict[str, Any]:
        value = require(self.raw, name, "root")
        if not isinstance(value, dict):
            raise ConfigError(f"{name} must be a mapping")
        return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"configuration file does not exist: {source}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"invalid YAML in {source}: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError("input YAML root must be a mapping")
    return data


def load_config(path: str | Path) -> InputConfig:
    source = Path(path).expanduser().resolve()
    raw = load_yaml(source)
    version = require(raw, "schema_version", "root")
    if version != SUPPORTED_SCHEMA:
        raise ConfigError(f"unsupported schema_version {version!r}; expected {SUPPORTED_SCHEMA!r}")
    for name in ("training", "parallel", "workload_model", "chunking", "solver", "artifacts"):
        value = require(raw, name, "root")
        if not isinstance(value, dict):
            raise ConfigError(f"{name} must be a mapping")

    # PanPipe activation recomputation keeps this many trailing chunks; range
    # validation (<= chunk_count) happens in the builder.
    keep = raw["training"].get("keep_activations_chunks")
    if keep is not None and (isinstance(keep, bool) or not isinstance(keep, int) or keep < 0):
        raise ConfigError("training.keep_activations_chunks must be a nonnegative integer")

    workload = raw["workload_model"]
    accounting = workload.get("accounting", {})
    if not isinstance(accounting, dict):
        raise ConfigError("workload_model.accounting must be a mapping")
    source_name = accounting.get("coefficient_source", "static_graph")
    if source_name not in {"static_graph", "predeclared", "predeclared_override"}:
        raise ConfigError(f"unsupported coefficient source: {source_name!r}")
    if source_name == "static_graph":
        model = require(raw, "model", "root")
        if not isinstance(model, dict):
            raise ConfigError("model must be a mapping")
    elif "model" in raw and not isinstance(raw["model"], dict):
        raise ConfigError("model must be a mapping when provided")

    architecture = raw.get("architecture", {})
    if not isinstance(architecture, dict):
        raise ConfigError("architecture must be a mapping")
    attention = architecture.get("attention", {})
    if not isinstance(attention, dict):
        raise ConfigError("architecture.attention must be a mapping")
    return InputConfig(path=source, raw=raw)

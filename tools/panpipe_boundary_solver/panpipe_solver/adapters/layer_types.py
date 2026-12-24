# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-decoder-layer attention type labels read from framework model configs.

Labels are the keys of ``architecture.layer_types`` in the solver input:

- ``full``: softmax attention over the whole prefix (MLA / GQA)
- ``linear``: linear recurrence (Gated DeltaNet, KDA)
- ``dsa``: DSA top-k sparse attention with a Lightning Indexer
- ``csa`` / ``hca`` / ``swa``: DeepSeek-V4 compressed sparse, heavily
  compressed, and sliding-window-only layers

A model with one homogeneous attention type yields ``None``.
"""
from __future__ import annotations

from typing import Any

from ..errors import ConfigError

_HF_LAYER_TYPES = {
    "full_attention": "full",
    "linear_attention": "linear",
    "deepseek_sparse_attention": "dsa",
    "dsa": "dsa",
    "kda": "linear",
}


def derive_layer_types(model: dict[str, Any]) -> list[str] | None:
    layers = _num_layers(model)
    ratios = model.get("csa_compress_ratios")
    if ratios is not None:
        values = _integer_list(ratios, "csa_compress_ratios")
        if len(values) < layers:
            raise ConfigError(
                f"csa_compress_ratios has {len(values)} entries, but the model has {layers} layers"
            )
        return [_compress_label(value) for value in values[:layers]]
    kda_layers = model.get("kimi_kda_layers")
    if kda_layers is not None:
        # Kimi numbers layers from 1.
        linear = set(_integer_list(kda_layers, "kimi_kda_layers"))
        if any(not 1 <= number <= layers for number in linear):
            raise ConfigError("kimi_kda_layers entries must lie within [1, num_layers]")
        return ["linear" if index + 1 in linear else "full" for index in range(layers)]
    declared = model.get("layer_types")
    if declared is not None:
        if not isinstance(declared, list) or len(declared) != layers:
            raise ConfigError(f"model layer_types must be a list of {layers} entries")
        labels = []
        for value in declared:
            if value not in _HF_LAYER_TYPES:
                raise ConfigError(
                    f"unknown model layer type {value!r}; known: {sorted(_HF_LAYER_TYPES)}"
                )
            labels.append(_HF_LAYER_TYPES[value])
        return labels
    interval = model.get("full_attention_interval")
    if interval is not None:
        if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
            raise ConfigError("full_attention_interval must be a positive integer")
        return ["full" if (index + 1) % interval == 0 else "linear" for index in range(layers)]
    if model.get("model_type") == "glm5_next":
        # Glm5NextConfig.__post_init__: every fourth layer is DSA, the rest KDA.
        return ["dsa" if index % 4 == 3 else "linear" for index in range(layers)]
    return None


def derive_mtp_layer_type(model: dict[str, Any]) -> str | None:
    """Attention type of the MTP block, when the framework fixes one."""
    ratios = model.get("csa_compress_ratios")
    if ratios is not None:
        # DeepSeek-V4 indexes the MTP block past the decoder stack, clamped to
        # the last entry of the ratio list.
        values = _integer_list(ratios, "csa_compress_ratios")
        return _compress_label(values[min(_num_layers(model), len(values) - 1)])
    if model.get("model_type") == "glm5_next" and model.get("layer_types") is None:
        return "dsa"
    return None


def _compress_label(ratio: int) -> str:
    if ratio == 0:
        return "swa"
    return "csa" if ratio == 4 else "hca"


def _num_layers(model: dict[str, Any]) -> int:
    layers = model.get("num_layers")
    if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0:
        raise ConfigError("model num_layers must be a positive integer")
    return layers


def _integer_list(value: Any, key: str) -> list[int]:
    if not isinstance(value, list) or not value or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value
    ):
        raise ConfigError(f"model {key} must be a non-empty list of nonnegative integers")
    return list(value)

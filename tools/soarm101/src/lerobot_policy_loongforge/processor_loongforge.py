# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native LeRobot processor composition without local model normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lerobot.processor import (
    DeviceProcessorStep,
    RenameObservationsProcessorStep,
    make_policy_processor_pipelines,
)

from .configuration_loongforge import LoongForgeConfig


def _device_options(options: dict[str, Any]) -> None:
    if set(options) - {"device"} or options.get("device", "cpu") != "cpu":
        raise ValueError("bridge processors only support device=cpu without dtype overrides")


def make_loongforge_pre_post_processors(
    config: LoongForgeConfig,
    dataset_stats: Any = None,
    *,
    preprocessor_overrides: dict[str, dict[str, Any]] | None = None,
    postprocessor_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[Any, Any]:
    config.validate_features()
    pre = preprocessor_overrides or {}
    post = postprocessor_overrides or {}
    if set(pre) - {"device_processor", "rename_observations_processor"} or set(post) - {"device_processor"}:
        raise ValueError("unsupported bridge processor override; normalization belongs to the remote model")
    _device_options(pre.get("device_processor", {}))
    _device_options(post.get("device_processor", {}))
    rename_options = pre.get("rename_observations_processor", {})
    if set(rename_options) - {"rename_map"}:
        raise ValueError("unsupported rename processor option")
    rename_map = rename_options.get("rename_map") or {}
    if not isinstance(rename_map, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in rename_map.items()):
        raise ValueError("rename_map must map string observation keys to string keys")
    # The native SyncInferenceEngine already prepares batch/CHW image tensors.
    # Do not add another batch dimension, image normalization, or action statistics.
    # dataset_stats is deliberately unused: model statistics are server-owned.
    return make_policy_processor_pipelines(
        input_steps=[RenameObservationsProcessorStep(rename_map=rename_map), DeviceProcessorStep(device="cpu")],
        output_steps=[DeviceProcessorStep(device="cpu")],
    )


def make_loongforge_pre_post_processors_from_pretrained(
    config: LoongForgeConfig,
    pretrained_path: str | Path,
    *,
    dataset_stats: Any = None,
    preprocessor_overrides: dict[str, dict[str, Any]] | None = None,
    postprocessor_overrides: dict[str, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Use LeRobot's existing hook instead of looking for serialized stats/weights."""
    path = Path(pretrained_path)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("bridge processors require a local config directory")
    return make_loongforge_pre_post_processors(
        config,
        dataset_stats,
        preprocessor_overrides=preprocessor_overrides,
        postprocessor_overrides=postprocessor_overrides,
    )

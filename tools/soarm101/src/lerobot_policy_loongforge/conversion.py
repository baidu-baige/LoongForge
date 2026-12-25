# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Convert only the validated batch=1 SO101 wire contract, without model statistics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .configuration_loongforge import LoongForgeConfig


def _cpu_float_tensor(value: Any, shape: tuple[int, ...], name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{name} must be a Tensor with shape {shape}")
    if value.device.type != "cpu" or value.layout != torch.strided or not value.is_floating_point():
        raise ValueError(f"{name} must be a strided floating-point CPU Tensor")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must contain only finite values")
    return value.detach()


def observation_to_payload(
    batch: dict[str, Any], config: LoongForgeConfig, episode_id: str, episode_step: int,
) -> dict[str, Any]:
    """Invert native CHW /255 preparation; views stay flat for the native server.

    The server wraps ``images`` into a batch-of-1. Do not wrap it here again.
    State is already in the configured SO101 joint order and physical units.
    """
    if not isinstance(batch, dict) or not all(isinstance(key, str) for key in batch):
        raise ValueError("observation must be a dictionary with string keys")
    observation_keys = {key for key in batch if key.startswith("observation.")}
    if observation_keys != set(config.input_features):
        raise ValueError("observation features must match configured state and camera keys")
    task = batch.get("task")
    if isinstance(task, (list, tuple)) and len(task) == 1:
        task = task[0]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a nonempty string or one-item string batch")
    state = _cpu_float_tensor(batch["observation.state"], (1, 6), "observation.state")
    if not config.gripper_range[0] <= float(state[0, -1]) <= config.gripper_range[1]:
        raise ValueError("observation.state gripper must be in [0, 100]")
    state = state[0].to(dtype=torch.float32).contiguous().numpy().copy()
    if not np.isfinite(state).all():
        raise ValueError("observation.state cannot be represented as finite float32")
    images = []
    for key in config.camera_keys:
        shape = (1, *config.input_features[key].shape)
        image = _cpu_float_tensor(batch[key], shape, key)
        if torch.any((image < 0) | (image > 1)).item():
            raise ValueError(f"{key} must be RGB CHW in [0, 1]")
        image = image[0].to(dtype=torch.float32).permute(1, 2, 0).numpy()
        # Round rather than truncate: k/255 from native preparation must recover k.
        images.append(np.ascontiguousarray(np.rint(image * 255).astype(np.uint8)))
    return {
        "images": images,
        "instructions": [task],
        "state": state,
        "episode_id": episode_id,
        "episode_step": episode_step,
        "return_action_chunk": False,
        "disable_action_cache": False,
    }


def _response_data(response: Any, message_type: str) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise RuntimeError("LoongForge response must be an object")
    if response.get("status") != "ok" or response.get("ok") is not True:
        error = response.get("error")
        message = error.get("message", "invalid success envelope") if isinstance(error, dict) else "invalid success envelope"
        operation = "inference" if message_type == "inference_result" else message_type
        raise RuntimeError(f"LoongForge {operation} failed: {message}")
    if response.get("type") != message_type or not isinstance(response.get("data"), dict):
        raise RuntimeError(f"LoongForge response must contain {message_type} data")
    return response["data"]


def validate_reset_response(response: Any, episode_id: str) -> None:
    """Require the native reset acknowledgement for the episode being cleared."""
    data = _response_data(response, "reset")
    if data.get("episode_id") != episode_id:
        raise RuntimeError("LoongForge reset episode_id mismatch")


def response_to_action(response: Any, config: LoongForgeConfig) -> torch.Tensor:
    """Require a successful native envelope and exactly one finite bounded joint6 row."""
    actions = _response_data(response, "inference_result").get("actions")
    if not isinstance(actions, np.ndarray) or actions.shape != (1, 6) or actions.dtype != np.float32:
        raise ValueError("LoongForge actions must be a float32 ndarray with shape (1, 6); chunks are not accepted")
    if not np.isfinite(actions).all():
        raise ValueError("LoongForge actions must contain only finite values")
    for index, name in enumerate(config.action_feature_names):
        bounds = config.action_limits[name]
        if bounds is None:
            if config.expected_checkpoint_sha256 is None or name == "gripper.pos":
                raise ValueError(f"unconfirmed action limit: {name}")
            continue  # No optional operator-specified clamp for this axis.
        # Compare in Python float precision; do not round a configured limit to float32.
        value = float(actions[0, index])
        if not bounds[0] <= value <= bounds[1]:
            raise ValueError(f"LoongForge action outside configured limits: {name}")
    # The transport decodes a read-only array backed by a message. Own a writable
    # copy for Torch, and never clip, normalize, trim extra dimensions, or queue it.
    return torch.from_numpy(actions.copy(order="C"))

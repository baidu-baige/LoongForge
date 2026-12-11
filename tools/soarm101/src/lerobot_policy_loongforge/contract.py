# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free SO101 contract validation shared by CLI checks and the plugin."""

from __future__ import annotations

import math
from typing import Any

ACTION_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_config(config: Any, *, deployment_ready: bool = False) -> None:
    require(isinstance(config, dict), "config must be an object")
    require(config.get("type") == "loongforge", "type must be loongforge")
    require(config.get("device") == "cpu", "the bridge supports device=cpu only")
    require(type(config.get("n_obs_steps")) is int and config["n_obs_steps"] == 1, "only the current observation is supported")
    for name in ("use_amp", "use_peft", "push_to_hub"):
        require(config.get(name) is False, f"{name} must be false")
    host = config.get("host")
    require(isinstance(host, str) and bool(host.strip()), "host must be nonempty")
    port = config.get("port")
    require(type(port) is int and 1 <= port <= 65535, "port must be an integer in 1..65535")
    require(type(config.get("use_infer_timeout", True)) is bool, "use_infer_timeout must be a boolean")
    for name in ("connect_timeout_s", "request_timeout_s"):
        value = config.get(name)
        require(finite_number(value) and value > 0, f"{name} must be finite and positive")
    require(config.get("action_feature_names") == list(ACTION_NAMES), "action names/order must match SO101 joint6")
    require(config.get("joint_unit") == "degrees", "the bridge requires joint_unit=degrees")
    require(config.get("action_semantics") == "absolute_joint_position", "only absolute joint targets are supported")
    require(config.get("gripper_range") == [0.0, 100.0], "gripper_range must be [0, 100]")
    require(
        config.get("normalization_mapping") == {"STATE": "IDENTITY", "VISUAL": "IDENTITY", "ACTION": "IDENTITY"},
        "client normalization must be IDENTITY; model-side statistics own normalization",
    )
    inputs = config.get("input_features")
    require(isinstance(inputs, dict), "input_features must be an object")
    require(inputs.get("observation.state") == {"type": "STATE", "shape": [6]}, "observation.state must be STATE[6]")
    require(type(inputs["observation.state"]["shape"][0]) is int, "state shape dimensions must be integers")
    outputs = config.get("output_features")
    require(outputs == {"action": {"type": "ACTION", "shape": [6]}}, "output must be ACTION[6]")
    require(type(outputs["action"]["shape"][0]) is int, "action shape dimensions must be integers")
    cameras = config.get("camera_keys")
    require(isinstance(cameras, list) and bool(cameras), "camera_keys must be a nonempty list")
    require(all(isinstance(key, str) and key.startswith("observation.images.") for key in cameras), "invalid camera key")
    require(len(cameras) == len(set(cameras)), "camera_keys must be unique")
    require(set(inputs) == {"observation.state", *cameras}, "camera mapping and input_features must agree")
    for key in cameras:
        feature = inputs[key]
        require(isinstance(feature, dict) and feature.get("type") == "VISUAL", f"{key} must be VISUAL")
        shape = feature.get("shape")
        require(
            isinstance(shape, list) and len(shape) == 3 and shape[0] == 3
            and all(type(size) is int and size > 0 for size in shape),
            f"{key} must have CHW shape [3, positive height, positive width]",
        )
    digest = config.get("expected_checkpoint_sha256")
    require(digest is None or (isinstance(digest, str) and len(digest) == 64
                               and all(c in "0123456789abcdef" for c in digest)),
            "expected_checkpoint_sha256 must be a lowercase SHA-256 digest")
    limits = config.get("action_limits")
    require(isinstance(limits, dict) and set(limits) == set(ACTION_NAMES), "action_limits must cover all six joints")
    for name, bounds in limits.items():
        if bounds is None:
            require(not deployment_ready or digest is not None, f"unconfirmed action limit: {name}")
            continue
        require(
            isinstance(bounds, list) and len(bounds) == 2
            and all(finite_number(value) for value in bounds) and bounds[0] < bounds[1],
            f"invalid action limit: {name}",
        )
    require(limits["gripper.pos"] == [0.0, 100.0], "gripper action limit must be [0, 100]")
    verified = config.get("checkpoint_contract_verified")
    require(type(verified) is bool, "checkpoint_contract_verified must be boolean")
    if deployment_ready:
        require(verified or digest is not None, "checkpoint contract has not been verified")

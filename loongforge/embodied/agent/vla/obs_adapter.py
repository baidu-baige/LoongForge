# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Translate agent observations and native ARX X5 joint commands."""

from typing import Any

import numpy as np

from loongforge.embodied.agent.core.types import Obs

ARMS = ("left", "right")
ARM_JOINTS = 6
ACTION_DIM = len(ARMS) * (ARM_JOINTS + 1)
CAMERA_NAMES = {
    "head": ("cam_head", "head", "primary"),
    "left": ("cam_left_wrist", "left"),
    "right": ("cam_right_wrist", "right"),
}


def joint_state(obs: Obs) -> tuple[np.ndarray, np.ndarray]:
    """Return per-arm joint angles and normalized gripper openings."""
    joints, grippers = [], []
    for arm in ARMS:
        state = obs.arms.get(arm)
        if state is None or state.joint_pos is None or state.gripper_open is None:
            raise ValueError(f"Missing joint or normalized gripper telemetry for {arm}")
        angles = np.asarray(state.joint_pos, dtype=np.float32)
        if angles.shape != (ARM_JOINTS,) or not np.isfinite(angles).all():
            raise ValueError(f"Expected {ARM_JOINTS} finite joint angles for {arm}")
        if not 0 <= state.gripper_open <= 1:
            raise ValueError(f"Invalid normalized gripper telemetry for {arm}")
        joints.append(angles)
        grippers.append(state.gripper_open)
    return np.stack(joints), np.asarray(grippers, dtype=np.float32)


def observation_to_eval(obs: Obs, instruction: str) -> dict[str, Any]:
    """Pack upright RGB and left/right joint+gripper state for eval builders."""
    images = {}
    for name, aliases in CAMERA_NAMES.items():
        for alias in aliases:
            if alias in obs.cameras:
                rgb = np.asarray(obs.cameras[alias].rgb)
                if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size or rgb.dtype != np.uint8:
                    raise ValueError(f"Expected a uint8 HWC RGB frame for {alias}")
                images[name] = np.ascontiguousarray(rgb)
                break
        else:
            raise ValueError(f"Missing {name} RGB camera")
    joints, grippers = joint_state(obs)
    return {
        "instruction": instruction,
        "images": images,
        "state_raw": {"joint": np.column_stack((joints, grippers)).reshape(-1)},
        "meta": {"episode_step": obs.steps},
    }


def action_to_step(action: np.ndarray) -> dict[str, list[float]]:
    """Convert one decoded absolute joint14 row to a native embodiment command."""
    row = np.asarray(action, dtype=np.float64)
    if row.shape != (ACTION_DIM,) or not np.isfinite(row).all():
        raise ValueError(f"Expected {ACTION_DIM} finite values in an absolute joint action")
    command = {}
    for arm, values in zip(ARMS, row.reshape(len(ARMS), ARM_JOINTS + 1)):
        command[f"{arm}_arm_joint_state"] = values[:-1].tolist()
        command[f"{arm}_ee_joint_state"] = [float(np.clip(values[-1], 0, 1))]
    return command

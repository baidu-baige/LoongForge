# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""MolmoSpaces (MuJoCo / Franka DROID) benchmark adapter.

MolmoSpaces hands the policy one observation dict per call with camera frames
keyed by camera name (uint8 HWC) and ``qpos`` per move group. MS-Bench DROID
episodes render ``wrist_camera`` and a single exterior ``exo_camera_1``.
Actions are absolute joint targets: ``{"arm": 7, "gripper": 1}`` with the
gripper command in ``[0, 255]``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from loongforge.evaluation.embodied.adapters.base import BaseBenchmarkAdapter

MOLMOSPACES_ARM_JOINTS = 7
MOLMOSPACES_ACTION_DIM = MOLMOSPACES_ARM_JOINTS + 1  # + gripper
MOLMOSPACES_DEFAULT_CONTROL_HZ = 15  # policy_dt_ms = 66
# Robotiq finger joint at fully closed; the official DROID clients divide by it
# to get the DROID gripper position (0 = open, 1 = closed).
MOLMOSPACES_GRIPPER_CLOSED_QPOS = 0.824033
MOLMOSPACES_GRIPPER_COMMAND_MAX = 255.0


def _camera(obs: Dict[str, Any], name: str) -> Optional[np.ndarray]:
    """Return a contiguous uint8 HWC frame, or None when the camera is absent."""
    value = obs.get(name)
    if value is None:
        return None
    image = np.asarray(value)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


class MolmoSpacesAdapter(BaseBenchmarkAdapter):
    """MolmoSpaces obs/action adapter."""

    # Consumed by ``resolve_action_decoder_key`` and view packing.
    action_space: str = "joint_pos"
    default_fps: int = MOLMOSPACES_DEFAULT_CONTROL_HZ
    cameras: tuple = ("primary", "wrist", "left", "right")

    def __init__(
        self,
        task_name: str = "",
        control_hz: int = MOLMOSPACES_DEFAULT_CONTROL_HZ,
        **kwargs: Any,
    ) -> None:
        self.task_name = task_name
        self.control_hz = control_hz

    def obs_to_canonical(self, env_obs: Any, context: Dict[str, Any]) -> Dict[str, Any]:
        """Convert one MolmoSpaces observation into the canonical dict."""
        obs = env_obs[0] if isinstance(env_obs, (list, tuple)) else env_obs
        wrist = _camera(obs, "wrist_camera")
        exterior = _camera(obs, "exo_camera_1")
        qpos = obs.get("qpos") or {}
        if wrist is None or exterior is None or "arm" not in qpos or "gripper" not in qpos:
            raise KeyError(
                "MolmoSpaces observation needs wrist_camera, exo_camera_1 and qpos.{arm,gripper}; "
                f"available keys: {sorted(obs.keys())}, qpos groups: {sorted(qpos.keys())}"
            )
        arm = np.asarray(qpos["arm"], dtype=np.float32).reshape(-1)[:MOLMOSPACES_ARM_JOINTS]
        gripper_qpos = np.asarray(qpos["gripper"], dtype=np.float32).reshape(-1)
        gripper = float(np.clip(gripper_qpos[0] / MOLMOSPACES_GRIPPER_CLOSED_QPOS, 0.0, 1.0))
        # DROID state layout: 7 arm joints followed by the gripper.
        joint = np.concatenate([arm, [gripper]]).astype(np.float32)
        return {
            "instruction": str(context.get("instruction", "")),
            "images": {
                "primary": exterior,
                "wrist": wrist,
                "left": exterior,
                # Only one exterior view is rendered; the official multi-exterior
                # DROID client (dreamzero_policy.py) feeds it into both slots.
                "right": exterior,
                "head": None,
            },
            "state": {
                "joint": arm.tolist(),
                "gripper": gripper,
                "frame": "base",
                "units": {"joint": "rad", "gripper": "normalized_0_1"},
            },
            "state_raw": {
                "joint": joint,
                "arm_joint_pos": arm,
                "gripper": np.asarray([gripper], dtype=np.float32),
                "gripper_qpos": gripper_qpos,
            },
            "meta": {
                "benchmark": "molmospaces",
                "robot_setup": "franka_droid_jointpos",
                "control_hz": self.control_hz,
                "episode_id": str(context.get("episode_id", "default")),
                "episode_step": int(context.get("episode_step", 0)),
                "runtime": "sim",
                "bimanual": False,
                "chunk_policy": "full",
                "realtime_deadline_ms": None,
            },
        }

    def action_from_canonical(
        self, canonical_action: Dict[str, Any], context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, np.ndarray]:
        """Convert a canonical 8D action into MolmoSpaces' per-move-group command."""
        flat = np.asarray(canonical_action["actions"], dtype=np.float32).reshape(-1)
        if flat.size != MOLMOSPACES_ACTION_DIM:
            raise ValueError(
                f"MolmoSpaces expects {MOLMOSPACES_ACTION_DIM}D joint actions "
                f"(7 arm joints + 1 gripper), got {flat.size}D"
            )
        # Official binary grasping (PiPolicyConfig: threshold 0.5, 0 / 255).
        gripper = MOLMOSPACES_GRIPPER_COMMAND_MAX if flat[MOLMOSPACES_ARM_JOINTS] > 0.5 else 0.0
        return {
            "arm": np.array(flat[:MOLMOSPACES_ARM_JOINTS], dtype=np.float64, copy=True),
            "gripper": np.asarray([gripper], dtype=np.float64),
        }

    def get_eval_context(self) -> Dict[str, Any]:
        """Return benchmark metadata for reporting and diagnostics."""
        return {
            "benchmark": "molmospaces",
            "robot_setup": "franka_droid_jointpos",
            "control_hz": self.control_hz,
            "max_steps": {},
            "action_scale": {"joint": 1.0, "gripper": MOLMOSPACES_GRIPPER_COMMAND_MAX},
            "bimanual": False,
            "has_state_fields": ["joint", "arm_joint_pos", "gripper", "gripper_qpos"],
            "episodes_per_task": 1,
            "runtime": "sim",
            "success_oracle_type": "task_judge_success",
        }

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``joint_state_nocopy``: read RoboDojo joint states without copying the whole tensor.

Measured on the FastWAM full sweep (``take_action`` is 43% of the run, and after the P0
switches about 90% of a batch): ``RobotManager.get_joint`` and
``get_end_effector_real_val`` clone the joint tensor of *every* env and *every* joint, then
deep-copy one slice per env, on every physics substep; and ``RobotManager.control_robot``
calls ``MetaControl.get_action`` once per robot, so a dual-arm cell computes the same control
expansion (including a gripper read, i.e. another full clone) twice per substep.

Both replacements return the same numbers: the slice is copied per env instead of the whole
tensor, and the control expansion is reused inside one ``control_robot`` call, during which no
physics step runs and the joint state cannot change. Env ids absent from ``env_idx_list``
still map to ``None``.

This module is imported inside RoboDojo's Isaac Sim process, so it uses only the stdlib, that
environment's own numpy, and the patch registry next to it -- nothing that pulls in torch,
Megatron or any other LoongForge training dependency.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from loongforge.embodied.eval.sim_patches import register

MODULE = "env.robot_manager.robot_manager"

# Source fingerprints of what we replace or rely on (see sim_patches.fingerprint).
FINGERPRINTS = {
    "RobotManager.get_joint": "ad8a7585a851f103",
    "RobotManager.get_end_effector_real_val": "3ebc15d0f326e100",
    "RobotManager.control_robot": "dfccd10017f7ed4d",
}


def _slice_per_env(key: Any, indices: Any, num_envs: int, env_idx_list: Optional[List[int]]) -> Dict[int, Any]:
    """``{env_idx: np.array(joint_pos[env_idx][indices])}`` without cloning the full tensor."""
    import numpy as np

    wanted = set(range(num_envs) if env_idx_list is None else env_idx_list)
    joint_pos = key.data.joint_pos
    results: Dict[int, Any] = {}
    for env_idx in range(num_envs):
        if env_idx in wanted:
            results[env_idx] = np.array(joint_pos[env_idx][indices].detach().cpu())
        else:
            results[env_idx] = None
    return results


def apply(module: Any) -> None:
    """Replace the two joint readers and memoize the control expansion per ``control_robot``."""
    robot_manager_cls = module.RobotManager
    original_control_robot = robot_manager_cls.control_robot

    def get_joint(self, robot, env_idx_list=None):
        key = self.robot_key[self.robot_list.index(robot)]
        return _slice_per_env(key, robot.arm_joint_indices, self.num_envs, env_idx_list)

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        key = self.robot_key[self.robot_list.index(robot)]
        return _slice_per_env(key, robot.gripper_joint_indices, self.num_envs, env_idx_list)

    def control_robot(self, meta_control_list=None):
        # One expansion per env for the whole call: the robot loop inside asks every
        # MetaControl again, and no physics step runs in between.
        cache: Dict[Any, Any] = {}
        wrapped: Dict[int, Any] = {}  # id(meta_control) -> (object, previous own attribute or None)
        for meta_control in meta_control_list or []:
            get_action = getattr(meta_control, "get_action", None)
            if get_action is None or id(meta_control) in wrapped:
                continue
            wrapped[id(meta_control)] = (meta_control, meta_control.__dict__.get("get_action"))

            def cached(robot_manager, env_idx=None, _get=get_action, _mc=meta_control):
                token = (id(_mc), env_idx)
                if token not in cache:
                    cache[token] = _get(robot_manager, env_idx=env_idx)
                return cache[token]

            meta_control.get_action = cached
        try:
            return original_control_robot(self, meta_control_list=meta_control_list)
        finally:
            # Leave the objects exactly as they were: the class attribute is restored by
            # deleting ours, so nothing keeps the cache (and this episode's state) alive.
            for meta_control, previous in wrapped.values():
                if previous is None:
                    del meta_control.__dict__["get_action"]
                else:
                    meta_control.get_action = previous


    robot_manager_cls.get_joint = get_joint
    robot_manager_cls.get_end_effector_real_val = get_end_effector_real_val
    robot_manager_cls.control_robot = control_robot


register("joint_state_nocopy", MODULE, apply, FINGERPRINTS)

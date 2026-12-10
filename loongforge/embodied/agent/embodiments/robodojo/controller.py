# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop bimanual motion controller for RoboDojo's dual ARX X5 rig.

Plans collision-checked Cartesian paths via RoboDojo's CuRobo planner (with IK
fallback when a planner is unavailable), resamples trajectories at the tracked
per-step joint speed limit so the Isaac Sim position controller tracks cleanly,
and sequences gripper opening/closing after arm arrival.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from loongforge.embodied.agent.core.types import ArmTarget, MoveResult
from loongforge.embodied.agent.embodiments.robodojo.pose import (
    flange_to_grasp_xyzw,
    grasp_to_flange_xyzw,
    orientation_error_deg,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

# Empirically tracked joint step ceiling at 25 Hz (matches GPT_6_Astra_Direct_EEF).
DEFAULT_TRACKED_ARM_STEP_RAD = 0.05
DEFAULT_GRIPPER_DWELL_STEP = 0.18
DEFAULT_MAX_DURATION_S = 10.0


def _resample_path(path: np.ndarray, steps: int) -> np.ndarray:
    """Uniformly resample a ``(N, D)`` joint polyline to ``steps`` waypoints ending at the goal.

    Skips t=0 (where the arm already is) so the first env step makes real progress
    and every interval matches the per-step joint-travel budget.
    """
    if steps <= 1 or len(path) == 1:
        return np.repeat(path[-1:], max(1, steps), axis=0)
    src = np.linspace(0.0, 1.0, len(path))
    dst = np.linspace(0.0, 1.0, steps + 1)[1:]
    return np.stack([np.interp(dst, src, path[:, col]) for col in range(path.shape[1])], axis=1)


def _extract_path_positions(plan_result: Mapping[str, Any]) -> Optional[np.ndarray]:
    """Extract an ``(N, D)`` float64 joint waypoint array from a CuRobo plan result."""
    if not isinstance(plan_result, Mapping) or plan_result.get("status") != "Success":
        return None
    raw = plan_result.get("position")
    if raw is None:
        return None
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0 or not np.isfinite(arr).all():
        return None
    return arr


class RoboDojoController:
    """Plan and execute synchronized bimanual grasp-point motions on a RoboDojo TaskEnv."""

    def __init__(
        self,
        *,
        arm_step_rad: float = DEFAULT_TRACKED_ARM_STEP_RAD,
        gripper_dwell_step: float = DEFAULT_GRIPPER_DWELL_STEP,
        max_duration_s: float = DEFAULT_MAX_DURATION_S,
        control_hz: float = 25.0,
    ) -> None:
        self.arm_step_rad = float(arm_step_rad)
        self.gripper_dwell_step = float(gripper_dwell_step)
        self.max_duration_s = float(max_duration_s)
        self.control_hz = float(control_hz)

    @property
    def max_playout_steps(self) -> int:
        """Maximum native env steps permitted for a single motion call."""
        return max(1, int(np.ceil(self.max_duration_s * self.control_hz)))

    def plan_and_execute(
        self,
        task_env: Any,
        targets: Mapping[str, ArmTarget],
        current_poses_xyzw: Mapping[str, Tuple[np.ndarray, np.ndarray]],
        current_joints: Mapping[str, np.ndarray],
        current_grippers: Mapping[str, float],
        budget: int,
        *,
        env_idx: int = 0,
        held_grippers: Optional[Mapping[str, float]] = None,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> MoveResult:
        """Plan every named arm together, then step ``task_env.take_action`` until arrival or budget."""
        if budget <= 0:
            return MoveResult("budget", 0)
        if not targets:
            return MoveResult("refused", 0, message="no arm targets specified")

        paths: Dict[str, np.ndarray] = {}
        requested_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        midpoint_arms: set[str] = set()
        messages: List[str] = []
        for arm in sorted(targets):
            target = targets[arm]
            if target.pos is None and target.quat is None:
                continue
            cur_pos, cur_quat = current_poses_xyzw[arm]
            pos = cur_pos if target.pos is None else np.asarray(target.pos, dtype=np.float64)
            quat = cur_quat if target.quat is None else np.asarray(target.quat, dtype=np.float64)
            requested_poses[arm] = (pos, quat)
            path, error, used_midpoint = self._plan_arm(
                task_env, arm, (pos, quat), (cur_pos, cur_quat), current_joints[arm], env_idx=env_idx
            )
            if used_midpoint:
                midpoint_arms.add(arm)
            if error is not None or path is None:
                return MoveResult("refused", 0, message=f"{arm} arm {error or 'planning failed'}; neither arm moved")
            paths[arm] = path

        hold_grip = {
            arm: float((held_grippers or {}).get(arm, current_grippers[arm])) for arm in ("left", "right")
        }
        grippers: Dict[str, Tuple[float, float]] = {}
        for arm, target in targets.items():
            if target.gripper is not None:
                goal = float(np.clip(target.gripper, 0.0, 1.0))
                if abs(goal - hold_grip[arm]) > 1e-4:
                    grippers[arm] = (hold_grip[arm], goal)

        arm_steps = self._arm_steps(paths)
        gripper_steps = self._gripper_steps(grippers)
        total_steps = arm_steps + gripper_steps
        if total_steps > self.max_playout_steps:
            seconds = total_steps / self.control_hz
            return MoveResult(
                "refused",
                0,
                message=(
                    f"motion requires {seconds:.1f}s ({total_steps} steps), exceeding the "
                    f"{self.max_duration_s:g}s playout cap; split into smaller moves"
                ),
            )
        if total_steps == 0:
            arm_steps = total_steps = 1

        synchronized = {arm: _resample_path(path, arm_steps) for arm, path in paths.items()}
        executed = 0
        arrival_error: Dict[str, Dict[str, float]] = {}
        gripper_commands: Dict[str, float] = {}
        outcome = "reached"
        for step_idx in range(min(total_steps, budget) + 1):
            if step_idx == arm_steps:
                arrival_error = self._measure_arrival(task_env, requested_poses, paths, env_idx)
                for arm, error in arrival_error.items():
                    tracking_error = error.get("joint_tracking_error_rad")
                    if arm in midpoint_arms:
                        outcome = "partial_arrival"
                        message = f"{arm} arm used a collision-checked 50% Cartesian fallback"
                        if arm in grippers:
                            del grippers[arm]
                            message += " and the gripper was held unchanged"
                        messages.append(message)
                    elif tracking_error is not None and tracking_error > 2.0 * self.arm_step_rad:
                        outcome = "partial_arrival"
                        messages.append(
                            f"{arm} arm stopped short of the planned joint target "
                            f"(possible physical contact; maximum joint error {tracking_error:.3f} rad)"
                        )
                total_steps = arm_steps + self._gripper_steps(grippers)
            if step_idx >= min(total_steps, budget):
                break
            action: Dict[str, List[float]] = {}
            for arm in ("left", "right"):
                if arm in synchronized:
                    q = synchronized[arm][min(step_idx, arm_steps - 1)]
                else:
                    q = current_joints[arm]
                action[f"{arm}_arm_joint_state"] = np.asarray(q, dtype=np.float64).tolist()
                if arm in grippers and step_idx >= arm_steps:
                    g = grippers[arm][1]
                    gripper_commands[arm] = g
                else:
                    g = hold_grip[arm]
                action[f"{arm}_ee_joint_state"] = [g]

            task_env.take_action(action)
            if on_step is not None:
                on_step(action)
            executed += 1
            if self._episode_done(task_env, env_idx):
                outcome = "success" if self._episode_success(task_env, env_idx) else "budget"
                break
        if not self._episode_done(task_env, env_idx) and executed < total_steps:
            outcome = "budget"
        return MoveResult(outcome, executed, ". ".join(messages) or None, arrival_error, gripper_commands)

    @staticmethod
    def _measure_arrival(
        task_env: Any,
        requested_poses: Mapping[str, Tuple[np.ndarray, np.ndarray]],
        paths: Mapping[str, np.ndarray],
        env_idx: int,
    ) -> Dict[str, Dict[str, float]]:
        errors = {}
        for arm, (pos, quat) in requested_poses.items():
            manager = task_env.robot_manager
            robot = manager.get_robot_by_arm_name(f"{arm}_arm")
            flange = manager.get_real_endpose(robot, env_idx_list=[env_idx])[env_idx]
            measured_quat = wxyz_to_xyzw(flange[3:7])
            measured_pos = flange_to_grasp_xyzw(flange[:3], measured_quat)
            errors[arm] = {
                "pos_error_mm": float(np.linalg.norm(measured_pos - pos)) * 1000.0,
                "ori_error_deg": orientation_error_deg(measured_quat, quat),
            }
            if arm in paths and hasattr(manager, "get_joint"):
                planned_end_q = paths[arm][-1]
                joints = manager.get_joint(robot, env_idx_list=[env_idx]).get(env_idx)
                if joints is not None:
                    actual_q = np.asarray(joints, dtype=np.float64)[: len(planned_end_q)]
                    if actual_q.shape == planned_end_q.shape and np.isfinite(actual_q).all():
                        errors[arm]["joint_tracking_error_rad"] = float(np.max(np.abs(actual_q - planned_end_q)))
        return errors

    def _arm_steps(self, paths: Mapping[str, np.ndarray]) -> int:
        if not paths:
            return 0
        needed = 1
        for path in paths.values():
            if len(path) <= 1:
                continue
            diffs = np.abs(np.diff(path, axis=0))
            joint_travel = np.sum(diffs, axis=0)
            steps = int(np.ceil(float(np.max(joint_travel)) / self.arm_step_rad))
            needed = max(needed, steps)
        return needed

    def _gripper_steps(self, grippers: Mapping[str, Tuple[float, float]]) -> int:
        if not grippers:
            return 0
        needed = 0
        for start, goal in grippers.values():
            delta = abs(goal - start)
            if delta > 1e-4:
                needed = max(needed, max(1, int(np.ceil(delta / self.gripper_dwell_step))))
        return needed

    @staticmethod
    def _plan_arm(
        task_env: Any,
        arm: str,
        target_pose: Tuple[np.ndarray, np.ndarray],
        current_pose: Tuple[np.ndarray, np.ndarray],
        current_qpos: np.ndarray,
        *,
        env_idx: int = 0,
    ) -> Tuple[Optional[np.ndarray], Optional[str], bool]:
        manager = getattr(task_env, "robot_manager", None)
        if manager is None:
            return None, "has no robot_manager", False
        pos, quat = target_pose
        flange_pose = np.concatenate([grasp_to_flange_xyzw(pos, quat), xyzw_to_wxyz(quat)])
        robot = manager.get_robot_by_arm_name(f"{arm}_arm")
        live_qpos = current_qpos
        if hasattr(manager, "get_joint"):
            try:
                live = manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                if live is not None:
                    live_qpos = np.asarray(live, dtype=np.float64)
            except Exception:
                pass
        planner = getattr(manager, "planner", {}).get(robot.robot_name)
        if planner is not None and hasattr(planner, "plan_path"):
            result = planner.plan_path(
                live_qpos,
                flange_pose.tolist(),
                real_robot_pose=copy.deepcopy(robot.entity_origin_pose),
            )
            path = _extract_path_positions(result)
            if path is not None:
                return path, None, False
            status = result.get("status", "Failed") if isinstance(result, Mapping) else "Failed"

            cur_pos, cur_quat = current_pose
            # The normalized sum of unit quaternions on the same hemisphere is their SLERP midpoint.
            start = xyzw_to_wxyz(cur_quat)
            goal = flange_pose[3:]
            mid_wxyz = start + (goal if np.dot(start, goal) >= 0 else -goal)
            mid_wxyz /= np.linalg.norm(mid_wxyz)
            mid_pos = grasp_to_flange_xyzw((cur_pos + pos) / 2, wxyz_to_xyzw(mid_wxyz))
            midpoint_result = planner.plan_path(
                live_qpos,
                np.concatenate([mid_pos, mid_wxyz]).tolist(),
                real_robot_pose=copy.deepcopy(robot.entity_origin_pose),
            )
            path = _extract_path_positions(midpoint_result)
            if path is not None:
                return path, None, True
            midpoint_status = midpoint_result.get("status", "Failed") if isinstance(midpoint_result, Mapping) else "Failed"
            return None, f"Cartesian target (status={status}) and 50% fallback (status={midpoint_status}) failed", False

        if hasattr(manager, "solve_ik"):
            ik = manager.solve_ik(target_pose=flange_pose.tolist(), env_idx=env_idx, robot=robot)
            if isinstance(ik, Mapping) and ik.get("status") == "Success":
                goal_q = np.asarray(ik["joint_value"], dtype=np.float64)
                return np.stack([np.asarray(current_qpos, dtype=np.float64), goal_q], axis=0), None, False
            return None, "target refused by IK solver", False
        return None, "has neither CuRobo planner nor IK solver", False

    @staticmethod
    def _episode_done(task_env: Any, env_idx: int) -> bool:
        end_flag = getattr(task_env, "end_flag", None)
        if isinstance(end_flag, (list, tuple)) and env_idx < len(end_flag):
            return bool(end_flag[env_idx])
        return False

    @staticmethod
    def _episode_success(task_env: Any, env_idx: int) -> bool:
        # In RoboDojo EvalEnv, ``success[env_idx]`` is initialized to True and flipped
        # only at episode end; check ``end_flag`` together with ``success``.
        end_flag = getattr(task_env, "end_flag", None)
        success = getattr(task_env, "success", None)
        if (
            isinstance(end_flag, (list, tuple))
            and isinstance(success, (list, tuple))
            and env_idx < len(end_flag)
            and env_idx < len(success)
        ):
            return bool(end_flag[env_idx] and success[env_idx])
        return False

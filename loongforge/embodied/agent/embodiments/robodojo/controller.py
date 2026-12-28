# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop bimanual motion controller for RoboDojo's dual ARX X5 rig.

Plans collision-checked Cartesian paths via RoboDojo's CuRobo planner (with IK
fallback when a planner is unavailable), canonicalizes revolute joint targets
across 2*pi periods to prevent 360-degree wind-up spins, resamples trajectories
at the tracked per-step joint speed limit so the Isaac Sim position controller
tracks cleanly, and sequences gripper opening/closing after arm arrival.
"""

from __future__ import annotations

import copy
import math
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
_TWO_PI = 2.0 * math.pi
_JOINT_GOAL_TOL_RAD = 0.05
_IK_CANONICAL_ATTEMPTS = 3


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


def _max_joint_travel(path: np.ndarray) -> float:
    """Maximum per-joint cumulative travel (rad) along an ``(N, D)`` path."""
    return 0.0 if len(path) <= 1 else float(np.max(np.sum(np.abs(np.diff(path, axis=0)), axis=0)))


def _canonicalize_joints(
    goal_q: np.ndarray,
    ref_q: np.ndarray,
    limits: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Shift revolute joints by integer multiples of ``2*pi`` closest to ``ref_q`` within ``limits``."""
    goal = np.asarray(goal_q, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref_q, dtype=np.float64).reshape(-1)
    if goal.shape != ref.shape or not (np.isfinite(goal).all() and np.isfinite(ref).all()):
        return goal.copy()
    k = np.round((ref - goal) / _TWO_PI)
    if limits is not None:
        lo, hi = limits
        k_min, k_max = np.ceil((lo - goal) / _TWO_PI), np.floor((hi - goal) / _TWO_PI)
        k = np.where(k_min <= k_max, np.clip(k, k_min, k_max), 0.0)
    return goal + k * _TWO_PI


def _joint_limits(planner: Any, n_joints: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read active-arm ``(lower, upper)`` joint limits from CuRobo kinematics when available."""
    try:
        jl = planner.motion_planner.kinematics.get_joint_limits()
        pos = jl.position.detach().cpu().numpy() if hasattr(jl.position, "detach") else jl.position
        arr = np.asarray(pos, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != 2:
            return None
        names = list(getattr(jl, "joint_names", None) or [])
        active = list(getattr(planner, "active_joints_name", None) or [])
        idx: Any = (
            [names.index(n) for n in active]
            if len(active) == n_joints and all(n in names for n in active)
            else slice(None, n_joints)
        )
        lo, hi = arr[0, idx], arr[1, idx]
        if lo.shape == (n_joints,) and np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo <= hi):
            return lo.copy(), hi.copy()
    except Exception:
        return None
    return None


def _plan_joint_unwrapped(
    planner: Any,
    start_q: np.ndarray,
    goal_q: np.ndarray,
    limits: Optional[Tuple[np.ndarray, np.ndarray]],
    *,
    skip_goal: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Plan a C-space path to the nearest ``2*pi`` equivalent, falling back to the principal branch."""
    if not hasattr(planner, "plan_joint"):
        return None
    seen: List[np.ndarray] = [skip_goal] if skip_goal is not None else []
    for ref in (start_q, np.zeros_like(goal_q)):
        cand = _canonicalize_joints(goal_q, ref, limits)
        if any(np.allclose(cand, prev, atol=1e-6) for prev in seen):
            continue
        seen.append(cand)
        try:
            path = _extract_path_positions(planner.plan_joint(start_q, cand))
        except Exception:
            continue
        if path is not None and path.shape[1] == cand.shape[0] and float(np.max(np.abs(path[-1] - cand))) <= _JOINT_GOAL_TOL_RAD:
            return path
    return None


def _plan_canonical_ik(
    planner: Any,
    robot: Any,
    start_q: np.ndarray,
    flange_pose: np.ndarray,
    limits: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Optional[np.ndarray]:
    """Solve IK, unwrap ``2*pi`` periods around ``start_q``, and plan a collision-checked C-space path."""
    if not (hasattr(planner, "solve_ik_to_joint") and hasattr(planner, "plan_joint")):
        return None
    tried: List[np.ndarray] = []
    for _ in range(_IK_CANONICAL_ATTEMPTS):
        try:
            ik = planner.solve_ik_to_joint(
                start_q, flange_pose.tolist(), real_robot_pose=copy.deepcopy(robot.entity_origin_pose)
            )
        except Exception:
            return None
        if not isinstance(ik, Mapping) or ik.get("status") != "Success" or ik.get("joint_value") is None:
            return None
        goal_q = np.asarray(ik["joint_value"], dtype=np.float64).reshape(-1)
        if goal_q.shape != start_q.shape or not np.isfinite(goal_q).all():
            return None
        q_near = _canonicalize_joints(goal_q, start_q, limits)
        if any(np.allclose(q_near, prev, atol=1e-4) for prev in tried):
            continue
        tried.append(q_near)
        path = _plan_joint_unwrapped(planner, start_q, q_near, limits)
        if path is not None:
            return path
    return None


def _plan_single_pose(
    planner: Any,
    robot: Any,
    start_q: np.ndarray,
    flange_pose: np.ndarray,
    limits: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Plan one Cartesian pose with CuRobo, unwrapping ``2*pi`` wind-up and recovering wrap-induced fails."""
    result = planner.plan_path(
        start_q, flange_pose.tolist(), real_robot_pose=copy.deepcopy(robot.entity_origin_pose)
    )
    path = _extract_path_positions(result)
    if path is not None:
        if path.shape[1] == start_q.shape[0]:
            q_near = _canonicalize_joints(path[-1], start_q, limits)
            if not np.allclose(q_near, path[-1], atol=1e-6):
                unwrapped = _plan_joint_unwrapped(planner, start_q, q_near, limits, skip_goal=path[-1])
                if unwrapped is not None and _max_joint_travel(unwrapped) < _max_joint_travel(path):
                    path = unwrapped
            if _max_joint_travel(path) > math.pi:
                ik_path = _plan_canonical_ik(planner, robot, start_q, flange_pose, limits)
                if ik_path is not None and _max_joint_travel(ik_path) < _max_joint_travel(path):
                    path = ik_path
        return path, None

    ik_path = _plan_canonical_ik(planner, robot, start_q, flange_pose, limits)
    if ik_path is not None:
        return ik_path, None
    status = result.get("status", "Failed") if isinstance(result, Mapping) else "Failed"
    return None, str(status)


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
            steps = int(np.ceil(_max_joint_travel(path) / self.arm_step_rad))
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
        n_joints = int(np.asarray(current_qpos).size)
        live_qpos = np.asarray(current_qpos, dtype=np.float64).reshape(-1)
        if hasattr(manager, "get_joint"):
            try:
                live = manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                if live is not None:
                    live_qpos = np.asarray(live, dtype=np.float64).reshape(-1)[:n_joints]
            except Exception:
                pass
        planner = getattr(manager, "planner", {}).get(robot.robot_name)
        limits = _joint_limits(planner, n_joints) if planner is not None else None
        if planner is not None and hasattr(planner, "plan_path"):
            path, status = _plan_single_pose(planner, robot, live_qpos, flange_pose, limits)
            if path is not None:
                return path, None, False

            cur_pos, cur_quat = current_pose
            # The normalized sum of unit quaternions on the same hemisphere is their SLERP midpoint.
            start = xyzw_to_wxyz(cur_quat)
            goal = flange_pose[3:]
            mid_wxyz = start + (goal if np.dot(start, goal) >= 0 else -goal)
            mid_wxyz /= np.linalg.norm(mid_wxyz)
            mid_pos = grasp_to_flange_xyzw((cur_pos + pos) / 2, wxyz_to_xyzw(mid_wxyz))
            path, midpoint_status = _plan_single_pose(
                planner, robot, live_qpos, np.concatenate([mid_pos, mid_wxyz]), limits
            )
            if path is not None:
                return path, None, True
            return None, f"Cartesian target (status={status}) and 50% fallback (status={midpoint_status}) failed", False

        if hasattr(manager, "solve_ik"):
            ik = manager.solve_ik(target_pose=flange_pose.tolist(), env_idx=env_idx, robot=robot)
            if isinstance(ik, Mapping) and ik.get("status") == "Success":
                goal_q = _canonicalize_joints(np.asarray(ik["joint_value"], dtype=np.float64), live_qpos, limits)
                return np.stack([live_qpos, goal_q], axis=0), None, False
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

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""In-process RoboDojo embodiment (dual ARX X5 on Isaac Sim / IsaacLab).

Follows RoboDojo's official evaluation protocol (``src/eval_client/main.py`` and
``src/eval_client/eval_env.py``):

- Dual 6-DoF ARX X5 arms (``left``, ``right``) and 3 upright cameras
  (``cam_head``, ``cam_left_wrist``, ``cam_right_wrist``).
- Replay of official ``SeedManager`` layouts, 200-step settling, official
  ``step_lim``, ``run_reward()``, ``get_score()``, and canonical
  ``detailed_instruction`` (per RoboDojo Agent Track rules).
- RGB-only by default (matching ``env_cfg/arx_x5.yml`` and ``GPT_6_Astra_Direct_EEF``);
  setting ``enable_depth=True`` turns on Isaac Sim metric depth and camera
  calibration (converted from USD camera axes to OpenCV axes).

Also exposes :class:`RoboDojoTaskEnvAdapter`, which wraps an already-running
RoboDojo ``TASK_ENV`` inside ``robodojo.sh eval`` / XPolicyLab so both launch
paths share one controller and observation contract.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from loongforge.embodied.agent.core.types import ArmState, ArmTarget, CameraFrame, EpisodeSpec, MoveResult, Obs
from loongforge.embodied.agent.embodiments.robodojo import cameras as rd_cameras
from loongforge.embodied.agent.embodiments.robodojo.controller import RoboDojoController
from loongforge.embodied.agent.embodiments.robodojo.pose import (
    ARM_BASE_ORIGIN,
    ARMS,
    flange_to_grasp_xyzw,
    wxyz_to_xyzw,
)

logger = logging.getLogger(__name__)

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0])
ENVIRONMENT_NOTES = (Path(__file__).with_name("environment.md")).read_text().strip()

# One SimulationApp per process, lazily created by RoboDojoEmbodiment.
_SIMULATION_APP: Any = None


def _ensure_robodojo_on_path(robodojo_root: Optional[os.PathLike | str]) -> Path:
    root = Path(robodojo_root or os.environ.get("ROBODOJO_ROOT") or ".").resolve()
    if not (root / "env").is_dir():
        raise FileNotFoundError(
            f"RoboDojo checkout not found at {root}; pass --robodojo-root or set ROBODOJO_ROOT"
        )
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _decode_rgb(color: Any) -> np.ndarray:
    if isinstance(color, np.ndarray) and color.ndim >= 3:
        return np.ascontiguousarray(color[:, :, :3], dtype=np.uint8)
    if isinstance(color, (bytes, bytearray)):
        import io
        from PIL import Image

        return np.ascontiguousarray(np.asarray(Image.open(io.BytesIO(color)).convert("RGB"), dtype=np.uint8))
    return np.ascontiguousarray(np.asarray(color, dtype=np.uint8))


def _camera_frame_from_raw(view: Mapping[str, Any], *, include_depth: bool) -> CameraFrame:
    rgb = _decode_rgb(view["color"])
    if not include_depth:
        return CameraFrame(rgb)
    depth = view.get("depth")
    if depth is None and "approximate_depth" in view:
        depth = np.asarray(view["approximate_depth"], dtype=np.float32) / 1000.0
    if depth is not None:
        depth = np.ascontiguousarray(np.asarray(depth, dtype=np.float32).reshape(rgb.shape[:2]))
    intrinsic = view.get("intrinsic_matrix")
    if intrinsic is not None:
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
    extrinsic = view.get("extrinsic_matrix")
    cam2world = None
    if extrinsic is not None:
        cam2world = np.asarray(extrinsic, dtype=np.float64) @ _USD_TO_OPENCV
    return CameraFrame(rgb=rgb, depth=depth, intrinsic=intrinsic, cam2world=cam2world)


def _extract_arm_states(raw: Mapping[str, Any]) -> Dict[str, ArmState]:
    state = raw.get("state") or {}
    arms: Dict[str, ArmState] = {}
    for arm in ARMS:
        ee_pose = np.asarray(state.get(f"{arm}_ee_pose", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        flange_pos = ee_pose[:3]
        quat_xyzw = wxyz_to_xyzw(ee_pose[3:7])
        grasp_pos = flange_to_grasp_xyzw(flange_pos, quat_xyzw)
        gripper_raw = np.asarray(state.get(f"{arm}_ee_joint_state", [1.0]), dtype=np.float64).reshape(-1)
        gripper_open = float(np.clip(gripper_raw[0], 0.0, 1.0)) if gripper_raw.size else 1.0
        joint_raw = state.get(f"{arm}_arm_joint_state")
        joint_pos = np.asarray(joint_raw, dtype=np.float64).reshape(-1) if joint_raw is not None else None
        arms[arm] = ArmState(
            eef_pos=grasp_pos,
            eef_quat=quat_xyzw,
            gripper_gap=gripper_open,
            gripper_open=gripper_open,
            joint_pos=joint_pos,
        )
    return arms


def _episode_score(task_env: Any, env_idx: int, success: bool) -> float:
    if success:
        return 1.0
    reward_mgr = getattr(task_env, "reward_manager", None)
    if reward_mgr is not None and hasattr(task_env, "get_score") and hasattr(reward_mgr, "get_score"):
        try:
            scores = reward_mgr.get_score()
            raw = None
            if isinstance(scores, Mapping) and env_idx in scores:
                raw = float(scores[env_idx])
            elif isinstance(scores, (list, tuple, np.ndarray)) and env_idx < len(scores):
                raw = float(scores[env_idx])
            if raw is not None:
                # RoboDojo reward_manager.get_score() returns [0, 100]; EvalEnv.run_eval normalizes by / 100.0.
                return raw / 100.0
        except Exception:
            pass
    return 0.0


class RoboDojoTaskEnvAdapter:
    """Wrap a live RoboDojo ``TASK_ENV`` behind LoongForge's bimanual embodiment interface.

    Used directly by the XPolicyLab bridge (where RoboDojo's ``eval_client`` owns
    the Isaac Sim process and calls ``reset()`` before handing ``TASK_ENV`` to
    ``eval_one_episode``), and as the shared observation/motion layer for
    :class:`RoboDojoEmbodiment`.
    """

    name = "robodojo"
    arms = ARMS
    cameras = CAMERAS
    environment_notes = ENVIRONMENT_NOTES
    table_z = rd_cameras.TABLE_Z
    camera_model = staticmethod(rd_cameras.camera_model)

    def __init__(
        self,
        task_env: Any,
        *,
        env_idx: int = 0,
        enable_depth: bool = False,
        controller: Optional[RoboDojoController] = None,
    ) -> None:
        self._task_env = task_env
        self._env_idx = int(env_idx)
        self.depth_enabled = bool(enable_depth)
        obs_mgr = getattr(task_env, "obs_manager", None)
        control_hz = float(getattr(obs_mgr, "collect_freq", 25.0) or 25.0)
        self._controller = controller or RoboDojoController(control_hz=control_hz)
        self._raw: Optional[Dict[str, Any]] = None
        self._gripper_goals: Dict[str, float] = {}
        self._step_callback: Optional[Callable[..., None]] = None

    def set_step_callback(self, callback: Optional[Callable[..., None]]) -> None:
        """Register an optional hook called after every native ``take_action`` step."""
        self._step_callback = callback

    @staticmethod
    def _command_to_q14(command: Mapping[str, Any]) -> List[float]:
        out: List[float] = []
        for arm in ARMS:
            joints = list(command.get(f"{arm}_arm_joint_state", [0.0] * 6))[:6]
            if len(joints) < 6:
                joints.extend([0.0] * (6 - len(joints)))
            grip = list(command.get(f"{arm}_ee_joint_state", [0.0]))
            out.extend(float(x) for x in joints)
            out.append(float(grip[0]) if grip else 0.0)
        return out

    def reset(self, spec: EpisodeSpec) -> Obs:
        """Read the initial observation of an already-reset ``TASK_ENV``."""
        del spec
        self._gripper_goals.clear()
        self._raw = self._task_env.get_obs()
        return self._build_obs(self._raw, include_depth=self.depth_enabled)

    def observe(self, *, depth: bool = False) -> Obs:
        """Return the latest observation; depth is included only when enabled on the simulator."""
        if self._raw is None:
            self._raw = self._task_env.get_obs()
        return self._build_obs(self._raw, include_depth=bool(depth and self.depth_enabled))

    @property
    def arm_step_rad(self) -> float:
        """Nominal arm motion per native step, in radians."""
        return self._controller.arm_step_rad

    def step_joints(self, command: Dict[str, list[float]]) -> Obs:
        """Execute one native joint action and retain its commanded gripper goals."""
        obs = self.observe(depth=False)
        if obs.done or obs.success or obs.remaining_steps == 0:
            return obs
        self._task_env.take_action(command)
        for arm in self.arms:
            self._gripper_goals[arm] = command[f"{arm}_ee_joint_state"][0]
        self._raw = self._task_env.get_obs()
        obs_after = self._build_obs(self._raw, include_depth=False)
        if self._step_callback is not None:
            self._step_callback(
                step_idx=obs.steps,
                obs_before=obs,
                action_q14=self._command_to_q14(command),
                obs_after=obs_after,
            )
        return obs_after

    def hold_joints(self, steps: int) -> MoveResult:
        """Hold both arms at measured joint angles and latched gripper goals for ``steps`` native steps."""
        obs = self.observe(depth=False)
        if obs.success or obs.done or obs.remaining_steps <= 0:
            return MoveResult("success" if obs.success else "budget", 0)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            return MoveResult("refused", 0, message=f"hold steps must be a positive integer, got {steps!r}")
        budget = min(steps, obs.remaining_steps)
        command: Dict[str, list[float]] = {}
        gripper_commands: Dict[str, float] = {}
        for arm in self.arms:
            state = obs.arms[arm]
            if state.joint_pos is None:
                return MoveResult("refused", 0, message=f"{arm} arm joint positions unavailable; cannot hold in place")
            q = np.asarray(state.joint_pos, dtype=np.float64)
            if q.size == 0 or not np.isfinite(q).all():
                return MoveResult("refused", 0, message=f"{arm} arm joint positions invalid; cannot hold in place")
            default_grip = state.gripper_open if state.gripper_open is not None else state.gripper_gap
            grip = float(self._gripper_goals.get(arm, default_grip))
            command[f"{arm}_arm_joint_state"] = q.tolist()
            command[f"{arm}_ee_joint_state"] = [grip]
            gripper_commands[arm] = grip
        executed = 0
        if self._step_callback is not None:
            for _ in range(budget):
                obs = self.step_joints(command)
                executed += 1
                if obs.success or obs.done or obs.remaining_steps <= 0:
                    break
        else:
            step_lim = int(getattr(self._task_env, "step_lim", 0) or 0)
            for _ in range(budget):
                self._task_env.take_action(command)
                executed += 1
                if self._controller._episode_done(self._task_env, self._env_idx):
                    break
                steps_list = getattr(self._task_env, "take_action_cnt", None)
                if (
                    step_lim > 0
                    and isinstance(steps_list, (list, tuple))
                    and self._env_idx < len(steps_list)
                    and int(steps_list[self._env_idx]) >= step_lim
                ):
                    break
            if executed > 0:
                self._gripper_goals.update(gripper_commands)
                self._raw = self._task_env.get_obs()
                obs = self._build_obs(self._raw, include_depth=False)
        outcome = "success" if obs.success else ("budget" if (obs.done or obs.remaining_steps <= 0) else "held")
        return MoveResult(outcome, executed, gripper_commands=gripper_commands)

    def move_arms(self, targets: Dict[str, ArmTarget], max_steps: Optional[int] = None) -> MoveResult:
        """Plan and execute a synchronized motion for one or both arms."""
        obs = self.observe(depth=False)
        remaining = obs.remaining_steps
        if obs.success or remaining <= 0:
            return MoveResult("success" if obs.success else "budget", 0)
        budget = remaining if max_steps is None else min(remaining, max_steps)

        current_poses = {arm: (obs.arms[arm].eef_pos, obs.arms[arm].eef_quat) for arm in self.arms}
        current_joints = {
            arm: (
                obs.arms[arm].joint_pos
                if obs.arms[arm].joint_pos is not None
                else np.zeros(6, dtype=np.float64)
            )
            for arm in self.arms
        }
        current_grippers = {arm: float(obs.arms[arm].gripper_open or 0.0) for arm in self.arms}
        held_grippers = {arm: self._gripper_goals.get(arm, current_grippers[arm]) for arm in self.arms}
        step_obs_holder = [obs]

        def _on_move_step(action: Dict[str, Any]) -> None:
            if self._step_callback is None:
                return
            prev_obs = step_obs_holder[0]
            self._raw = self._task_env.get_obs()
            next_obs = self._build_obs(self._raw, include_depth=False)
            self._step_callback(
                step_idx=prev_obs.steps,
                obs_before=prev_obs,
                action_q14=self._command_to_q14(action),
                obs_after=next_obs,
            )
            step_obs_holder[0] = next_obs

        result = self._controller.plan_and_execute(
            self._task_env,
            targets,
            current_poses,
            current_joints,
            current_grippers,
            budget,
            env_idx=self._env_idx,
            held_grippers=held_grippers,
            on_step=_on_move_step if self._step_callback is not None else None,
        )
        self._gripper_goals.update(result.gripper_commands)
        if result.executed > 0:
            self._raw = self._task_env.get_obs()
        return result

    def move(
        self, pos: np.ndarray, quat: np.ndarray, opening: Optional[float], max_steps: Optional[int] = None
    ) -> MoveResult:
        """Single-arm compatibility shim (drives the left arm)."""
        gripper = None if opening is None else (1.0 if opening > 0 else 0.0)
        return self.move_arms({"left": ArmTarget(pos=pos, quat=quat, gripper=gripper)}, max_steps=max_steps)

    def base_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """Midpoint between the two ARX X5 bases, aligned with the world frame."""
        left = np.asarray(ARM_BASE_ORIGIN["left"], dtype=np.float64)
        right = np.asarray(ARM_BASE_ORIGIN["right"], dtype=np.float64)
        return 0.5 * (left + right), np.eye(3, dtype=np.float64)

    def close(self) -> None:
        """No-op: external ``TASK_ENV`` lifecycle is owned by RoboDojo's eval client."""
        self._raw = None

    def _build_obs(self, raw: Mapping[str, Any], *, include_depth: bool) -> Obs:
        vision = raw.get("vision") or {}
        frames: Dict[str, CameraFrame] = {}
        for cam in self.cameras:
            if cam in vision and isinstance(vision[cam], Mapping) and "color" in vision[cam]:
                frames[cam] = _camera_frame_from_raw(vision[cam], include_depth=include_depth)
        for cam, view in vision.items():
            if cam not in frames and isinstance(view, Mapping) and "color" in view:
                frames[cam] = _camera_frame_from_raw(view, include_depth=include_depth)

        arms = _extract_arm_states(raw)
        left = arms["left"]
        extra_info = raw.get("extra_info") or {}
        short_instr = str(raw.get("instruction") or getattr(self._task_env, "instruction", "") or "")
        detailed_instr = extra_info.get("detailed_instruction")
        if detailed_instr is not None:
            detailed_instr = str(detailed_instr)

        steps_list = getattr(self._task_env, "take_action_cnt", [0])
        steps = int(steps_list[self._env_idx]) if self._env_idx < len(steps_list) else 0
        step_limit = int(getattr(self._task_env, "step_lim", 0) or 0)
        end_flag = getattr(self._task_env, "end_flag", [False])
        success_flag = getattr(self._task_env, "success", [False])
        ended = bool(end_flag[self._env_idx]) if self._env_idx < len(end_flag) else False
        success = bool(ended and success_flag[self._env_idx]) if self._env_idx < len(success_flag) else False
        score = _episode_score(self._task_env, self._env_idx, success)

        return Obs(
            instruction=short_instr,
            detailed_instruction=detailed_instr,
            cameras=frames,
            eef_pos=left.eef_pos,
            eef_quat=left.eef_quat,
            gripper_gap=left.gripper_gap,
            success=success,
            score=score,
            steps=steps,
            step_limit=step_limit,
            arms=arms,
            done=ended,
        )


class RoboDojoEmbodiment:
    """Standalone in-process RoboDojo embodiment launched via ``loongforge.embodied.agent.run``.

    Creates and caches one RoboDojo ``TaskEnv`` per task (reusing the Isaac Sim
    ``AppLauncher`` across tasks) and resets each episode from RoboDojo's
    official ``SeedManager`` layouts.
    """

    name = "robodojo"
    arms = ARMS
    cameras = CAMERAS
    environment_notes = ENVIRONMENT_NOTES
    # constants for RGB-only observation (no depth image, no camera matrices from the simulator)
    table_z = rd_cameras.TABLE_Z
    camera_model = staticmethod(rd_cameras.camera_model)

    def __init__(
        self,
        *,
        robodojo_root: Optional[os.PathLike | str] = None,
        env_cfg_type: str = "arx_x5",
        device_id: int = 0,
        seed: int = 0,
        enable_depth: bool = False,
        headless: bool = True,
    ) -> None:
        self.robodojo_root = robodojo_root
        self.env_cfg_type = env_cfg_type
        self.device_id = int(device_id)
        self.seed = int(seed)
        self.depth_enabled = bool(enable_depth)
        self.headless = bool(headless)
        self._task_name: Optional[str] = None
        self._task_env: Any = None
        self._adapter: Optional[RoboDojoTaskEnvAdapter] = None
        self._step_callback: Optional[Callable[..., None]] = None

    def set_step_callback(self, callback: Optional[Callable[..., None]]) -> None:
        """Register an optional hook called after every native ``take_action`` step."""
        self._step_callback = callback
        if self._adapter is not None:
            self._adapter.set_step_callback(callback)

    def reset(self, spec: EpisodeSpec) -> Obs:
        """Open ``spec.task`` if needed, load official layout ``spec.init_idx`` and settle."""
        task_name = str(spec.task)
        env = self._open(task_name)
        env.reset(seed=[int(spec.init_idx)])
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)
        assert self._adapter is not None
        self._adapter.set_step_callback(self._step_callback)
        return self._adapter.reset(spec)

    def observe(self, *, depth: bool = False) -> Obs:
        """Current observation; depth is returned only if ``enable_depth=True``."""
        if self._adapter is None:
            raise RuntimeError("call reset() before observe()")
        return self._adapter.observe(depth=depth)

    @property
    def arm_step_rad(self) -> float:
        """Nominal arm motion per native step, in radians."""
        if self._adapter is None:
            raise RuntimeError("call reset() before reading arm_step_rad")
        return self._adapter.arm_step_rad

    def step_joints(self, command: Dict[str, list[float]]) -> Obs:
        """Execute one native joint action and return the updated observation."""
        if self._adapter is None:
            raise RuntimeError("call reset() before step_joints()")
        return self._adapter.step_joints(command)

    def hold_joints(self, steps: int) -> MoveResult:
        """Hold both arms stationary for ``steps`` native steps without replanning."""
        if self._adapter is None:
            raise RuntimeError("call reset() before hold_joints()")
        return self._adapter.hold_joints(steps)

    def move_arms(self, targets: Dict[str, ArmTarget], max_steps: Optional[int] = None) -> MoveResult:
        """Plan and execute a synchronized bimanual motion."""
        if self._adapter is None:
            raise RuntimeError("call reset() before move_arms()")
        return self._adapter.move_arms(targets, max_steps=max_steps)

    def move(
        self, pos: np.ndarray, quat: np.ndarray, opening: Optional[float], max_steps: Optional[int] = None
    ) -> MoveResult:
        """Single-arm compatibility shim (drives the left arm)."""
        if self._adapter is None:
            raise RuntimeError("call reset() before move()")
        return self._adapter.move(pos, quat, opening, max_steps=max_steps)

    def base_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        """Midpoint between the two ARX X5 bases."""
        left = np.asarray(ARM_BASE_ORIGIN["left"], dtype=np.float64)
        right = np.asarray(ARM_BASE_ORIGIN["right"], dtype=np.float64)
        return 0.5 * (left + right), np.eye(3, dtype=np.float64)

    def close(self) -> None:
        """Close the active task environment (keeping SimulationApp alive for subsequent tasks)."""
        if self._task_env is not None:
            self._task_env.close()
        self._task_env = None
        self._adapter = None
        self._task_name = None

    def _open(self, task_name: str) -> Any:
        if self._task_name == task_name and self._task_env is not None:
            return self._task_env
        self.close()
        root = _ensure_robodojo_on_path(self.robodojo_root)
        app = self._ensure_simulation_app()

        import importlib
        from omegaconf import OmegaConf

        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
        from env.observation_manager.obs_manager import ObsManager
        from env.seed_manager.seed_manager import SeedManager
        from utils.load_file import load_yaml
        from utils.pipeline_utils import get_robot_action_dim_info, process_config, process_randomization

        task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
        canonical_name, task_class = task_registry.load_task_class(task_name)

        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, self.env_cfg_type + ".yml"))
        eval_cfg["task_name"] = canonical_name
        eval_cfg["num_envs"] = 1
        eval_cfg["device_id"] = self.device_id
        eval_cfg["seed"] = self.seed
        if self.depth_enabled:
            vision = eval_cfg.setdefault("observation", {}).setdefault("vision", {})
            vision["depth"] = True
            vision["intrinsic_matrix"] = True
            vision["extrinsic_matrix"] = True

        cam_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml"))
        if self.depth_enabled:
            annotator = cam_cfg.setdefault("annotator", {})
            for cam_name in CAMERAS:
                annotator.setdefault(cam_name, {})["distance_to_image_plane_capture"] = {
                    "type": "distance_to_image_plane",
                    "device": "cpu",
                }

        benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)
        env_cfg = OmegaConf.create(
            {
                "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
                "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
                "camera": cam_cfg,
                "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
                "task_env": load_yaml(
                    task_registry.task_config_path(os.path.join(benchmark_path, "config"), canonical_name)
                ),
                "eval_cfg": eval_cfg,
            }
        )
        OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
        env_cfg = process_randomization(env_cfg)
        env_cfg, _ = process_config(env_cfg, task_name=canonical_name)
        OmegaConf.update(
            env_cfg,
            "camera.default_frequency",
            eval_cfg["observation"].get("collect_freq", 0),
            force_add=True,
        )
        env_cfg.sim.seed = [0]

        env = self._build_standalone_env(task_class, env_cfg, app, ObsManager, SeedManager, get_robot_action_dim_info)
        self._task_env = env
        self._task_name = task_name
        self._adapter = RoboDojoTaskEnvAdapter(env, env_idx=0, enable_depth=self.depth_enabled)
        return env

    @staticmethod
    def _build_standalone_env(task_class, env_cfg, app, obs_manager_cls, seed_manager_cls, dim_info_fn) -> Any:
        """Subclass ``task_class`` with RoboDojo's eval reset/step/obs protocol without a WS client."""
        from copy import deepcopy

        class StandaloneRoboDojoEnv(task_class):
            def __init__(self, config, sim_app):
                super().__init__(config, sim_app)
                self.eval_cfg = config.eval_cfg
                self.task_name = self.eval_cfg["task_name"]
                self.obs_manager = obs_manager_cls(
                    obs_config=deepcopy(self.eval_cfg.get("observation", {})),
                    num_envs=self.num_envs,
                    dt=self.dt,
                    task_name=self.task_name,
                    description_cfg=self.eval_cfg.get("description", {}),
                    seeds_per_env=self.env_seed_list,
                )
                self.success = [True] * self.num_envs
                self.end_flag = [False] * self.num_envs
                self.take_action_cnt = [0] * self.num_envs
                self.scene_manager.layout_manager.replay = True
                self.eval_seed = int(self.eval_cfg.get("seed", 0))
                self.seed_manager = seed_manager_cls(config.eval_cfg)
                self.seed_manager.init_eval(completed_layout_ids=[], abandoned_layout_ids=[])
                self.robot_action_dim_info = dim_info_fn(env_cfg=self.eval_cfg)

            def _post_setup_scene(self, sim):
                super()._post_setup_scene(sim)
                self.obs_manager.initialize(self)

            def reset(self, seed=None, options=None):
                self.env_seeds = [int(s) for s in (seed or [0])]
                self.success = [True] * self.num_envs
                self.end_flag = [False] * self.num_envs
                self.take_action_cnt = [0] * self.num_envs
                for idx in range(self.num_envs):
                    self.scene_manager.layout_manager.set_saved_layout(
                        idx, self.seed_manager.get_seed_scene_info(self.env_seeds[idx])
                    )
                manager = self.robot_manager
                for attempt in range(3):
                    # RoboDojo's soft reset sets drive targets but leaves the
                    # previous episode's physical joint positions and velocities in place.
                    if manager.robot_key:
                        manager.set_robot_init_pose()
                        for robot, articulation in zip(manager.robot_list, manager.robot_key):
                            if robot.robot_type == "arm":
                                articulation.write_joint_state_to_sim(
                                    articulation.data.default_joint_pos, articulation.data.default_joint_vel
                                )
                    super().reset(seed=self.env_seeds, options=options)
                    self.obs_manager.reset()
                    self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
                    for _ in range(10):
                        self.render()
                    for idx in range(200):
                        self.sim_step()
                        if idx % 5 == 0:
                            self.obs_manager.render_for_capture()
                            self.obs_manager.get_obs()

                    manager.set_robot_init_state()
                    invalid = {}
                    max_abs_q = 0.0
                    for robot in manager.robot_list:
                        if robot.robot_type != "arm":
                            continue
                        for env_idx, joints in manager.get_joint(robot).items():
                            if not np.isfinite(joints).all() or np.any(np.abs(joints) > 6.5):
                                invalid[(env_idx, robot.arm_name)] = joints.tolist()
                            else:
                                max_abs_q = max(max_abs_q, float(np.max(np.abs(joints))))
                    if not invalid:
                        logger.info(
                            "%s layout %s reset max absolute arm joint %.6f rad",
                            self.task_name, self.env_seeds, max_abs_q,
                        )
                        manager.set_origin_endpose()
                        self.reward_manager.init_state()
                        return

                    logger.warning(
                        "%s layout %s reset attempt %d has invalid arm joints (rad): %s",
                        self.task_name, self.env_seeds, attempt + 1, invalid,
                    )
                raise RuntimeError(f"{self.task_name} layout {self.env_seeds} has invalid arm joints after reset")

            def get_obs(self):
                self.obs_manager.render_for_capture()
                data = self.obs_manager.get_obs(env_idx_list=[0])[0]
                data["env_idx"] = 0
                return data

            def take_action(self, action):
                if self.take_action_cnt[0] >= self.step_lim or self.end_flag[0]:
                    return
                self.take_action_cnt[0] += 1
                control_info = {}
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        continue
                    arm_key = self.robot_manager.process_name(robot.arm_name)
                    control_info[arm_key] = {"position": action[arm_key]}
                    grip_key = self.robot_manager.process_name(robot.gripper_name)
                    if robot.ee_type == "gripper":
                        val = float(np.clip(action[grip_key][0], 0.0, 1.0))
                        lo, hi = robot.gripper_scale
                        val = val * (hi - lo) + lo if robot.gripper_move["sign"] == 1 else (1.0 - val) * (hi - lo) + lo
                        mimic = robot.gripper_move["mimic"]
                        control_info[grip_key] = {"position": [val, val * mimic[1] + mimic[2]]}
                    else:
                        control_info[grip_key] = {"position": action[grip_key]}

                control_seq = self._interpolate_control(control_info, 0)
                self.robot_manager.control_manager.push([0], [control_seq])
                while not self.have_empty([0]):
                    meta = self.robot_manager.control_manager.pop([0])
                    super().step(meta_control_list=meta)
                    self.sim_step(render=False)

                self.reward_manager.step(env_idx_list=[0])
                if getattr(self, "interact", False):
                    if hasattr(self, "query_support_arm_traj"):
                        self.query_support_arm_traj(env_idx=0)
                    if hasattr(self, "check_support_arm_stable"):
                        self.check_support_arm_stable(env_idx=0)
                self.is_episode_end()

            def _interpolate_control(self, control_info, env_idx):
                n = int(self.obs_manager.collect_interval)
                if n <= 0:
                    return [deepcopy(control_info)]
                seq = [deepcopy(control_info) for _ in range(n)]
                interp_n = int(np.floor(n * 0.8))
                for robot in self.robot_manager.robot_list:
                    if robot.type != "target":
                        if hasattr(self, "support_arm_action") and len(self.support_arm_action[env_idx]) > 0:
                            for i in range(n):
                                if not self.support_arm_action[env_idx]:
                                    break
                                seq[i].update(self.support_arm_action[env_idx].pop(0))
                        continue
                    arm_key = self.robot_manager.process_name(robot.arm_name)
                    if arm_key in control_info:
                        cur = self.robot_manager.get_joint(robot, env_idx_list=[env_idx])[env_idx]
                        if cur is not None:
                            cur_arr = np.asarray(cur, dtype=np.float64)
                            tgt_arr = np.asarray(control_info[arm_key]["position"], dtype=np.float64)
                            for i in range(interp_n):
                                alpha = (i + 1) / (interp_n + 1)
                                seq[i][arm_key]["position"] = ((1.0 - alpha) * cur_arr + alpha * tgt_arr).tolist()
                            for i in range(interp_n, n):
                                seq[i][arm_key]["position"] = tgt_arr.tolist()
                    grip_key = self.robot_manager.process_name(robot.gripper_name)
                    if grip_key in control_info and robot.ee_type == "gripper":
                        cur_g = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx][0]
                        tgt_g = float(control_info[grip_key]["position"][0])
                        lo, hi = robot.gripper_scale
                        mimic = robot.gripper_move["mimic"]
                        for i in range(interp_n):
                            alpha = (i + 1) / (interp_n + 1)
                            v = float(np.clip((1.0 - alpha) * cur_g + alpha * tgt_g, lo, hi))
                            seq[i][grip_key]["position"] = [v, v * mimic[1] + mimic[2]]
                        v = float(np.clip(tgt_g, lo, hi))
                        for i in range(interp_n, n):
                            seq[i][grip_key]["position"] = [v, v * mimic[1] + mimic[2]]
                return seq

            def get_control_empty(self, env_idx_list=None):
                if env_idx_list is None:
                    env_idx_list = list(range(self.num_envs))
                return self.robot_manager.control_manager.get_empty(env_idx_list=env_idx_list)

            def have_empty(self, env_idx_list=None):
                if env_idx_list is None:
                    env_idx_list = list(range(self.num_envs))
                return len(self.get_control_empty(env_idx_list=env_idx_list)) != 0

            def is_episode_end(self):
                final_check = False
                for env_idx in range(self.num_envs):
                    if self.take_action_cnt[env_idx] >= self.step_lim or (
                        not self.success[env_idx] and not self.end_flag[env_idx]
                    ):
                        final_check = True
                        break
                reward_list = self.reward_manager.get_reward(final_check=final_check)
                for env_idx in range(self.num_envs):
                    if self.end_flag[env_idx]:
                        continue
                    if reward_list[env_idx] > 1 - 1e-3:
                        self.end_flag[env_idx] = True
                        self.success[env_idx] = True
                        continue
                    if self.take_action_cnt[env_idx] >= self.step_lim or not self.success[env_idx]:
                        self.end_flag[env_idx] = True
                        self.success[env_idx] = False
                return all(self.end_flag)

            def close(self):
                self.obs_manager.reset()
                super().close()

        return StandaloneRoboDojoEnv(env_cfg, app)

    def _ensure_simulation_app(self) -> Any:
        global _SIMULATION_APP
        if _SIMULATION_APP is not None:
            return _SIMULATION_APP
        import argparse

        from isaaclab.app import AppLauncher
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        cli = ["--headless", "--enable_cameras"] if self.headless else ["--enable_cameras"]
        args = parser.parse_args(cli)
        add_zero_delay_kit_args(args)
        _SIMULATION_APP = AppLauncher(args).app
        return _SIMULATION_APP

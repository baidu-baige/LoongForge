# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VLABench benchmark adapter and pure-math protocol helpers.

All geometry, observation packing, and action decoding helpers are pure
NumPy/SciPy functions with no ``VLABench`` or ``mujoco`` import at module load
time so unit tests and orchestrator planning run in the policy-server Python
environment.
"""

from __future__ import annotations

from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation

from loongforge.evaluation.embodied.adapters.base import BaseBenchmarkAdapter

VLABENCH_TRACKS: Tuple[str, ...] = (
    "track_1_in_distribution",
    "track_2_cross_category",
    "track_3_common_sense",
    "track_4_semantic_instruction",
    "track_6_unseen_texture",
)

VLABENCH_XVLA_TRACKS: Tuple[str, ...] = (
    "track_1_in_distribution",
    "track_2_cross_category",
    "track_3_common_sense",
    "track_4_semantic_instruction",
)

VLABENCH_PRIMITIVE_10_TASKS: Tuple[str, ...] = (
    "add_condiment",
    "insert_flower",
    "select_book",
    "select_chemistry_tube",
    "select_drink",
    "select_fruit",
    "select_mahjong",
    "select_painting",
    "select_poker",
    "select_toy",
)

# Official VLABench Franka robot base offset in world frame.
VLABENCH_ROBOT_FRAME = np.array([0.0, -0.4, 0.78], dtype=np.float64)

# MuJoCo camera indices in VLABench dm_env: 0=right, 1=left, 2=front, 3=wrist.
# Both X-VLA and openpi pi0.5 consume only cameras (0, 2, 3).
VLABENCH_ACTIVE_CAMERA_IDS: Tuple[int, ...] = (0, 2, 3)

logger = logging.getLogger(__name__)

DEFAULT_MAX_EPISODE_LENGTH = 200
DEFAULT_SUBSTEP_TOLERANCE = 1e-2
DEFAULT_INTENTION_THRESHOLD = 0.1
DEFAULT_CONTROL_HZ = 10

# Official published per-task macro reference success rates for
# VLABench/pi05-primitive-10task (openpi pi05_ft_vlabench_primitive).
OFFICIAL_PI05_PRIMITIVE_10TASK_REF: Dict[str, Dict[str, float]] = {
    "track_1_in_distribution": {
        "add_condiment": 0.56,
        "insert_flower": 0.22,
        "select_book": 0.545,
        "select_chemistry_tube": 0.367,
        "select_drink": 0.44,
        "select_fruit": 0.42,
        "select_mahjong": 0.38,
        "select_painting": 0.30,
        "select_poker": 0.52,
        "select_toy": 0.30,
        "avg": 0.406,
    },
    "track_2_cross_category": {
        "add_condiment": 0.06,
        "insert_flower": 0.04,
        "select_book": 0.02,
        "select_chemistry_tube": 0.16,
        "select_drink": 0.10,
        "select_fruit": 0.36,
        "select_mahjong": 0.27,
        "select_painting": 0.32,
        "select_poker": 0.50,
        "select_toy": 0.24,
        "avg": 0.226,
    },
    "track_3_common_sense": {
        "add_condiment": 0.20,
        "insert_flower": 0.10,
        "select_book": 0.383,
        "select_chemistry_tube": 0.32,
        "select_drink": 0.10,
        "select_fruit": 0.20,
        "select_mahjong": 0.00,
        "select_painting": 0.24,
        "select_poker": 0.20,
        "select_toy": 0.06,
        "avg": 0.180,
    },
    "track_4_semantic_instruction": {
        "add_condiment": 0.02,
        "insert_flower": 0.10,
        "select_book": 0.333,
        "select_chemistry_tube": 0.245,
        "select_drink": 0.30,
        "select_fruit": 0.14,
        "select_mahjong": 0.205,
        "select_painting": 0.12,
        "select_poker": 0.04,
        "select_toy": 0.074,
        "avg": 0.161,
    },
    "track_6_unseen_texture": {
        "add_condiment": 0.48,
        "insert_flower": 0.10,
        "select_book": 0.383,
        "select_chemistry_tube": 0.354,
        "select_drink": 0.18,
        "select_fruit": 0.20,
        "select_mahjong": 0.217,
        "select_painting": 0.30,
        "select_poker": 0.32,
        "select_toy": 0.08,
        "avg": 0.256,
    },
}


def vlabench_quat_wxyz_to_euler_xyz(quat_wxyz: Sequence[float], is_degree: bool = False) -> np.ndarray:
    """Convert VLABench ``(w, x, y, z)`` quaternion to intrinsic ``xyz`` Euler angles.

    Matches ``VLABench.utils.utils.quaternion_to_euler``.
    """
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if q.size < 4:
        raise ValueError(f"Expected 4D wxyz quaternion, got shape {q.shape}")
    rot = Rotation.from_quat([q[1], q[2], q[3], q[0]])
    return np.asarray(rot.as_euler("xyz", degrees=is_degree), dtype=np.float64)


def vlabench_euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert ``(roll, pitch, yaw)`` radians to VLABench ``(w, x, y, z)`` quaternion.

    Matches ``VLABench.utils.utils.euler_to_quaternion`` analytically.
    """
    cy = float(np.cos(yaw * 0.5))
    sy = float(np.sin(yaw * 0.5))
    cp = float(np.cos(pitch * 0.5))
    sp = float(np.sin(pitch * 0.5))
    cr = float(np.cos(roll * 0.5))
    sr = float(np.sin(roll * 0.5))

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (qw, qx, qy, qz)


def rotate6d_interleaved_to_euler_xyz(v6: np.ndarray) -> np.ndarray:
    """Convert interleaved 6D rotation ``[..., 6]`` to ``xyz`` Euler angles in radians.

    Matches ``2toINF/X-VLA/evaluation/vlabench/vlabench_client.py::rotate6D_to_euler``:
    ``a1 = v6[..., 0:5:2]`` and ``a2 = v6[..., 1:6:2]`` followed by Gram-Schmidt
    orthonormalization and ``Rotation.from_matrix(...).as_euler('xyz')``.
    """
    arr = np.asarray(v6, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected last dimension 6 for rot6d, got {arr.shape[-1]}")
    a1 = arr[..., 0:5:2]
    a2 = arr[..., 1:6:2]
    norm1 = np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-8)
    b1 = a1 / norm1
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2_raw = a2 - proj
    norm2 = np.maximum(np.linalg.norm(b2_raw, axis=-1, keepdims=True), 1e-8)
    b2 = b2_raw / norm2
    b3 = np.cross(b1, b2)
    rot_mats = np.stack((b1, b2, b3), axis=-1)
    return np.asarray(Rotation.from_matrix(rot_mats).as_euler("xyz", degrees=False), dtype=np.float64)


def resolve_vlabench_root(vlabench_root: str = "") -> str:
    """Resolve ``VLABENCH_ROOT`` from explicit override or environment variable."""
    if str(vlabench_root or "").strip():
        return str(Path(str(vlabench_root)).expanduser())
    env_root = os.environ.get("VLABENCH_ROOT", "").strip()
    if env_root:
        return str(Path(env_root).expanduser())
    try:
        import VLABench

        return str(Path(VLABench.__file__).resolve().parent)
    except Exception:
        return ""


def load_track_episode_configs(track: str, vlabench_root: str = "") -> Dict[str, List[Any]]:
    """Load ``configs/evaluation/tracks/<track>.json`` from ``VLABENCH_ROOT``."""
    root = resolve_vlabench_root(vlabench_root)
    if not root:
        raise ValueError(
            "VLABENCH_ROOT must be set (via benchmark.vlabench_root, env.vlabench_root, "
            "or VLABENCH_ROOT env var) to load track configs."
        )
    track_name = str(track).strip()
    if track_name.endswith(".json"):
        track_path = Path(track_name)
    else:
        track_path = Path(root) / "configs" / "evaluation" / "tracks" / f"{track_name}.json"
    if not track_path.is_file():
        raise FileNotFoundError(f"VLABench track config not found: {track_path}")
    data = json.loads(track_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict mapping task -> episode configs in {track_path}")
    return data


@lru_cache(maxsize=8)
def _load_task_config_json(cfg_path_str: str) -> Dict[str, Any]:
    """Read and cache ``configs/task_config.json`` by resolved path."""
    data = json.loads(Path(cfg_path_str).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {cfg_path_str}, got {type(data).__name__}")
    return data


def resolve_task_max_episode_length(
    task_name: str,
    vlabench_root: str = "",
    max_steps_override: int = 0,
) -> int:
    """Resolve per-task ``max_episode_length`` matching ``VLABench`` ``Evaluator``.

    When ``max_steps_override > 0``, returns that explicit override. Otherwise reads
    ``configs/task_config.json`` under ``vlabench_root`` (matching ``add_condiment=300``,
    ``select_painting=100``, ``select_poker=100``, others ``200``) without importing
    ``mujoco``/``dm_control``. Corrupted ``task_config.json`` files raise instead of
    silently falling back; missing files or task entries log a warning and return
    :data:`DEFAULT_MAX_EPISODE_LENGTH`.
    """
    if int(max_steps_override or 0) > 0:
        return int(max_steps_override)
    root = resolve_vlabench_root(vlabench_root)
    if not root:
        logger.warning(
            "VLABench task %r falling back to default max_episode_length=%d (vlabench_root not set)",
            task_name,
            DEFAULT_MAX_EPISODE_LENGTH,
        )
        return DEFAULT_MAX_EPISODE_LENGTH

    cfg_path = Path(root) / "configs" / "task_config.json"
    if not cfg_path.is_file():
        logger.warning(
            "VLABench task %r falling back to default max_episode_length=%d (missing %s)",
            task_name,
            DEFAULT_MAX_EPISODE_LENGTH,
            cfg_path,
        )
        return DEFAULT_MAX_EPISODE_LENGTH

    task_configs = _load_task_config_json(str(cfg_path.resolve()))
    candidates = [str(task_name), f"{task_name}_series"]
    try:
        from VLABench.configs import name2config
        from VLABench.utils.utils import find_key_by_value

        mapped = find_key_by_value(name2config, task_name)
        if mapped and mapped not in candidates:
            candidates.append(str(mapped))
    except ImportError:
        pass
    for key in candidates:
        entry = task_configs.get(key)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid task_config.json entry for {key!r}: expected mapping")
        eval_cfg = entry.get("evaluation")
        if eval_cfg is None:
            continue
        if not isinstance(eval_cfg, dict):
            raise ValueError(f"Invalid evaluation section for {key!r} in {cfg_path}")
        val = eval_cfg.get("max_episode_length")
        if val is not None:
            parsed = int(val)
            if parsed <= 0:
                raise ValueError(f"max_episode_length for {key!r} must be > 0, got {parsed}")
            return parsed

    logger.warning(
        "VLABench task %r has no explicit max_episode_length in %s; falling back to %d",
        task_name,
        cfg_path,
        DEFAULT_MAX_EPISODE_LENGTH,
    )
    return DEFAULT_MAX_EPISODE_LENGTH


def _extract_rgb_by_cam(
    rgb_views: Union[np.ndarray, Sequence[np.ndarray], Mapping[int, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Map VLABench camera views to canonical names ``primary/right/wrist[/left]``.

    VLABench MuJoCo camera indices: ``0=right``, ``1=left``, ``2=front``, ``3=wrist``.
    Canonical keys:
    - ``primary`` <- ``cam 2`` (front)
    - ``right``   <- ``cam 0`` (right / main_view in X-VLA / second_image in openpi)
    - ``wrist``   <- ``cam 3`` (image_wrist)
    - ``left``    <- ``cam 1`` (optional; omitted under selective RGB rendering)
    """
    if isinstance(rgb_views, Mapping):
        cam0 = rgb_views.get(0)
        cam1 = rgb_views.get(1)
        cam2 = rgb_views.get(2)
        cam3 = rgb_views.get(3)
    else:
        arr = np.asarray(rgb_views)
        if arr.ndim != 4 or arr.shape[0] < 4:
            raise ValueError(f"Expected (4, H, W, 3) multiview RGB array, got shape {arr.shape}")
        cam0, cam1, cam2, cam3 = arr[0], arr[1], arr[2], arr[3]

    if cam0 is None or cam2 is None or cam3 is None:
        raise ValueError("VLABench canonical observation requires camera IDs 0 (right), 2 (front), and 3 (wrist)")

    images: Dict[str, np.ndarray] = {
        "primary": np.asarray(cam2, dtype=np.uint8),
        "right": np.asarray(cam0, dtype=np.uint8),
        "wrist": np.asarray(cam3, dtype=np.uint8),
    }
    if cam1 is not None:
        images["left"] = np.asarray(cam1, dtype=np.uint8)
    return images


def extract_canonical_obs(
    rgb_views: Union[np.ndarray, Sequence[np.ndarray], Mapping[int, np.ndarray]],
    ee_state: Sequence[float],
    instruction: str,
    robot_frame: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Build a LoongForge canonical observation dict from VLABench raw state and RGB views."""
    ee = np.asarray(ee_state, dtype=np.float64).reshape(-1)
    if ee.size < 8:
        raise ValueError(f"VLABench ee_state must have >=8 elements, got shape {ee.shape}")
    frame = (
        VLABENCH_ROBOT_FRAME.copy()
        if robot_frame is None
        else np.asarray(robot_frame, dtype=np.float64).reshape(3)
    )
    ee_pos_rel = (ee[:3] - frame).astype(np.float64)
    ee_euler_xyz = vlabench_quat_wxyz_to_euler_xyz(ee[3:7])
    gripper = np.asarray([float(ee[7])], dtype=np.float32)

    return {
        "images": _extract_rgb_by_cam(rgb_views),
        "instruction": str(instruction or ""),
        "state_raw": {
            "ee_state": ee.astype(np.float64),
            "robot_frame": frame.astype(np.float64),
            "ee_pos_rel": ee_pos_rel.astype(np.float32),
            "ee_euler_xyz": ee_euler_xyz.astype(np.float32),
            "gripper": gripper,
        },
    }


def _coerce_chunk_and_frame(
    raw_chunk: np.ndarray,
    *,
    min_dim: int,
    mode_name: str,
    robot_frame: Optional[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Validate 2D action chunk ``(H, >=min_dim)`` and resolve the 3D robot base offset."""
    arr = np.asarray(raw_chunk, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] < min_dim:
        raise ValueError(f"{mode_name} chunk must have shape (H, >={min_dim}), got {arr.shape}")
    frame = (
        VLABENCH_ROBOT_FRAME
        if robot_frame is None
        else np.asarray(robot_frame, dtype=np.float64).reshape(3)
    )
    return arr, frame


def _gripper_2d(is_open: bool) -> np.ndarray:
    return np.ones(2, dtype=np.float64) * 0.04 if is_open else np.zeros(2, dtype=np.float64)


def decode_xvla_ee6d_chunk(
    raw_chunk: np.ndarray,
    robot_frame: Optional[Sequence[float]] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode X-VLA raw ``[H, >=10]`` ee6d chunk into VLABench ``(pos, euler, gripper_2d)`` steps.

    Exact parity with ``2toINF/X-VLA/evaluation/vlabench/vlabench_client.py``:
    - ``pos_rel = action[:, :3]``, ``world_pos = pos_rel + robot_frame``
    - ``euler = rotate6d_interleaved_to_euler_xyz(action[:, 3:9])``
    - ``open_close = action[:, 9]``: ``<= 0.5`` -> OPEN ``[0.04, 0.04]``, else CLOSED ``[0.0, 0.0]``
    """
    arr, frame = _coerce_chunk_and_frame(raw_chunk, min_dim=10, mode_name="xvla_ee6d", robot_frame=robot_frame)
    target_euler = rotate6d_interleaved_to_euler_xyz(arr[:, 3:9])
    return [
        (arr[idx, :3] + frame, target_euler[idx], _gripper_2d(float(arr[idx, 9]) <= 0.5))
        for idx in range(arr.shape[0])
    ]


def decode_openpi_delta_ee_chunk(
    raw_chunk: np.ndarray,
    chunk_start_pose6: Sequence[float],
    robot_frame: Optional[Sequence[float]] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode openpi pi0.5 ``[H, >=7]`` delta-EE chunk into VLABench ``(pos, euler, gripper_2d)`` steps.

    Exact parity with ``Shiduo-zh/openpi`` (``pi05`` branch, ``LeRobotVLABenchDataConfig`` +
    ``examples/vlabench/eval.py``):
    - ``AbsoluteActions(make_bool_mask(6, -1))`` adds chunk-start ``[ee_pos_rel(3), ee_euler(3)]``
      to ``raw_chunk[:, :6]`` while keeping ``raw_chunk[:, 6]`` (gripper) absolute.
    - ``world_pos = abs_pos_rel + robot_frame``
    - ``gripper >= 0.1`` -> OPEN ``[0.04, 0.04]``, else CLOSED ``[0.0, 0.0]``.
    """
    arr, frame = _coerce_chunk_and_frame(raw_chunk, min_dim=7, mode_name="openpi_delta_ee", robot_frame=robot_frame)
    start_pose = np.asarray(chunk_start_pose6, dtype=np.float64).reshape(-1)
    if start_pose.size != 6:
        raise ValueError(f"chunk_start_pose6 must have 6 elements, got {start_pose.size}")
    abs_pose = arr[:, :6] + start_pose[None, :]
    return [
        (abs_pose[idx, :3] + frame, abs_pose[idx, 3:6], _gripper_2d(float(arr[idx, 6]) >= 0.1))
        for idx in range(arr.shape[0])
    ]


def decode_ee_euler_chunk(
    raw_chunk: np.ndarray,
    robot_frame: Optional[Sequence[float]] = None,
    *,
    gripper_open_threshold: float = 0.1,
    gripper_open_above: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode generic absolute EE Euler ``[H, >=7]`` actions ``[pos_rel(3), euler(3), grip(1)]``."""
    arr, frame = _coerce_chunk_and_frame(raw_chunk, min_dim=7, mode_name="ee_euler", robot_frame=robot_frame)
    steps: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx in range(arr.shape[0]):
        grip = float(arr[idx, 6])
        is_open = (grip >= gripper_open_threshold) if gripper_open_above else (grip <= gripper_open_threshold)
        steps.append((arr[idx, :3] + frame, arr[idx, 3:6], _gripper_2d(is_open)))
    return steps


def decode_action_chunk(
    raw_chunk: np.ndarray,
    action_mode: str,
    *,
    chunk_start_pose6: Optional[Sequence[float]] = None,
    robot_frame: Optional[Sequence[float]] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Dispatch VLABench chunk decoding by ``action_mode``."""
    mode = str(action_mode or "").strip().lower()
    if mode == "xvla_ee6d":
        return decode_xvla_ee6d_chunk(raw_chunk, robot_frame=robot_frame)
    if mode == "openpi_delta_ee":
        if chunk_start_pose6 is None:
            raise ValueError("openpi_delta_ee decoding requires chunk_start_pose6")
        return decode_openpi_delta_ee_chunk(raw_chunk, chunk_start_pose6, robot_frame=robot_frame)
    if mode == "ee_euler":
        return decode_ee_euler_chunk(raw_chunk, robot_frame=robot_frame)
    raise ValueError(f"Unsupported VLABench action_mode: {action_mode!r}")


def render_active_rgb_views(
    env: Any,
    camera_ids: Sequence[int] = VLABENCH_ACTIVE_CAMERA_IDS,
) -> Dict[int, np.ndarray]:
    """Render only the required RGB cameras from a VLABench ``dm_env`` instance.

    Avoids unused camera views and the 8 unused depth/segmentation EGL passes in
    ``env.get_observation(require_pcd=False)`` while producing bit-identical RGB
    frames via the exact same ``env.render(camera_id=cam, **env.render_options)`` call.
    """
    render_options = getattr(env, "render_options", None) or {}
    views: Dict[int, np.ndarray] = {}
    for cam in camera_ids:
        views[int(cam)] = np.asarray(env.render(camera_id=int(cam), **render_options), dtype=np.uint8)
    return views


def capture_vlabench_obs(
    env: Any,
    *,
    selective_rgb_only: bool = True,
    camera_ids: Sequence[int] = VLABENCH_ACTIVE_CAMERA_IDS,
    robot_frame: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """Capture canonical observation (and optional 4-view RGB array for video) from ``env``."""
    instruction = str(env.task.get_instruction())
    frame = (
        np.asarray(env.get_robot_frame_position(), dtype=np.float64).reshape(3)
        if robot_frame is None
        else np.asarray(robot_frame, dtype=np.float64).reshape(3)
    )
    if selective_rgb_only:
        rgb_views = render_active_rgb_views(env, camera_ids=camera_ids)
        ee_state = env.robot.get_ee_state(env.physics)
        canonical = extract_canonical_obs(rgb_views, ee_state, instruction, robot_frame=frame)
        return canonical, None

    raw_obs = env.get_observation(require_pcd=False)
    rgb_all = np.asarray(raw_obs["rgb"], dtype=np.uint8)
    canonical = extract_canonical_obs(rgb_all, raw_obs["ee_state"], instruction, robot_frame=frame)
    return canonical, rgb_all


def step_ee_target(
    env: Any,
    world_pos: np.ndarray,
    target_euler_xyz: np.ndarray,
    gripper_state: np.ndarray,
    *,
    max_substeps: int = 1,
    tolerance: float = DEFAULT_SUBSTEP_TOLERANCE,
) -> bool:
    """Solve IK and execute up to ``max_substeps`` in VLABench; return ``True`` on task success.

    Exact match to ``VLABench/evaluation/evaluator/base.py::Evaluator.evaluate_single_episode``.
    """
    quat_wxyz = vlabench_euler_xyz_to_quat_wxyz(
        float(target_euler_xyz[0]),
        float(target_euler_xyz[1]),
        float(target_euler_xyz[2]),
    )
    _, qpos = env.robot.get_qpos_from_ee_pos(physics=env.physics, pos=world_pos, quat=quat_wxyz)
    env_action = np.concatenate(
        [
            np.asarray(qpos, dtype=np.float64).reshape(-1),
            np.asarray(gripper_state, dtype=np.float64).reshape(-1),
        ]
    )
    substeps = max(1, int(max_substeps))
    for _ in range(substeps):
        timestep = env.step(env_action)
        if timestep.last():
            return True
        current_qpos = np.asarray(env.task.robot.get_qpos(env.physics), dtype=np.float64).reshape(-1)
        diff = current_qpos - env_action[:7]
        if float(np.max(diff)) < tolerance and float(np.min(diff)) > -tolerance:
            break
    return False


class VLABenchAdapter(BaseBenchmarkAdapter):
    """VLABench observation and EE-space action adapter."""

    # Keeps orchestrator M×N decoder composition at IdentityDecoder so model-specific
    # decoding is controlled explicitly via ``action_mode``.
    action_space: str = "vlabench_ee"
    default_fps: int = DEFAULT_CONTROL_HZ

    def __init__(
        self,
        action_mode: str = "xvla_ee6d",
        max_steps: int = DEFAULT_MAX_EPISODE_LENGTH,
        max_substeps: int = 1,
        tolerance: float = DEFAULT_SUBSTEP_TOLERANCE,
        intention_score_threshold: float = DEFAULT_INTENTION_THRESHOLD,
    ) -> None:
        self.action_mode = str(action_mode)
        self.max_steps = int(max_steps)
        self.max_substeps = int(max_substeps)
        self.tolerance = float(tolerance)
        self.intention_score_threshold = float(intention_score_threshold)

    def obs_to_canonical(self, env_obs: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Convert VLABench observation dict into LoongForge canonical observation."""
        return extract_canonical_obs(
            rgb_views=env_obs["rgb"],
            ee_state=env_obs["ee_state"],
            instruction=str(env_obs.get("instruction") or context.get("instruction") or ""),
            robot_frame=env_obs.get("robot_frame", context.get("robot_frame")),
        )

    def action_from_canonical(
        self, canonical_action: Dict[str, Any], context: Dict[str, Any]
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decode raw model action chunk into ``(world_pos, euler_xyz, gripper_2d)`` tuples."""
        raw = canonical_action.get("actions", canonical_action.get("action"))
        if raw is None:
            raise ValueError("canonical_action must contain 'actions' or 'action'")
        return decode_action_chunk(
            np.asarray(raw, dtype=np.float64),
            action_mode=str(context.get("action_mode") or self.action_mode),
            chunk_start_pose6=context.get("chunk_start_pose6"),
            robot_frame=context.get("robot_frame"),
        )

    def get_eval_context(self) -> Dict[str, Any]:
        """Return VLABench adapter metadata."""
        return {
            "benchmark": "vlabench",
            "control_hz": self.default_fps,
            "max_steps": self.max_steps,
            "max_substeps": self.max_substeps,
            "tolerance": self.tolerance,
            "intention_score_threshold": self.intention_score_threshold,
            "action_mode": self.action_mode,
        }

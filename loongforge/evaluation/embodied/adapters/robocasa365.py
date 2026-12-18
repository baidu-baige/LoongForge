# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboCasa365 (Panda-Omron 12-DoF mobile manipulation) benchmark adapter.

RoboCasa365 (v1.0.1 / robosuite v1.5.2) exposes Gym environments registered as
``robocasa/<TaskName>`` via ``robocasa.wrappers.gym_wrapper.RoboCasaGymEnv``.
Each observation dictionary carries three 256x256 RGB views (already flipped
upright by ``RoboCasaGymEnv``):

* ``video.robot0_agentview_left``
* ``video.robot0_agentview_right``
* ``video.robot0_eye_in_hand``

and five proprioception vectors (total 16-D):

* ``state.end_effector_position_relative`` (3)
* ``state.end_effector_rotation_relative`` (4, xyzw quaternion)
* ``state.gripper_qpos`` (2)
* ``state.base_position`` (3)
* ``state.base_rotation`` (4, xyzw quaternion)

Actions are 12-D vectors mapped to the 5-key Gym action dict matching
``robocasa.utils.env_utils.convert_action``:

* ``action.end_effector_position`` [0:3]
* ``action.end_effector_rotation`` [3:6]
* ``action.gripper_close`` [6:7]
* ``action.base_motion`` [7:11]
* ``action.control_mode`` [11:12]

This adapter is simulator-side and framework-agnostic; it exposes the five raw
proprioception arrays under ``canonical["state_raw"]`` so each model's
PayloadBuilder can pack the exact camera order and 16-D state order expected by
its checkpoint (e.g., GR00T-N1.6 puts ``gripper_qpos`` at ``[7:9]`` with
``[wrist, left, right]``, while pi0.5 puts ``gripper_qpos`` at ``[14:16]`` with
``[left, wrist, right]``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from loongforge.evaluation.embodied.adapters.base import BaseBenchmarkAdapter

ROBOCASA365_ACTION_DIM = 12
ROBOCASA365_STATE_DIM = 16
ROBOCASA365_DEFAULT_CONTROL_HZ = 20
ROBOCASA365_IMAGE_RESOLUTION = 256

# Official RoboCasa365 v1.0.1 target50 multitask protocol: 18 atomic_seen +
# 16 composite_seen + 16 composite_unseen = 50 tasks.
ROBOCASA365_TARGET50_SPLITS: Dict[str, Tuple[str, ...]] = {
    "atomic_seen": (
        "CloseBlenderLid",
        "CloseFridge",
        "CloseToasterOvenDoor",
        "CoffeeSetupMug",
        "NavigateKitchen",
        "OpenCabinet",
        "OpenDrawer",
        "OpenStandMixerHead",
        "PickPlaceCounterToCabinet",
        "PickPlaceCounterToStove",
        "PickPlaceDrawerToCounter",
        "PickPlaceSinkToCounter",
        "PickPlaceToasterToCounter",
        "SlideDishwasherRack",
        "TurnOffStove",
        "TurnOnElectricKettle",
        "TurnOnMicrowave",
        "TurnOnSinkFaucet",
    ),
    "composite_seen": (
        "DeliverStraw",
        "GetToastedBread",
        "KettleBoiling",
        "LoadDishwasher",
        "PackIdenticalLunches",
        "PreSoakPan",
        "PrepareCoffee",
        "RinseSinkBasin",
        "ScrubCuttingBoard",
        "SearingMeat",
        "SetUpCuttingStation",
        "StackBowlsCabinet",
        "SteamInMicrowave",
        "StirVegetables",
        "StoreLeftoversInBowl",
        "WashLettuce",
    ),
    "composite_unseen": (
        "ArrangeBreadBasket",
        "ArrangeTea",
        "BreadSelection",
        "CategorizeCondiments",
        "CuttingToolSelection",
        "GarnishPancake",
        "GatherTableware",
        "HeatKebabSandwich",
        "MakeIceLemonade",
        "PanTransfer",
        "PortionHotDogs",
        "RecycleBottlesByType",
        "SeparateFreezerRack",
        "WaffleReheat",
        "WashFruitColander",
        "WeighIngredients",
    ),
}

ROBOCASA365_TARGET50_TASKS: Tuple[str, ...] = (
    ROBOCASA365_TARGET50_SPLITS["atomic_seen"]
    + ROBOCASA365_TARGET50_SPLITS["composite_seen"]
    + ROBOCASA365_TARGET50_SPLITS["composite_unseen"]
)

ROBOCASA365_TASK_TO_SPLIT: Dict[str, str] = {
    task: split
    for split, tasks in ROBOCASA365_TARGET50_SPLITS.items()
    for task in tasks
}

# Exact official per-task horizons from robocasa v1.0.1 (commit 3443cdf,
# robocasa.utils.dataset_registry_utils.get_task_horizon). These horizons
# already incorporate the v1.0.1 1.5x horizon extension — do not multiply by
# 1.5 again.
ROBOCASA365_TASK_HORIZONS: Dict[str, int] = {
    # atomic_seen (18)
    "CloseBlenderLid": 900,
    "CloseFridge": 900,
    "CloseToasterOvenDoor": 450,
    "CoffeeSetupMug": 600,
    "NavigateKitchen": 450,
    "OpenCabinet": 1050,
    "OpenDrawer": 750,
    "OpenStandMixerHead": 450,
    "PickPlaceCounterToCabinet": 750,
    "PickPlaceCounterToStove": 600,
    "PickPlaceDrawerToCounter": 750,
    "PickPlaceSinkToCounter": 900,
    "PickPlaceToasterToCounter": 600,
    "SlideDishwasherRack": 450,
    "TurnOffStove": 750,
    "TurnOnElectricKettle": 450,
    "TurnOnMicrowave": 450,
    "TurnOnSinkFaucet": 600,
    # composite_seen (16)
    "DeliverStraw": 2550,
    "GetToastedBread": 3000,
    "KettleBoiling": 1500,
    "LoadDishwasher": 1800,
    "PackIdenticalLunches": 3900,
    "PreSoakPan": 2400,
    "PrepareCoffee": 1800,
    "RinseSinkBasin": 1350,
    "ScrubCuttingBoard": 1200,
    "SearingMeat": 4350,
    "SetUpCuttingStation": 2400,
    "StackBowlsCabinet": 2100,
    "SteamInMicrowave": 2100,
    "StirVegetables": 2400,
    "StoreLeftoversInBowl": 2550,
    "WashLettuce": 1650,
    # composite_unseen (16)
    "ArrangeBreadBasket": 4350,
    "ArrangeTea": 2250,
    "BreadSelection": 1950,
    "CategorizeCondiments": 1650,
    "CuttingToolSelection": 1200,
    "GarnishPancake": 2700,
    "GatherTableware": 2250,
    "HeatKebabSandwich": 2700,
    "MakeIceLemonade": 3000,
    "PanTransfer": 1800,
    "PortionHotDogs": 2250,
    "RecycleBottlesByType": 2850,
    "SeparateFreezerRack": 2400,
    "WaffleReheat": 4050,
    "WashFruitColander": 3150,
    "WeighIngredients": 3000,
}

# Official leaderboard references (RoboCasa365 v1.0.1 target50, 50 eps/task).
ROBOCASA365_LEADERBOARD_REFS: Dict[str, Dict[str, float]] = {
    "groot_n1_6_multitask": {
        "overall": 0.219,
        "atomic_seen": 0.511,
        "composite_seen": 0.094,
        "composite_unseen": 0.017,
    },
    "pi05_pretrain_human300": {
        "overall": 0.169,
        "atomic_seen": 0.396,
        "composite_seen": 0.071,
        "composite_unseen": 0.012,
    },
}


def resolve_robocasa365_tasks(
    tasks: Any = None,
    task_name: str = "",
) -> List[str]:
    """Expand a task spec (``target50``, split name, or explicit task list) into task names."""
    if tasks is not None:
        raw_items: Sequence[str] = [tasks] if isinstance(tasks, str) else list(tasks)
        expanded: List[str] = []
        seen: set[str] = set()
        for item in raw_items:
            token = str(item).strip()
            if not token:
                continue
            low = token.lower()
            if low in {"target50", "all", "*"}:
                candidates: Sequence[str] = ROBOCASA365_TARGET50_TASKS
            elif low in ROBOCASA365_TARGET50_SPLITS:
                candidates = ROBOCASA365_TARGET50_SPLITS[low]
            else:
                candidates = (token,)
            for name in candidates:
                if name not in seen:
                    seen.add(name)
                    expanded.append(name)
        if expanded:
            return expanded
    name = str(task_name or "").strip()
    if name:
        low = name.lower()
        if low in {"target50", "all", "*"}:
            return list(ROBOCASA365_TARGET50_TASKS)
        if low in ROBOCASA365_TARGET50_SPLITS:
            return list(ROBOCASA365_TARGET50_SPLITS[low])
        return [name]
    raise ValueError("robocasa365 requires benchmark.task_name or benchmark.tasks")


def get_robocasa365_horizon(task_name: str, *, fallback_to_pkg: bool = True) -> int:
    """Return the official RoboCasa365 v1.0.1 step horizon for ``task_name``."""
    if task_name in ROBOCASA365_TASK_HORIZONS:
        return int(ROBOCASA365_TASK_HORIZONS[task_name])
    if fallback_to_pkg:
        try:
            from robocasa.utils.dataset_registry_utils import get_task_horizon

            return int(get_task_horizon(task_name))
        except Exception:
            pass
    raise ValueError(f"Unknown RoboCasa365 task horizon for task_name={task_name!r}")


def convert_action_12d_to_dict(action: Any) -> Dict[str, np.ndarray]:
    """Convert a flat 12-D Panda-Omron action vector into the RoboCasa Gym action dict.

    Matches ``robocasa.utils.env_utils.convert_action`` exactly.
    """
    arr = np.asarray(action, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[0]
    arr = arr.reshape(-1)
    if arr.size < ROBOCASA365_ACTION_DIM:
        raise ValueError(
            f"RoboCasa365 Panda-Omron action expects at least {ROBOCASA365_ACTION_DIM}D, "
            f"got shape {np.asarray(action).shape}"
        )
    vec = arr[:ROBOCASA365_ACTION_DIM].copy()
    return {
        "action.end_effector_position": vec[0:3],
        "action.end_effector_rotation": vec[3:6],
        "action.gripper_close": vec[6:7],
        "action.base_motion": vec[7:11],
        "action.control_mode": vec[11:12],
    }


def _select_env_slice(value: Any, env_id: Optional[int], expected_ndim: int) -> np.ndarray:
    """Select one environment's array from either single-env or vectorized obs."""
    arr = np.asarray(value)
    if env_id is not None and arr.ndim > expected_ndim:
        arr = arr[env_id]
    # Squeeze any leading temporal history singleton (e.g. MultiStepWrapper [1, ...])
    while arr.ndim > expected_ndim and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _extract_image(
    env_obs: Dict[str, Any],
    gym_key: str,
    raw_key: str,
    env_id: Optional[int],
) -> np.ndarray:
    """Extract a uint8 HWC camera image from RoboCasaGymEnv or raw robosuite obs."""
    if gym_key in env_obs:
        img = _select_env_slice(env_obs[gym_key], env_id, expected_ndim=3)
    elif raw_key in env_obs:
        img = _select_env_slice(env_obs[raw_key], env_id, expected_ndim=3)
        img = img[::-1, :, :]
    else:
        raise KeyError(
            f"RoboCasa365 observation missing camera key {gym_key!r} (or {raw_key!r}); "
            f"available keys: {sorted(env_obs.keys())}"
        )
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB image for {gym_key!r}, got shape {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _extract_state_vector(
    env_obs: Dict[str, Any],
    gym_key: str,
    raw_key: str,
    expected_dim: int,
    env_id: Optional[int],
) -> np.ndarray:
    """Extract a flat float32 state vector from RoboCasaGymEnv or raw robosuite obs."""
    if gym_key in env_obs:
        vec = _select_env_slice(env_obs[gym_key], env_id, expected_ndim=1)
    elif raw_key in env_obs:
        vec = _select_env_slice(env_obs[raw_key], env_id, expected_ndim=1)
    else:
        raise KeyError(
            f"RoboCasa365 observation missing state key {gym_key!r} (or {raw_key!r}); "
            f"available keys: {sorted(env_obs.keys())}"
        )
    out = np.asarray(vec, dtype=np.float32).reshape(-1)
    if out.size != expected_dim:
        raise ValueError(f"Expected {expected_dim}D state for {gym_key!r}, got {out.size}D")
    return out


def _extract_instruction(
    env_obs: Dict[str, Any],
    context: Dict[str, Any],
    env_id: Optional[int],
) -> str:
    """Extract the task language instruction from context or RoboCasaGymEnv obs."""
    ctx_instr = context.get("instruction")
    if ctx_instr:
        return str(ctx_instr)
    raw = env_obs.get("annotation.human.task_description")
    if raw is None:
        return ""
    if isinstance(raw, (list, tuple, np.ndarray)):
        arr = np.asarray(raw, dtype=object)
        if env_id is not None and arr.ndim >= 1 and env_id < arr.shape[0]:
            val = arr[env_id]
        else:
            val = arr.reshape(-1)[0]
        while isinstance(val, (list, tuple, np.ndarray)):
            val = np.asarray(val, dtype=object).reshape(-1)[0]
        return str(val)
    return str(raw)


class RoboCasa365Adapter(BaseBenchmarkAdapter):
    """RoboCasa365 obs/action adapter for Panda-Omron mobile manipulation."""

    # Capability declarations consumed by orchestrator M×N matching.
    # Both GR00T-N1.6 and pi0.5 configs set action_encoding="panda_omron_12d",
    # resolving to IdentityDecoder so the 12-D chunk reaches action_from_canonical
    # untouched.
    action_space: str = "panda_omron_12d"
    default_fps: int = ROBOCASA365_DEFAULT_CONTROL_HZ
    cameras: tuple = ("left", "right", "wrist")

    def __init__(
        self,
        task_name: str = "",
        split: str = "pretrain",
        control_hz: int = ROBOCASA365_DEFAULT_CONTROL_HZ,
        env_id: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        self.task_name = str(task_name or "")
        self.split = str(split or "pretrain")
        self.control_hz = int(control_hz)
        self.env_id = env_id

    def obs_to_canonical(self, env_obs: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Convert one RoboCasa365 observation into the Canonical Observation dict."""
        env_id = context.get("env_id", self.env_id)
        if env_id is not None:
            env_id = int(env_id)

        left = _extract_image(
            env_obs,
            "video.robot0_agentview_left",
            "robot0_agentview_left_image",
            env_id,
        )
        right = _extract_image(
            env_obs,
            "video.robot0_agentview_right",
            "robot0_agentview_right_image",
            env_id,
        )
        wrist = _extract_image(
            env_obs,
            "video.robot0_eye_in_hand",
            "robot0_eye_in_hand_image",
            env_id,
        )

        eef_pos = _extract_state_vector(
            env_obs,
            "state.end_effector_position_relative",
            "robot0_base_to_eef_pos",
            3,
            env_id,
        )
        eef_rot = _extract_state_vector(
            env_obs,
            "state.end_effector_rotation_relative",
            "robot0_base_to_eef_quat",
            4,
            env_id,
        )
        gripper_qpos = _extract_state_vector(
            env_obs,
            "state.gripper_qpos",
            "robot0_gripper_qpos",
            2,
            env_id,
        )
        base_pos = _extract_state_vector(
            env_obs,
            "state.base_position",
            "robot0_base_pos",
            3,
            env_id,
        )
        base_rot = _extract_state_vector(
            env_obs,
            "state.base_rotation",
            "robot0_base_quat",
            4,
            env_id,
        )

        instruction = _extract_instruction(env_obs, context, env_id)
        task_name = str(context.get("task_name") or self.task_name)

        return {
            "instruction": instruction,
            "images": {
                "primary": left,
                "left": left,
                "right": right,
                "wrist": wrist,
            },
            "state": {
                "end_effector_position_relative": eef_pos.tolist(),
                "end_effector_rotation_relative": eef_rot.tolist(),
                "gripper_qpos": gripper_qpos.tolist(),
                "base_position": base_pos.tolist(),
                "base_rotation": base_rot.tolist(),
            },
            "state_raw": {
                "end_effector_position_relative": eef_pos,
                "end_effector_rotation_relative": eef_rot,
                "gripper_qpos": gripper_qpos,
                "base_position": base_pos,
                "base_rotation": base_rot,
            },
            "meta": {
                "benchmark": "robocasa365",
                "task_name": task_name,
                "task_split": ROBOCASA365_TASK_TO_SPLIT.get(task_name, "custom"),
                "env_split": self.split,
                "episode_id": str(context.get("episode_id", "")),
                "step": int(context.get("episode_step", 0)),
            },
        }

    def action_from_canonical(
        self,
        canonical_action: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, np.ndarray]:
        """Convert a canonical 12-D action into the RoboCasaGymEnv action dictionary."""
        actions = canonical_action.get("actions", canonical_action)
        return convert_action_12d_to_dict(actions)

    def get_eval_context(self) -> Dict[str, Any]:
        """Return benchmark metadata for RoboCasa365."""
        horizon = (
            get_robocasa365_horizon(self.task_name, fallback_to_pkg=True)
            if self.task_name
            else 0
        )
        return {
            "benchmark": "robocasa365",
            "task_name": self.task_name,
            "split": self.split,
            "control_hz": self.control_hz,
            "max_steps": horizon,
            "action_space": self.action_space,
            "action_dim": ROBOCASA365_ACTION_DIM,
            "state_dim": ROBOCASA365_STATE_DIM,
        }

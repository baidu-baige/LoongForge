# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Stop an action-chunk rollout using windowed motion, pixel diff, and lag checks."""

from collections import deque

import numpy as np

from loongforge.embodied.agent.core.types import Obs
from loongforge.embodied.agent.vla.obs_adapter import ARMS, joint_state

# Window-level peak-to-peak tolerances across `still_chunks` consecutive chunks.
DEFAULT_JOINT_MOTION_RAD = 0.025
DEFAULT_GRIPPER_MOTION = 0.025
DEFAULT_GRIPPER_STEADY_NET = 0.010
DEFAULT_GRIPPER_DIRECTION_CONSISTENCY = 0.85
DEFAULT_STILL_CHUNKS = 5
DEFAULT_WARMUP_CHUNKS = 2
DEFAULT_PIXEL_DIFF_THRESHOLD = 3.0
DEFAULT_PIXEL_STRIDE = 8
DEFAULT_LAG_STEPS = 3
TRACKING_LAG_STEP_MULTIPLIER = 2


def _extract_frame_thumbs(obs: Obs, stride: int = DEFAULT_PIXEL_STRIDE) -> dict[str, np.ndarray]:
    """Return zero-mean downsampled float32 grayscale thumbnails for pixel-diff gating."""
    thumbs: dict[str, np.ndarray] = {}
    for name, frame in (obs.cameras or {}).items():
        rgb = getattr(frame, "rgb", None)
        if rgb is None:
            continue
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim == 3:
            gray = arr[::stride, ::stride].mean(axis=-1)
        elif arr.ndim == 2:
            gray = arr[::stride, ::stride]
        else:
            continue
        if gray.size == 0:
            continue
        # Subtract spatial mean so uniform lighting/exposure drift does not fake scene motion.
        thumbs[name] = gray - float(gray.mean())
    return thumbs


def _max_camera_pixel_mad(
    start_thumbs: dict[str, np.ndarray], end_thumbs: dict[str, np.ndarray]
) -> float:
    """Compute maximum mean absolute pixel difference across shared camera views."""
    best = 0.0
    for name, a in start_thumbs.items():
        b = end_thumbs.get(name)
        if b is None or a.shape != b.shape:
            continue
        mad = float(np.mean(np.abs(b - a)))
        if mad > best:
            best = mad
    return best


class Sys1Monitor:
    """Track progress within a skill using windowed motion, pixel-diff, and lag gating.

    Combines:
    - Startup warmup (`warmup_chunks`) to avoid interrupting initial VLA engagement;
    - Sliding-window peak-to-peak joint & gripper displacement across `still_chunks` chunks
      (distinguishes slow steady grasps from micro-jitter stalls in place);
    - Zero-mean RGB pixel-diff veto (`pixel_diff_threshold`) so visible scene changes
      (e.g. rolling/sliding objects) do not trigger false `no_progress` stops;
    - Per-step joint tracking lag detection (`contact_stall`).
    """

    def __init__(
        self,
        arm_step_rad: float,
        *,
        joint_motion_rad: float = DEFAULT_JOINT_MOTION_RAD,
        gripper_motion: float = DEFAULT_GRIPPER_MOTION,
        gripper_steady_net: float = DEFAULT_GRIPPER_STEADY_NET,
        gripper_direction_consistency: float = DEFAULT_GRIPPER_DIRECTION_CONSISTENCY,
        still_chunks: int = DEFAULT_STILL_CHUNKS,
        warmup_chunks: int = DEFAULT_WARMUP_CHUNKS,
        pixel_diff_threshold: float = DEFAULT_PIXEL_DIFF_THRESHOLD,
        lag_steps: int = DEFAULT_LAG_STEPS,
    ) -> None:
        if not (arm_step_rad > 0 and joint_motion_rad >= 0 and gripper_motion >= 0 and gripper_steady_net >= 0):
            raise ValueError("Invalid motion tolerances")
        if not (0.0 < gripper_direction_consistency <= 1.0):
            raise ValueError("gripper_direction_consistency must be in (0, 1]")
        if still_chunks < 1 or lag_steps < 1 or warmup_chunks < 0 or pixel_diff_threshold < 0:
            raise ValueError("Monitor windows and thresholds must be valid")
        self.joint_motion_rad = joint_motion_rad
        self.gripper_motion = gripper_motion
        self.gripper_steady_net = gripper_steady_net
        self.gripper_direction_consistency = gripper_direction_consistency
        self.still_chunks = still_chunks
        self.warmup_chunks = warmup_chunks
        self.pixel_diff_threshold = pixel_diff_threshold
        self.lag_steps = lag_steps
        self.tracking_lag_rad = TRACKING_LAG_STEP_MULTIPLIER * arm_step_rad
        self._lagging = {arm: 0 for arm in ARMS}
        self._chunks_completed = 0
        # Keep `still_chunks + 1` chunk-boundary snapshots: [start of chunk t-W+1, ..., end of chunk t].
        self._history: deque[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = deque(
            maxlen=still_chunks + 1
        )
        self._last_obs: Obs | None = None

    @staticmethod
    def budget_outcome(obs: Obs, executed_steps: int, max_steps: int) -> str | None:
        if obs.success or obs.remaining_steps == 0 or obs.done:
            return "env_done"
        if executed_steps >= max_steps:
            return "chunk_budget"
        return None

    def _snapshot(self, obs: Obs) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        joints, grippers = joint_state(obs)
        thumbs = _extract_frame_thumbs(obs) if self.pixel_diff_threshold > 0 else {}
        return joints.copy(), grippers.copy(), thumbs

    def begin_chunk(self, obs: Obs) -> None:
        self._last_obs = obs
        if not self._history:
            self._history.append(self._snapshot(obs))

    def after_step(self, obs: Obs, command: dict[str, list[float]]) -> str | None:
        self._last_obs = obs
        joints, _ = joint_state(obs)
        for arm, angles in zip(ARMS, joints):
            lag = abs(angles - command[f"{arm}_arm_joint_state"]).max()
            self._lagging[arm] = self._lagging[arm] + 1 if lag > self.tracking_lag_rad else 0
        if max(self._lagging.values()) >= self.lag_steps:
            return "contact_stall"
        return None

    def end_chunk(self, obs: Obs | None = None) -> str | None:
        final_obs = obs if obs is not None else self._last_obs
        if final_obs is not None:
            self._history.append(self._snapshot(final_obs))
        self._chunks_completed += 1
        if self._chunks_completed < self.warmup_chunks + self.still_chunks:
            return None
        if len(self._history) < self.still_chunks + 1:
            return None

        joints_stack = np.stack([snap[0] for snap in self._history], axis=0)
        grippers_stack = np.stack([snap[1] for snap in self._history], axis=0)
        joint_ptp = float(np.max(joints_stack.max(axis=0) - joints_stack.min(axis=0)))
        gripper_ptp = float(np.max(grippers_stack.max(axis=0) - grippers_stack.min(axis=0)))
        if joint_ptp > self.joint_motion_rad or gripper_ptp > self.gripper_motion:
            return None

        # Allow slow, steady unidirectional gripper closing/opening while still catching
        # back-and-forth micro-jitter (low net/path ratio) and full stillness.
        if self.gripper_steady_net > 0 and grippers_stack.shape[0] >= 2:
            deltas = np.diff(grippers_stack, axis=0)
            net = np.abs(grippers_stack[-1] - grippers_stack[0])
            path = np.sum(np.abs(deltas), axis=0)
            for arm_net, arm_path in zip(net, path):
                if arm_path > 0.0 and float(arm_net) >= self.gripper_steady_net:
                    if float(arm_net / arm_path) >= self.gripper_direction_consistency:
                        return None

        if self.pixel_diff_threshold > 0:
            pixel_mad = _max_camera_pixel_mad(self._history[0][2], self._history[-1][2])
            if pixel_mad > self.pixel_diff_threshold:
                return None

        return "no_progress"

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Stop an action-chunk rollout using measured motion and remaining steps."""

from loongforge.embodied.agent.core.types import Obs
from loongforge.embodied.agent.vla.obs_adapter import ARMS, joint_state

# Use separate tolerances for radians and normalized gripper opening.
DEFAULT_JOINT_MOTION_RAD = 0.005
DEFAULT_GRIPPER_MOTION = 0.001
DEFAULT_STILL_CHUNKS = 3
DEFAULT_LAG_STEPS = 3
TRACKING_LAG_STEP_MULTIPLIER = 2


class Sys1Monitor:
    """Track progress within a skill. Create a new monitor for each skill call."""

    def __init__(
        self,
        arm_step_rad: float,
        *,
        joint_motion_rad: float = DEFAULT_JOINT_MOTION_RAD,
        gripper_motion: float = DEFAULT_GRIPPER_MOTION,
        still_chunks: int = DEFAULT_STILL_CHUNKS,
        lag_steps: int = DEFAULT_LAG_STEPS,
    ) -> None:
        if not (arm_step_rad > 0 and joint_motion_rad >= 0 and gripper_motion >= 0):
            raise ValueError("Invalid motion tolerances")
        if still_chunks < 1 or lag_steps < 1:
            raise ValueError("Monitor windows must be positive")
        self.joint_motion_rad = joint_motion_rad
        self.gripper_motion = gripper_motion
        self.still_chunks = still_chunks
        self.lag_steps = lag_steps
        self.tracking_lag_rad = TRACKING_LAG_STEP_MULTIPLIER * arm_step_rad
        self._lagging = {arm: 0 for arm in ARMS}
        self._still = 0

    @staticmethod
    def budget_outcome(obs: Obs, executed_steps: int, max_steps: int) -> str | None:
        if obs.success or obs.remaining_steps == 0 or obs.done:
            return "env_done"
        if executed_steps >= max_steps:
            return "chunk_budget"
        return None

    def begin_chunk(self, obs: Obs) -> None:
        self._chunk_joints, self._chunk_grippers = joint_state(obs)
        self._chunk_moved = False

    def after_step(self, obs: Obs, command: dict[str, list[float]]) -> str | None:
        joints, grippers = joint_state(obs)
        self._chunk_moved |= bool(
            (abs(joints - self._chunk_joints) > self.joint_motion_rad).any()
            or (abs(grippers - self._chunk_grippers) > self.gripper_motion).any()
        )
        for arm, angles in zip(ARMS, joints):
            lag = abs(angles - command[f"{arm}_arm_joint_state"]).max()
            self._lagging[arm] = self._lagging[arm] + 1 if lag > self.tracking_lag_rad else 0
        if max(self._lagging.values()) >= self.lag_steps:
            return "contact_stall"
        return None

    def end_chunk(self) -> str | None:
        self._still = 0 if self._chunk_moved else self._still + 1
        return "no_progress" if self._still >= self.still_chunks else None

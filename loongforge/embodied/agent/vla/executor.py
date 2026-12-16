# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Execute fresh VLA chunks within the skill and environment step budgets."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from loongforge.embodied.agent.core.embodiment import JointStepEmbodiment
from loongforge.embodied.agent.core.types import Obs
from loongforge.embodied.agent.vla.client import VLAPolicyClient, VLAPolicyError
from loongforge.embodied.agent.vla.monitor import Sys1Monitor
from loongforge.embodied.agent.vla.obs_adapter import action_to_step

DEFAULT_REPLAN_EVERY = 8

_MESSAGES = {
    "chunk_budget": "Reached the requested VLA step limit.",
    "no_progress": "Measured joint and gripper motion stayed below tolerance across consecutive chunks.",
    "contact_stall": "An arm sustained joint tracking lag above the contact threshold.",
}


@dataclass
class VLAResult:
    outcome: str
    policy: str
    instruction: str
    executed_steps: int
    rpc_calls: int
    steps_left: int
    task_success: bool
    gripper_state: dict[str, float]
    eef_displacement_mm: dict[str, float]
    message: str

    @classmethod
    def from_observations(
        cls, outcome: str, policy: str, instruction: str, initial: Obs, final: Obs, rpc_calls: int, message: str
    ) -> "VLAResult":
        return cls(
            outcome, policy, instruction, final.steps - initial.steps, rpc_calls,
            final.remaining_steps, final.success,
            {
                arm: float(state.gripper_open if state.gripper_open is not None else state.gripper_gap)
                for arm, state in final.arms.items()
            },
            {
                arm: float(np.linalg.norm(state.eef_pos - initial.arms[arm].eef_pos) * 1000)
                for arm, state in final.arms.items() if arm in initial.arms
            },
            message,
        )


class VLASkillExecutor:
    """Run one skill, retaining the latest observation even after a policy error."""

    def __init__(
        self, embodiment: JointStepEmbodiment, *, replan_every: int = DEFAULT_REPLAN_EVERY
    ) -> None:
        if replan_every < 1:
            raise ValueError("replan_every must be positive")
        self.embodiment = embodiment
        self.replan_every = replan_every

    def run(
        self,
        client: VLAPolicyClient,
        obs: Obs,
        instruction: str,
        max_steps: int,
        *,
        episode_id: str,
        policy: str | None = None,
        monitor: Sys1Monitor | None = None,
        depth: bool = False,
        on_chunk: Callable[[int, str], None] | None = None,
    ) -> tuple[VLAResult, Obs]:
        """Return the skill result and latest observation, with depth when requested."""
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if monitor is None:
            monitor = Sys1Monitor(self.embodiment.arm_step_rad)
        initial = obs
        rpc_calls = 0
        message = ""
        outcome = monitor.budget_outcome(obs, 0, max_steps)
        try:
            while outcome is None:
                if on_chunk is not None:
                    on_chunk(rpc_calls, instruction)
                rpc_calls += 1
                chunk = client.predict(obs, instruction, episode_id)
                monitor.begin_chunk(obs)
                count = min(self.replan_every, max_steps - (obs.steps - initial.steps), obs.remaining_steps)
                for action in chunk[:count]:
                    command = action_to_step(action)
                    previous_steps = obs.steps
                    obs = self.embodiment.step_joints(command)
                    outcome = monitor.budget_outcome(obs, obs.steps - initial.steps, max_steps)
                    if obs.steps == previous_steps + 1:
                        applied = np.concatenate(tuple(command.values())).astype(np.float32)
                        client.note_env_action(applied)
                    elif outcome != "env_done":
                        raise RuntimeError("A joint step must advance the environment by one native action")
                    if outcome is None:
                        outcome = monitor.after_step(obs, command)
                    if outcome is not None:
                        break
                if outcome is None:
                    outcome = monitor.end_chunk(obs)
        except VLAPolicyError as exc:
            if outcome != "env_done":
                outcome, message = "policy_error", str(exc)
        if depth and obs.steps > initial.steps:
            obs = self.embodiment.observe(depth=True)
        if outcome == "env_done":
            message = "The task succeeded." if obs.success else "The environment ended before task success."
        return VLAResult.from_observations(
            outcome, policy or client.model_type, instruction, initial, obs, rpc_calls,
            message or _MESSAGES[outcome],
        ), obs

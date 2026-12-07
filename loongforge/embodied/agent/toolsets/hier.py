# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Bimanual pose tools with optional delegation to a named VLA policy."""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Optional
from uuid import uuid4

from loongforge.embodied.agent.core.embodiment import JointStepEmbodiment
from loongforge.embodied.agent.core.tool import tool
from loongforge.embodied.agent.core.types import Obs, ToolResult
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset
from loongforge.embodied.agent.vla import VLAPolicyClient, VLAPolicyError, VLAResult, VLASkillExecutor
from loongforge.embodied.agent.vla.executor import DEFAULT_REPLAN_EVERY


class HierBimanualToolset(BimanualPoseToolset):
    """Expose all bimanual pose tools and delegate bounded joint skills to Sys1."""

    def __init__(
        self,
        embodiment: JointStepEmbodiment,
        obs: Obs,
        *,
        vla_policies: Mapping[str, VLAPolicyClient] | VLAPolicyClient,
        replan_every: int = DEFAULT_REPLAN_EVERY,
        enable_depth: bool = False,
        task_name: Optional[str] = None,
    ) -> None:
        super().__init__(embodiment, obs, enable_depth=enable_depth, task_name=task_name)
        self._policies = (
            dict(vla_policies) if isinstance(vla_policies, Mapping)
            else {vla_policies.model_type: vla_policies}
        )
        if not self._policies:
            raise ValueError("Configure at least one VLA policy")
        self._default_policy = next(iter(self._policies))
        self._episode_id = uuid4().hex
        self._executor = VLASkillExecutor(embodiment, replan_every=replan_every)

    def system_prompt(self) -> str:
        names = ", ".join(self._policies)
        return (
            super().system_prompt()
            + f"\n\nUse `vla_act` to delegate a concrete visual manipulation instruction for a bounded number "
            f"of native steps. Available policies are {names}. The default is {self._default_policy}. "
            "Inspect the reported outcome and fresh frames before continuing. If the policy fails or stalls, "
            "use `move_eef` to recover when appropriate."
        )

    @tool(advances=True)
    def vla_act(self, instruction: str, max_steps: int = 80, policy: Optional[str] = None) -> ToolResult:
        """Run a visual manipulation instruction using a named VLA policy and a native step budget.

        Args:
            instruction: Concrete visual manipulation goal for the policy.
            max_steps: Maximum number of native environment steps to execute.
            policy: Configured policy name. Omit to use the default policy.
        """
        instruction = instruction.strip()
        if not instruction or max_steps < 1:
            return ToolResult({"error": "Provide a nonempty instruction and positive max_steps"})
        name = self._default_policy if policy is None else policy
        try:
            if name not in self._policies:
                raise VLAPolicyError(f"Unknown policy {name!r}. Available policies: {', '.join(self._policies)}")
            result, self.obs = self._executor.run(
                self._policies[name], self.obs, instruction, max_steps,
                episode_id=self._episode_id, policy=name, depth=self.enable_depth,
            )
        except VLAPolicyError as exc:
            result = VLAResult.from_observations("policy_error", name, instruction, self.obs, self.obs, 0, str(exc))
        self._pending_arrival_text = f"Previous vla_act outcome: {result.outcome}. {result.message}"
        return ToolResult(asdict(result))

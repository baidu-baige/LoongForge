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
        self._method_prompt = ""
        self._methods: dict[str, dict] = {}

    def set_methods(self, methods: list[dict]) -> list[str]:
        from loongforge.embodied.agent.rsi.methods import render_prompt

        self._method_prompt, ids = render_prompt(methods)
        self._methods = {method["id"]: method for method in methods if method["id"] in ids}
        return ids

    def system_prompt(self) -> str:
        names = ", ".join(self._policies)
        method_guidance = ""
        if self._methods:
            method_guidance = (
                self._method_prompt
                + "When a shown method covers the segment you delegate, pass its full ID as `method_id` and pick "
                "one observable subgoal from the current frames; omit `method_id` when none applies. Check the "
                "returned outcome and fresh frames before continuing. A method's source evidence does not certify "
                "the configured VLA."
            )
        return (
            super().system_prompt()
            + "\n\n## HIERARCHICAL VLA DELEGATION (`vla_act` vs `move_eef`)\n\n"
            f"- Available VLA policies: {names} (default: {self._default_policy}).\n"
            "- **Verbatim task pass-through**: By default, omit `instruction` (or pass the original task "
            "instruction verbatim) when calling `vla_act` on standard manipulation tasks so the VLA "
            "receives its exact in-distribution training prompt. Avoid long paraphrased essays. Only supply "
            "a short, concrete custom `instruction` when visual reasoning, memory, or disambiguating a "
            "specific target is required.\n"
            "- **Keep delegating while progressing**: Multi-step manipulation tasks typically require "
            "multiple consecutive `vla_act` chunks (e.g. `max_steps=120` to `200`). When `vla_act` returns "
            "`chunk_budget` (ran without stalling) and the fresh frames show the robot moving toward the "
            "right target or advancing the task, call `vla_act` again to continue rather than abandoning "
            "the VLA for `move_eef`.\n"
            "- **When to use `move_eef`**: Switch to `move_eef` when (1) the task requires explicit "
            "reasoning, memory, or open-vocabulary object selection and `vla_act` moves toward the wrong "
            "object, (2) `vla_act` returns `no_progress`, `contact_stall`, or `policy_error`, or (3) you "
            "need a brief arm retraction / clearance adjustment before resuming `vla_act`."
            + method_guidance
        )

    @tool(advances=True)
    def vla_act(
        self,
        instruction: Optional[str] = None,
        max_steps: int = 120,
        policy: Optional[str] = None,
        method_id: Optional[str] = None,
    ) -> ToolResult:
        """Run a visual manipulation skill using a named VLA policy and a native step budget.

        Args:
            instruction: Optional visual manipulation instruction. Omit to pass the verbatim
                episode task instruction to the VLA policy (recommended for standard tasks).
            max_steps: Maximum number of native environment steps to execute (default 120).
            policy: Configured policy name. Omit to use the default policy.
            method_id: Full ID of a method shown for this episode that covers this segment. Omit when none applies.
        """
        method = self._methods.get(method_id) if method_id is not None else None
        if method_id is not None and method is None:
            return ToolResult({"error": "Method ID was not provided for this episode"})
        if method is not None and not 1 <= max_steps <= 200:
            return ToolResult({"error": "Method delegation requires max_steps between 1 and 200"})
        resolved_instruction = (instruction or "").strip() or (self.obs.instruction or "").strip()
        if not resolved_instruction or max_steps < 1:
            return ToolResult({"error": "Provide a nonempty instruction and positive max_steps"})
        name = self._default_policy if policy is None else policy
        try:
            if name not in self._policies:
                raise VLAPolicyError(f"Unknown policy {name!r}. Available policies: {', '.join(self._policies)}")
            result, self.obs = self._executor.run(
                self._policies[name], self.obs, resolved_instruction, max_steps,
                episode_id=self._episode_id, policy=name, depth=self.enable_depth,
            )
        except VLAPolicyError as exc:
            result = VLAResult.from_observations(
                "policy_error", name, resolved_instruction, self.obs, self.obs, 0, str(exc),
            )
        if result.outcome == "chunk_budget":
            disp = ", ".join(f"{arm}={mm:.0f}mm" for arm, mm in result.eef_displacement_mm.items())
            self._pending_arrival_text = (
                f"Previous vla_act outcome: chunk_budget (executed {result.executed_steps} steps without "
                f"stalling; EEF displacement: {disp}). Inspect the fresh frames: if the VLA is progressing "
                "toward the right target, call vla_act again to continue; if it is targeting the wrong "
                "object or not progressing, switch to move_eef."
            )
        elif result.outcome in ("no_progress", "contact_stall"):
            self._pending_arrival_text = (
                f"Previous vla_act outcome: {result.outcome} after {result.executed_steps} steps. "
                f"{result.message} Use move_eef to recover/reposition or try a different instruction."
            )
        else:
            self._pending_arrival_text = f"Previous vla_act outcome: {result.outcome}. {result.message}"
        data = asdict(result)
        if method is not None:
            data["method_id"] = method_id
            self._pending_arrival_text += (
                f" Method check ({method['name']}): {method['failure_recovery'][:300]}"
            )
        return ToolResult(data)

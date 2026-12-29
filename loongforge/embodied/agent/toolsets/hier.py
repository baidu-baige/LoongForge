# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Bimanual pose tools with optional delegation to a named VLA policy."""

from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Optional
from uuid import uuid4

from loongforge.embodied.agent.core.embodiment import JointStepEmbodiment
from loongforge.embodied.agent.core.segmenter import SegmenterClient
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
        segmenter: Optional[SegmenterClient] = None,
        free_routing: bool = False,
    ) -> None:
        super().__init__(embodiment, obs, enable_depth=enable_depth, task_name=task_name, segmenter=segmenter, max_consecutive_empty_locate=2)
        self._policies = (
            dict(vla_policies) if isinstance(vla_policies, Mapping)
            else {vla_policies.model_type: vla_policies}
        )
        if not self._policies:
            raise ValueError("Configure at least one VLA policy")
        self._default_policy = next(iter(self._policies))
        self._episode_id = uuid4().hex
        self._executor = VLASkillExecutor(embodiment, replan_every=replan_every)
        self._on_chunk: Optional[Callable[[int, str], None]] = None
        self.free_routing = bool(free_routing)

    @property
    def vla_policies(self) -> dict[str, VLAPolicyClient]:
        """Read-only view of mounted VLA policy clients."""
        return dict(self._policies)

    def set_chunk_callback(self, callback: Optional[Callable[[int, str], None]]) -> None:
        """Register an optional hook invoked before each VLA RPC chunk."""
        self._on_chunk = callback

    def system_prompt(self) -> str:
        names = ", ".join(self._policies)
        if self.free_routing:
            turn0_rule = (
                "- **Turn-0 routing (`vla_act` vs `move_eef`)**: By default, start with `vla_act` so "
                "the trained VLA handles low-level contact and grasping (or run a short exploratory "
                "`vla_act(max_steps=80)` probe when uncertain); follow any turn-0 routing guidance in "
                "the initial observation when direct geometric execution (`locate` + `move_eef`) is "
                "selected instead of `vla_act`.\n"
            )
            fallback_scope = "(never when this episode is routed to direct geometric execution)"
            locate_skip_reason = (
                "when routed to direct `move_eef`, for explicit target selection, "
                "or recovery after `vla_act` stalls"
            )
            locate_example = '"cup", "blue block"'
        else:
            turn0_rule = (
                "- **When to skip `vla_act` and start directly with `move_eef`**: For standard grasping, "
                "stacking, sorting, packing, pouring, folding, or tube/object placement, start with "
                "`vla_act` first so the trained VLA handles low-level contact and grasping; only skip "
                "`vla_act` at turn 0 when the task clearly cannot be solved by reactive VLA prompts alone: "
                "(a) tool-mediated pushing or alignment under fragile constraints (e.g. pushing objects "
                "without lifting them), or (b) explicit memory, occlusion tracking, spatial swaps, or "
                "symbolic/math target selection.\n"
            )
            fallback_scope = "(never on memory, symbolic, or tool-push tasks)"
            locate_skip_reason = (
                "when skipping `vla_act`, for explicit language, memory, or math target selection, "
                "or recovery after `vla_act` stalls"
            )
            locate_example = '"shovel", "blue block"'

        prompt = (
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
            + turn0_rule
            + "- **When to switch between `vla_act` and `move_eef`**: Switch to `move_eef` when (1) "
            "two consecutive `vla_act` chunks move toward the wrong object, make no clear task "
            "progress, or leave the object poorly grasped—do not chain repeated large `vla_act` chunks "
            "that exhaust the step budget, (2) `vla_act` returns `no_progress`, `contact_stall`, or "
            "`policy_error`, or (3) you need a brief arm retraction / clearance adjustment before "
            "resuming `vla_act`. Conversely, if `move_eef` repeatedly returns `partial_arrival` or "
            f"`refused` without progress on a standard manipulation step {fallback_scope}, lift to a "
            "safe clearance height, adjust wrist orientation in smaller increments, or delegate back "
            "to `vla_act`."
        )

        if self.segmenter is not None:
            prompt += (
                "\n- **`locate` is ONLY for `move_eef`, never for `vla_act` or scene inspection**: "
                "`vla_act` sees all RGB cameras directly and does not use `locate` coordinates. "
                "Never call `locate` before or between `vla_act` chunks, and never call `locate` "
                "just to check whether objects are present (inspect the camera images directly). "
                "As long as `vla_act` is progressing on standard grasping, stacking, folding, "
                "pouring, sorting, or throwing, keep calling `vla_act` without `locate`.\n"
                "- **Bounded `locate` before `move_eef`**: Only call `locate` once you have decided "
                f"to execute a direct `move_eef` ({locate_skip_reason}). Query a "
                f"short 1-3 word noun (e.g. {locate_example}), retry at most once if `found` "
                "is empty, and immediately execute your action—never chain 3+ `locate` calls in a row."
            )
        return prompt

    @tool(advances=True)
    def vla_act(
        self,
        instruction: Optional[str] = None,
        max_steps: int = 120,
        policy: Optional[str] = None,
    ) -> ToolResult:
        """Run a visual manipulation skill using a named VLA policy and a native step budget.

        Args:
            instruction: Optional visual manipulation instruction. Omit to pass the verbatim
                episode task instruction to the VLA policy (recommended for standard tasks).
            max_steps: Maximum number of native environment steps to execute (default 120).
            policy: Configured policy name. Omit to use the default policy.
        """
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
                on_chunk=self._on_chunk,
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
        return ToolResult(asdict(result))

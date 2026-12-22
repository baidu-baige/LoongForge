# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Tool-calling loop: the model calls tools; motions are followed by fresh camera frames."""

from __future__ import annotations

import json
import time
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, TYPE_CHECKING

from loongforge.embodied.agent.core.embodiment import Embodiment
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.toolkit import Toolkit
from loongforge.embodied.agent.core.types import EpisodeResult, EpisodeSpec, Obs
from loongforge.embodied.agent.planners.llm import LLMClient, LLMError, for_transcript, image_part, text_part
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset
from loongforge.embodied.agent.toolsets.pose import PoseToolset, pose_summary

if TYPE_CHECKING:
    from loongforge.embodied.agent.rsi.knowledge import KnowledgeLibrary
    from loongforge.embodied.agent.vla import VLAPolicyClient


NO_TOOL_REMINDER = "Call a tool to continue."


def _merge_parallel_move_eef(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fold disjoint parallel ``move_eef`` calls into a single synchronized bimanual call."""
    if len(tool_calls) < 2:
        return tool_calls
    merged: Dict[str, Any] = {}
    notes: List[str] = []
    for call in tool_calls:
        if call.get("name") != "move_eef":
            return tool_calls
        try:
            args = json.loads(call.get("arguments") or "")
        except (TypeError, json.JSONDecodeError):
            return tool_calls
        targets = args.get("targets") if isinstance(args, dict) else None
        if not isinstance(targets, dict) or not targets:
            return tool_calls
        for label, value in targets.items():
            if str(label) in merged:
                return tool_calls
            merged[str(label)] = value
        note = args.get("note")
        if isinstance(note, str) and note.strip():
            notes.append(note.strip())
    return [
        {
            "id": str(tool_calls[0].get("id") or "bimanual-call"),
            "name": "move_eef",
            "arguments": json.dumps({"targets": merged, "note": " | ".join(notes) or "Synchronized bimanual motion."}),
        }
    ]


class ToolCallPlanner:
    """Run an episode with the absolute pose toolset.

    Every motion consumes a turn and is followed by a user message with the
    new frames; the client's image window bounds how many frame sets stay in
    the request. The episode ends on ``finish``, task success, the step
    budget, ``max_turns`` turns with motion, or twice that many LLM calls.
    """

    mode = "pose"

    def __init__(
        self,
        llm: LLMClient,
        max_turns: int = 100,
        *,
        vla_policies: Optional[Mapping[str, VLAPolicyClient] | VLAPolicyClient] = None,
        toolset_factory: Optional[Callable[..., Any]] = None,
        knowledge_library: Optional[KnowledgeLibrary] = None,
        knowledge_top_k: int = 3,
        knowledge_recipe: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self.llm = llm
        self.max_turns = max_turns
        self.vla_policies = vla_policies
        self.toolset_factory = toolset_factory
        self.knowledge_library = knowledge_library
        self.knowledge_top_k = knowledge_top_k
        self.knowledge_recipe = knowledge_recipe
        if vla_policies is not None:
            self.mode = "hier"

    def run(self, embodiment: Embodiment, spec: EpisodeSpec, recorder: Recorder) -> EpisodeResult:
        """One episode."""
        started = time.time()
        embodiment.reset(spec)
        is_bimanual = len(getattr(embodiment, "arms", ())) > 1
        use_depth = bool(getattr(embodiment, "depth_enabled", not is_bimanual))
        initial_obs = embodiment.observe(depth=use_depth)
        factory = self.toolset_factory
        if self.vla_policies is not None:
            from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset

            if not is_bimanual:
                raise ValueError("Hier mode requires a bimanual embodiment")
            factory = partial(factory or HierBimanualToolset, vla_policies=self.vla_policies)
        if factory is not None or is_bimanual:
            toolset: Any = (factory or BimanualPoseToolset)(
                embodiment, initial_obs, enable_depth=use_depth, task_name=str(spec.task)
            )
        else:
            toolset = PoseToolset(embodiment, initial_obs)
        knowledge_ids = []
        knowledge_used: set[str] = set()
        if self.vla_policies is not None and self.knowledge_library is not None:
            task = str(spec.task)
            recipe = self.knowledge_recipe(task) if self.knowledge_recipe else None
            entries = self.knowledge_library.retrieve(
                f"{task}\n{initial_obs.instruction or ''}\n{recipe or ''}", task, [spec.init_idx], self.knowledge_top_k,
            )
            knowledge_ids = toolset.set_knowledge(entries)
        toolkit = Toolkit(toolset.tools(), recorder)
        advancing = {item.name for item in toolkit.list_tools() if item.advances}
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": toolset.system_prompt()},
            self._frames_message(toolset, toolset.obs, recorder, "Initial observation."),
        ]
        for message in messages:
            recorder.transcript(for_transcript(message))
        end_reason, error = "max_turns", None
        total_turns = motion_turns = 0

        while motion_turns < self.max_turns and total_turns < self.max_turns * 2:
            total_turns += 1
            try:
                reply = self.llm.chat(messages, toolkit.openai_tools())
            except LLMError as exc:
                end_reason, error = "llm_error", str(exc)
                break
            raw_calls = _merge_parallel_move_eef(reply["tool_calls"]) if reply["tool_calls"] else []
            assistant: Dict[str, Any] = {"role": "assistant", "content": reply["content"] or None}
            if reply.get("reasoning_content"):
                assistant["reasoning_content"] = reply["reasoning_content"]
            if raw_calls:
                assistant["tool_calls"] = [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                    for c in raw_calls
                ]
            messages.append(assistant)
            recorder.transcript({**assistant, "reasoning": reply["reasoning"]})

            if not raw_calls:
                messages.append({"role": "user", "content": NO_TOOL_REMINDER})
                recorder.transcript(messages[-1])
                continue
            moved = False
            vla_feedback = False
            controller_budget = False
            for call in raw_calls:
                try:
                    arguments = json.loads(call["arguments"] or "{}")
                except json.JSONDecodeError as exc:
                    result_data = {"error": f"arguments are not JSON: {exc}"}
                else:
                    result_data = toolkit.execute(call["name"], arguments if isinstance(arguments, dict) else {}).data
                    if call["name"] in advancing:
                        outcome = result_data.get("outcome")
                        controller_budget = outcome in ("budget", "env_done")
                        if "error" not in result_data and outcome != "refused":
                            if call["name"] == "vla_act":
                                vla_feedback = True
                                executed = result_data.get("executed_steps", 0) > 0
                                moved |= executed
                                if executed and result_data.get("knowledge_id") in knowledge_ids:
                                    knowledge_used.add(result_data["knowledge_id"])
                            else:
                                moved = True
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result_data)})
                recorder.transcript(messages[-1])
                if (
                    controller_budget
                    or toolset.finished is not None
                    or toolset.obs.success
                    or toolset.obs.remaining_steps <= 0
                ):
                    break
            if moved:
                motion_turns += 1
            if vla_feedback:
                messages.append(self._frames_message(toolset, toolset.obs, recorder, "Frames after the motion."))
                recorder.transcript(for_transcript(messages[-1]))
            if toolset.obs.success:
                end_reason = "success"
                break
            if controller_budget:
                end_reason = "budget"
                break
            if toolset.finished is not None:
                end_reason = "finish"
                break
            if toolset.obs.remaining_steps <= 0:
                end_reason = "budget"
                break
            if moved and not vla_feedback:
                messages.append(self._frames_message(toolset, toolset.obs, recorder, "Frames after the motion."))
                recorder.transcript(for_transcript(messages[-1]))

        obs = toolset.obs
        score = obs.score if is_bimanual or obs.score > 0.0 else None
        return EpisodeResult(
            spec=spec,
            success=obs.success,
            end_reason=end_reason,
            steps=obs.steps,
            llm_turns=total_turns,
            prompt_tokens=self.llm.usage.prompt_tokens,
            completion_tokens=self.llm.usage.completion_tokens,
            seconds=time.time() - started,
            error=error,
            score=score,
            extra={
                "mode": self.mode,
                "model": self.llm.config.model,
                "tool_calls": toolkit.calls,
                "summary": toolset.finished,
                **(
                    {"knowledge_retrieved": knowledge_ids, "knowledge_used": sorted(knowledge_used)}
                    if self.knowledge_library is not None
                    else {}
                ),
            },
        )

    @staticmethod
    def _frames_message(toolset: Any, obs: Obs, recorder: Recorder, header: str) -> Dict[str, Any]:
        if hasattr(toolset, "format_state_text"):
            body = toolset.format_state_text(obs)
        else:
            summary = toolset.state_summary(obs) if hasattr(toolset, "state_summary") else pose_summary(obs)
            body = json.dumps(summary)
        parts = [text_part(f"{header}\n{body}")]
        for camera, frame in obs.cameras.items():
            height, width = frame.rgb.shape[:2]
            parts.append(text_part(f"[{camera}] {width}x{height}"))
            parts.append(image_part(frame.rgb, recorder.frame(camera, frame.rgb)))
        return {"role": "user", "content": parts}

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
from loongforge.embodied.agent.core.segmenter import SegmenterClient
from loongforge.embodied.agent.core.toolkit import Toolkit
from loongforge.embodied.agent.core.types import EpisodeResult, EpisodeSpec, Obs
from loongforge.embodied.agent.planners.llm import LLMClient, LLMError, for_transcript, image_part, text_part
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset, canonical_target_axis
from loongforge.embodied.agent.toolsets.pose import PoseToolset, pose_summary

if TYPE_CHECKING:
    from loongforge.embodied.agent.planners.triage import EpisodeTriagePolicy
    from loongforge.embodied.agent.vla import VLAPolicyClient


NO_TOOL_REMINDER = "Call a tool to continue."


_MERGEABLE_MOVE_EEF_KEYS = frozenset({"targets", "note"})


def _merge_parallel_move_eef(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fold disjoint parallel ``move_eef`` calls into a single synchronized bimanual call.

    Only merges when every call uses solely ``targets`` / ``note`` parameters (so grounding
    arguments like ``ground_arm`` / ``ground_query`` are never dropped) and no two calls
    address the same physical arm axis (whether absolute or relative delta).
    """
    if len(tool_calls) < 2:
        return tool_calls
    merged: Dict[str, Any] = {}
    seen_axes: set[tuple[str, str]] = set()
    notes: List[str] = []
    for call in tool_calls:
        if call.get("name") != "move_eef":
            return tool_calls
        try:
            args = json.loads(call.get("arguments") or "")
        except (TypeError, json.JSONDecodeError):
            return tool_calls
        if not isinstance(args, dict) or not set(args.keys()).issubset(_MERGEABLE_MOVE_EEF_KEYS):
            return tool_calls
        targets = args.get("targets")
        if not isinstance(targets, dict) or not targets:
            return tool_calls
        for label, value in targets.items():
            key = str(label)
            arm, phys_axis, _ = canonical_target_axis(key)
            axis_key = (arm, phys_axis)
            if key in merged or axis_key in seen_axes:
                return tool_calls
            merged[key] = value
            seen_axes.add(axis_key)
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
        segmenter: Optional[SegmenterClient] = None,
        episode_triage: Optional[EpisodeTriagePolicy] = None,
        free_routing: bool = False,
    ) -> None:
        self.llm = llm
        self.max_turns = max_turns
        self.vla_policies = vla_policies
        self.toolset_factory = toolset_factory
        self.segmenter = segmenter
        self.episode_triage = episode_triage
        self.free_routing = bool(free_routing or episode_triage is not None)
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
            hier_kwargs: Dict[str, Any] = {"vla_policies": self.vla_policies}
            if self.free_routing and factory is None:
                hier_kwargs["free_routing"] = True
            factory = partial(factory or HierBimanualToolset, **hier_kwargs)
        if factory is not None or is_bimanual:
            perception_options = {"segmenter": self.segmenter} if self.segmenter is not None else {}
            toolset: Any = (factory or BimanualPoseToolset)(
                embodiment, initial_obs, enable_depth=use_depth, task_name=str(spec.task), **perception_options
            )
        else:
            toolset = PoseToolset(embodiment, initial_obs)
        toolkit = Toolkit(toolset.tools(), recorder)
        advancing = {item.name for item in toolkit.list_tools() if item.advances}
        triage_decision = None
        active_tier: Optional[str] = None
        active_effort: Optional[str] = None
        if self.episode_triage is not None:
            policies_map = getattr(toolset, "vla_policies", None) or getattr(toolset, "_policies", None)
            triage_decision = self.episode_triage.run_triage(
                self.llm,
                toolset.obs,
                policies=policies_map,
            )
            active_tier = triage_decision.tier
            active_effort = triage_decision.reasoning_effort

        meta_payload: Dict[str, Any] = {
            "suite": spec.suite,
            "task": spec.task,
            "init_idx": spec.init_idx,
            "step_limit": initial_obs.step_limit,
            "instruction": initial_obs.instruction,
            "mode": self.mode,
            "model": self.llm.config.model,
            "record_sys1": recorder.record_sys1,
            "tools": toolkit.openai_tools(),
        }
        if triage_decision is not None:
            meta_payload["triage"] = triage_decision.to_dict()
        recorder.meta(meta_payload)
        init_header = "Initial observation."
        if triage_decision is not None and self.episode_triage is not None:
            tool_names = {item.name for item in toolkit.list_tools()}
            guidance = self.episode_triage.format_initial_guidance(
                triage_decision,
                has_vla=bool(policies_map),
                has_locate=("locate" in tool_names),
            )
            if guidance:
                init_header = f"Initial observation.\n{guidance}"
        init_msg = self._frames_message(toolset, toolset.obs, recorder, init_header)
        latest_frames = self._extract_frame_paths(init_msg)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": toolset.system_prompt()},
            init_msg,
        ]
        for message in messages:
            recorder.transcript(for_transcript(message))
        end_reason, error = "max_turns", None
        total_turns = motion_turns = tool_turn_idx = 0
        max_score = float(toolset.obs.score)
        max_score_turn = -1

        has_step_cb = recorder.record_sys1 and hasattr(embodiment, "set_step_callback")
        has_chunk_cb = hasattr(toolset, "set_chunk_callback")
        if has_step_cb:
            embodiment.set_step_callback(recorder.record_sys1_step)
        if has_chunk_cb:
            toolset.set_chunk_callback(recorder.update_chunk_context)

        try:
            while motion_turns < self.max_turns and total_turns < self.max_turns * 2:
                total_turns += 1
                usage_before = (
                    int(getattr(self.llm.usage, "prompt_tokens", 0)),
                    int(getattr(self.llm.usage, "completion_tokens", 0)),
                    int(getattr(self.llm.usage, "cached_tokens", 0)),
                )
                llm_started = time.perf_counter()
                try:
                    if active_effort is not None:
                        reply = self.llm.chat(messages, toolkit.openai_tools(), reasoning_effort=active_effort)
                    else:
                        reply = self.llm.chat(messages, toolkit.openai_tools())
                except LLMError as exc:
                    end_reason, error = "llm_error", str(exc)
                    break
                llm_elapsed = round(time.perf_counter() - llm_started, 3)
                turn_llm_usage: Dict[str, Any] = {
                    "prompt_tokens": int(getattr(self.llm.usage, "prompt_tokens", 0)) - usage_before[0],
                    "completion_tokens": int(getattr(self.llm.usage, "completion_tokens", 0)) - usage_before[1],
                    "cached_tokens": int(getattr(self.llm.usage, "cached_tokens", 0)) - usage_before[2],
                    "llm_seconds": llm_elapsed,
                }
                if active_effort is not None:
                    turn_llm_usage["reasoning_effort"] = active_effort
                    turn_llm_usage["effort_tier"] = active_tier
                raw_calls = _merge_parallel_move_eef(reply["tool_calls"]) if reply["tool_calls"] else []
                assistant: Dict[str, Any] = {"role": "assistant", "content": reply["content"] or None}
                if reply.get("reasoning_content"):
                    assistant["reasoning_content"] = reply["reasoning_content"]
                if raw_calls:
                    assistant["tool_calls"] = [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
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
                pending_traces: List[Dict[str, Any]] = []
                for call in raw_calls:
                    score_before = float(toolset.obs.score)
                    steps_before = int(toolset.obs.steps)
                    frames_before = list(latest_frames)
                    call_started = time.perf_counter()
                    try:
                        arguments = json.loads(call["arguments"] or "{}")
                    except json.JSONDecodeError as exc:
                        parsed_args: Dict[str, Any] = {}
                        result_data: Dict[str, Any] = {"error": f"arguments are not JSON: {exc}"}
                    else:
                        parsed_args = arguments if isinstance(arguments, dict) else {}
                        step_instr = str(
                            parsed_args.get("instruction")
                            or parsed_args.get("note")
                            or toolset.obs.instruction
                            or ""
                        )
                        recorder.set_step_context(
                            turn_idx=tool_turn_idx,
                            source=call["name"],
                            instruction=step_instr,
                            rpc_chunk_id=-1,
                        )
                        result_data = toolkit.execute(call["name"], parsed_args, record=False).data
                        if call["name"] in advancing:
                            outcome = result_data.get("outcome")
                            controller_budget = outcome in ("budget", "env_done")
                            if "error" not in result_data and outcome != "refused":
                                if call["name"] == "vla_act":
                                    vla_feedback = True
                                    moved |= result_data.get("executed_steps", 0) > 0
                                else:
                                    moved = True
                    score_after = float(toolset.obs.score)
                    steps_after = int(toolset.obs.steps)
                    if score_after > max_score:
                        max_score = score_after
                        max_score_turn = tool_turn_idx
                    pending_traces.append(
                        {
                            "turn_idx": tool_turn_idx,
                            "tool": call["name"],
                            "arguments": parsed_args,
                            "score_before": round(score_before, 6),
                            "score_after": round(score_after, 6),
                            "delta_score": round(score_after - score_before, 6),
                            "steps_before": steps_before,
                            "steps_after": steps_after,
                            "sys1_span": [steps_before, steps_after],
                            "frame_paths_before": frames_before,
                            "frame_paths_after": frames_before,
                            "result": result_data,
                            "images": [],
                            "seconds": round(time.perf_counter() - call_started, 3),
                        }
                    )
                    if (
                        self.episode_triage is not None
                        and triage_decision is not None
                        and active_tier is not None
                    ):
                        trigger = self.episode_triage.should_escalate(
                            active_tier,
                            triage_decision.start_mode,
                            call["name"],
                            result_data,
                        )
                        if trigger is not None:
                            prev_tier, prev_effort = active_tier, active_effort
                            active_tier = "high"
                            active_effort = self.episode_triage.effort_for_tier("high")
                            triage_decision.escalations.append(
                                {
                                    "turn_idx": tool_turn_idx,
                                    "tool": call["name"],
                                    "trigger": trigger,
                                    "from_tier": prev_tier,
                                    "from_effort": prev_effort,
                                    "to_tier": active_tier,
                                    "to_effort": active_effort,
                                }
                            )
                    tool_turn_idx += 1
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
                capture_after = vla_feedback or (
                    moved
                    and not toolset.obs.success
                    and not controller_budget
                    and toolset.finished is None
                    and toolset.obs.remaining_steps > 0
                )
                if capture_after:
                    after_msg = self._frames_message(toolset, toolset.obs, recorder, "Frames after the motion.")
                    latest_frames = self._extract_frame_paths(after_msg)
                    messages.append(after_msg)
                    recorder.transcript(for_transcript(after_msg))
                    if pending_traces:
                        pending_traces[-1]["frame_paths_after"] = list(latest_frames)
                        pending_traces[-1]["images"] = list(latest_frames)
                if pending_traces:
                    pending_traces[0]["llm_usage"] = turn_llm_usage
                for trace_rec in pending_traces:
                    recorder.trace(trace_rec)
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
        finally:
            if has_step_cb:
                embodiment.set_step_callback(None)
            if has_chunk_cb:
                toolset.set_chunk_callback(None)
            recorder.close()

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
                "max_score": round(max_score, 6),
                "max_score_turn": max_score_turn,
                "cached_tokens": int(getattr(self.llm.usage, "cached_tokens", 0)),
                "cache_hit_rate": round(
                    int(getattr(self.llm.usage, "cached_tokens", 0)) / self.llm.usage.prompt_tokens, 4
                )
                if self.llm.usage.prompt_tokens > 0
                else 0.0,
                **({"triage": triage_decision.to_dict()} if triage_decision is not None else {}),
            },
        )

    @staticmethod
    def _extract_frame_paths(message: Dict[str, Any]) -> List[str]:
        logged = for_transcript(message)
        content = logged.get("content")
        if not isinstance(content, list):
            return []
        return [str(part["frame"]) for part in content if isinstance(part, dict) and part.get("type") == "image"]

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

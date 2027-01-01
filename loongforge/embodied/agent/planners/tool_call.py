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
from loongforge.embodied.agent.planners.goal_spec import GoalSpecResult, GoalSpecifier
from loongforge.embodied.agent.planners.llm import LLMClient, LLMError, for_transcript, image_part, text_part
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset, canonical_target_axis
from loongforge.embodied.agent.toolsets.pose import PoseToolset, pose_summary

if TYPE_CHECKING:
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
        goal_spec: Optional[GoalSpecifier] = None,
    ) -> None:
        self.llm = llm
        self.max_turns = max_turns
        self.vla_policies = vla_policies
        self.toolset_factory = toolset_factory
        self.segmenter = segmenter
        self.goal_spec = goal_spec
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
            perception_options = {"segmenter": self.segmenter} if self.segmenter is not None else {}
            toolset: Any = (factory or BimanualPoseToolset)(
                embodiment, initial_obs, enable_depth=use_depth, task_name=str(spec.task), **perception_options
            )
        else:
            toolset = PoseToolset(embodiment, initial_obs)
        toolkit = Toolkit(toolset.tools(), recorder)
        advancing = {item.name for item in toolkit.list_tools() if item.advances}

        init_msg = self._frames_message(toolset, toolset.obs, recorder, "Initial observation.")
        latest_frames = self._extract_frame_paths(init_msg)
        system_content = toolset.system_prompt()
        goal_result: Optional[GoalSpecResult] = None
        if self.goal_spec is not None:
            init_img_list = [
                part for part in init_msg["content"]
                if isinstance(part, dict) and part.get("type") == "image"
            ]
            init_image_parts = dict(zip(toolset.obs.cameras.keys(), init_img_list))
            task_instruction = toolset.obs.detailed_instruction or toolset.obs.instruction
            goal_result = self.goal_spec.generate(task_instruction, toolset.obs, image_parts=init_image_parts)
            recorder.goal_spec(goal_result.to_dict())
            if goal_result.status == "ok":
                section = self.goal_spec.format_section(goal_result, is_hier=(self.mode == "hier"))
                if section:
                    system_content = f"{system_content}\n\n{section}"
        meta_payload: Dict[str, Any] = {
            "suite": spec.suite,
            "task": spec.task,
            "init_idx": spec.init_idx,
            "step_limit": initial_obs.step_limit,
            "instruction": initial_obs.instruction,
            "mode": self.mode,
            "model": self.llm.config.model,
            "goal_spec_enabled": self.goal_spec is not None,
            "record_sys1": recorder.record_sys1,
            "tools": toolkit.openai_tools(),
        }
        if goal_result is not None:
            meta_payload["goal_spec"] = goal_result.meta_summary()
        recorder.meta(meta_payload)
        if goal_result is not None and goal_result.status == "error":
            recorder.close()
            obs = toolset.obs
            score = obs.score if is_bimanual or obs.score > 0.0 else None
            total_prompt = goal_result.prompt_tokens
            total_cached = goal_result.cached_tokens
            return EpisodeResult(
                spec=spec,
                success=False,
                end_reason="llm_error",
                steps=obs.steps,
                llm_turns=0,
                prompt_tokens=total_prompt,
                completion_tokens=goal_result.completion_tokens,
                seconds=time.time() - started,
                error=f"goal_spec: {goal_result.error}",
                score=score,
                extra={
                    "mode": self.mode,
                    "model": self.llm.config.model,
                    "tool_calls": toolkit.calls,
                    "summary": toolset.finished,
                    "max_score": round(float(obs.score), 6),
                    "max_score_turn": -1,
                    "cached_tokens": total_cached,
                    "cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
                    "main_cache_hit_rate": 0.0,
                    "goal_spec_status": goal_result.status,
                    "goal_spec_model": goal_result.model,
                    "goal_spec_seconds": round(goal_result.seconds, 3),
                    "goal_spec_prompt_tokens": goal_result.prompt_tokens,
                    "goal_spec_completion_tokens": goal_result.completion_tokens,
                    "goal_spec_cached_tokens": goal_result.cached_tokens,
                },
            )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_content},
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
                    reply = self.llm.chat(messages, toolkit.openai_tools())
                except LLMError as exc:
                    end_reason, error = "llm_error", str(exc)
                    break
                llm_elapsed = round(time.perf_counter() - llm_started, 3)
                turn_llm_usage = {
                    "prompt_tokens": int(getattr(self.llm.usage, "prompt_tokens", 0)) - usage_before[0],
                    "completion_tokens": int(getattr(self.llm.usage, "completion_tokens", 0)) - usage_before[1],
                    "cached_tokens": int(getattr(self.llm.usage, "cached_tokens", 0)) - usage_before[2],
                    "llm_seconds": llm_elapsed,
                }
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
        main_prompt = int(getattr(self.llm.usage, "prompt_tokens", 0))
        main_completion = int(getattr(self.llm.usage, "completion_tokens", 0))
        main_cached = int(getattr(self.llm.usage, "cached_tokens", 0))
        total_prompt = main_prompt + (goal_result.prompt_tokens if goal_result is not None else 0)
        total_completion = main_completion + (goal_result.completion_tokens if goal_result is not None else 0)
        total_cached = main_cached + (goal_result.cached_tokens if goal_result is not None else 0)
        extra: Dict[str, Any] = {
            "mode": self.mode,
            "model": self.llm.config.model,
            "tool_calls": toolkit.calls,
            "summary": toolset.finished,
            "max_score": round(max_score, 6),
            "max_score_turn": max_score_turn,
            "cached_tokens": total_cached,
            "cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
        }
        if goal_result is not None:
            extra.update(
                {
                    "main_cache_hit_rate": round(main_cached / main_prompt, 4) if main_prompt > 0 else 0.0,
                    "goal_spec_status": goal_result.status,
                    "goal_spec_model": goal_result.model,
                    "goal_spec_seconds": round(goal_result.seconds, 3),
                    "goal_spec_prompt_tokens": goal_result.prompt_tokens,
                    "goal_spec_completion_tokens": goal_result.completion_tokens,
                    "goal_spec_cached_tokens": goal_result.cached_tokens,
                }
            )
        return EpisodeResult(
            spec=spec,
            success=obs.success,
            end_reason=end_reason,
            steps=obs.steps,
            llm_turns=total_turns,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            seconds=time.time() - started,
            error=error,
            score=score,
            extra=extra,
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

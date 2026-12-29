# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Hand-overs of a running task program to a vision-language model (``api.assist``).

The program names one sub-goal; the model drives the robot for it with the
same ``move_eef`` tool and the same prompt as in direct drive (``--mode
pose``), sees fresh camera frames after every motion, and ends the hand-over
with ``done`` or ``give_up``. Then the program continues. Every hand-over is
a conversation of its own, and every model call comes out of the episode's
:class:`~loongforge.embodied.agent.planners.ask.CallBudget`.

What the model did is returned to the program and written to the episode
trace, so the RSI loop can turn it into program code and lower the budget.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.tool import collect_tools, tool
from loongforge.embodied.agent.core.toolkit import Toolkit
from loongforge.embodied.agent.core.types import ToolResult
from loongforge.embodied.agent.planners.ask import CallBudget
from loongforge.embodied.agent.planners.llm import LLMClient, LLMConfig, for_transcript, image_part, text_part
from loongforge.embodied.agent.planners.tool_call import NO_TOOL_REMINDER, _merge_parallel_move_eef

ASSIST_PROMPT = """## YOU ARE HELPING A PROGRAM

A program is carrying out this task by itself and hands the robot to you for one sub-goal it cannot do alone. Drive the robot with `move_eef` until that sub-goal is reached, then call `done`; the program takes over again from the state you leave, so leave the state the sub-goal asks for and do nothing beyond it. If the whole task succeeds while you drive, the episode ends at once. Call `give_up` only when the sub-goal cannot be reached from the current state; the program then carries on without it. The lines the program printed so far are shown to you: positions it measured are in the world frame, in metres, and usually more exact than what can be read off the images."""

MOTION_TOOL = "move_eef"


class _Endings:
    """The two tools that end a hand-over."""

    def __init__(self) -> None:
        self.outcome: Optional[str] = None
        self.summary = ""

    @tool
    def done(self, summary: str) -> ToolResult:
        """Report that the sub-goal is reached and give the robot back to the program.

        Args:
            summary: The state you leave, in one or two plain sentences (what is held, where things are).
        """
        self.outcome, self.summary = "done", summary
        return ToolResult({"handed_back": True})

    @tool
    def give_up(self, reason: str) -> ToolResult:
        """Give the robot back without having reached the sub-goal; only when it cannot be reached from here.

        Args:
            reason: Why the sub-goal cannot be reached, and the state you leave.
        """
        self.outcome, self.summary = "gave_up", reason
        return ToolResult({"handed_back": True})


class Assistant:
    """Runs the hand-overs of one episode."""

    def __init__(self, config: LLMConfig, budget: CallBudget, llm: Optional[Any] = None) -> None:
        self.budget = budget
        self.calls = 0  # model calls spent in hand-overs
        self.handovers = 0
        self._llm = llm or LLMClient(config)

    @property
    def served_model(self) -> Optional[str]:
        """The model that answered the latest call, as named by the endpoint."""
        return getattr(self._llm, "served_model", None)

    @property
    def usage(self) -> Dict[str, int]:
        usage = self._llm.usage
        return {"calls": self.calls, "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}

    def run(
        self, toolset: Any, recorder: Recorder, goal: str, program_log: str = "", max_calls: Optional[int] = None
    ) -> Dict[str, Any]:
        """One hand-over; endpoint failures raise ``LLMError``.

        Returns ``{"outcome", "summary", "calls", "moves", "calls_left"}`` with
        outcome ``done`` | ``gave_up`` | ``out_of_calls`` | ``task_success`` |
        ``env_budget`` | ``unavailable``; ``moves`` lists every motion the model
        commanded (targets, outcome, env steps, its note).
        """
        allowed = self.budget.left if max_calls is None else min(self.budget.left, max(0, int(max_calls)))
        if allowed <= 0:
            return {
                "outcome": "unavailable",
                "summary": f"no model calls left (budget {self.budget.limit} per episode)",
                "calls": 0,
                "moves": [],
                "calls_left": self.budget.left,
            }
        index = self.handovers
        self.handovers += 1
        endings = _Endings()
        tools = [item for item in toolset.tools() if item.name != "give_up"] + collect_tools(endings)
        toolkit = Toolkit(tools, recorder)
        opening = (
            f"Sub-goal handed to you: {goal}\n\n"
            f"You have at most {allowed} calls for it.\n\n"
            f"What the program printed so far (latest lines):\n{program_log.strip() or '(nothing)'}\n\n"
            "Current observation."
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": f"{toolset.system_prompt()}\n\n{ASSIST_PROMPT}"},
            self._frames_message(toolset, recorder, opening),
        ]
        recorder.transcript({"role": "marker", "content": f"assist {index} start", "goal": goal})
        for message in messages:
            recorder.transcript(for_transcript(message))

        moves: List[Dict[str, Any]] = []
        spent, outcome = 0, "out_of_calls"
        while spent < allowed and self.budget.take():
            spent += 1
            self.calls += 1
            reply = self._llm.chat(messages, toolkit.openai_tools())
            raw_calls = _merge_parallel_move_eef(reply["tool_calls"]) if reply["tool_calls"] else []
            assistant: Dict[str, Any] = {"role": "assistant", "content": reply["content"] or None}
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
            for call in raw_calls:
                try:
                    arguments = json.loads(call["arguments"] or "{}")
                except json.JSONDecodeError as exc:
                    data: Dict[str, Any] = {"error": f"arguments are not JSON: {exc}"}
                else:
                    arguments = arguments if isinstance(arguments, dict) else {}
                    data = toolkit.execute(call["name"], arguments).data
                    if call["name"] == MOTION_TOOL and "error" not in data:
                        moves.append(
                            {
                                "targets": arguments.get("targets"),
                                "outcome": data.get("outcome"),
                                "steps": int(data.get("executed_steps") or 0),
                                "note": str(arguments.get("note") or ""),
                            }
                        )
                        moved = moved or data.get("outcome") != "refused"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(data)})
                recorder.transcript(messages[-1])
                if endings.outcome or toolset.obs.success or toolset.obs.remaining_steps <= 0:
                    break
            if toolset.obs.success:
                outcome = "task_success"
                break
            if toolset.obs.remaining_steps <= 0:
                outcome = "env_budget"
                break
            if endings.outcome:
                outcome = endings.outcome
                break
            if moved:
                messages.append(self._frames_message(toolset, recorder, "Frames after the motion."))
                recorder.transcript(for_transcript(messages[-1]))

        summary = endings.summary or {
            "out_of_calls": "the model calls allowed for this hand-over ran out before the sub-goal was reported done",
            "task_success": "the task succeeded",
            "env_budget": "the env-step budget ran out",
        }.get(outcome, "")
        recorder.transcript({"role": "marker", "content": f"assist {index} end", "outcome": outcome})
        return {"outcome": outcome, "summary": summary, "calls": spent, "moves": moves, "calls_left": self.budget.left}

    @staticmethod
    def _frames_message(toolset: Any, recorder: Recorder, header: str) -> Dict[str, Any]:
        obs = toolset.obs
        parts = [text_part(f"{header}\n{toolset.format_state_text(obs)}")]
        for camera, frame in obs.cameras.items():
            height, width = frame.rgb.shape[:2]
            parts.append(text_part(f"[{camera}] {width}x{height}"))
            parts.append(image_part(frame.rgb, recorder.frame(camera, frame.rgb), camera=camera))
        return {"role": "user", "content": parts}

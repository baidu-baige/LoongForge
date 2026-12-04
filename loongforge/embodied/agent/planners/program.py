# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run an episode with a task program instead of an LLM planner (``--mode program``).

The program moves the robot by itself; when a model is configured it may put a few
questions per episode to it (``api.ask``) and, with ``max_help`` set, hand single
sub-goals over to it (``api.assist``). Both draw on one budget of model calls per episode.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from loongforge.embodied.agent.core.embodiment import Embodiment
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.segmenter import SegmenterClient
from loongforge.embodied.agent.core.types import EpisodeResult, EpisodeSpec
from loongforge.embodied.agent.planners.ask import Asker, CallBudget
from loongforge.embodied.agent.planners.assist import Assistant
from loongforge.embodied.agent.planners.llm import LLMConfig
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset, bimanual_pose_summary
from loongforge.embodied.agent.toolsets.code import ProgramAPI, ProgramStop

STDOUT_FILE = "program_stdout.txt"
ERROR_FILE = "program_error.txt"
PROGRAM_FILE = "program.py"


class InfrastructureError(RuntimeError):
    """The episode could not be judged (service down, ...): not a failure of the program."""


class _Tee(io.StringIO):
    """Captures program output and mirrors it to the real stdout."""

    def __init__(self, mirror) -> None:
        super().__init__()
        self._mirror = mirror

    def write(self, text: str) -> int:
        self._mirror.write(text)
        return super().write(text)


def _program_traceback(exc: BaseException) -> str:
    """Traceback limited to the frames inside the program file."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == PROGRAM_FILE]
    lines = ["Traceback (most recent call last):\n"] + traceback.format_list(frames)
    lines += traceback.format_exception_only(type(exc), exc)
    return "".join(lines)


class ProgramPlanner:
    """Execute ``def run(api)`` of one program file against one episode.

    End reasons: ``success``; ``finish`` (the program returned without
    success); ``budget`` (env steps exhausted); ``timeout`` (wall clock);
    ``program_error`` (the program raised, a failure of the program that the
    RSI loop feeds back). Infrastructure failures raise and are recorded by
    the caller as ``error``.

    The program runs in this process: a program that loops forever without
    calling the API is only stopped by the caller's process timeout.
    """

    mode = "program"

    def __init__(
        self,
        program_path: str,
        timeout_s: float = 600.0,
        segmenter: Optional[SegmenterClient] = None,
        ask_config: Optional[LLMConfig] = None,
        max_asks: int = 8,
        max_help: int = 0,
    ) -> None:
        self.program_path = Path(program_path)
        self.source = self.program_path.read_text(encoding="utf-8")
        self.sha = hashlib.sha256(self.source.encode()).hexdigest()[:12]
        self.timeout_s = timeout_s
        self.segmenter = segmenter or SegmenterClient()
        self.ask_config = ask_config
        self.max_asks = int(max_asks)
        self.max_help = int(max_help)  # > 0: api.assist is on and this is the budget of all model calls

    def run(self, embodiment: Embodiment, spec: EpisodeSpec, recorder: Recorder) -> EpisodeResult:
        """One episode."""
        started = time.time()
        (recorder.dir / PROGRAM_FILE).write_text(self.source, encoding="utf-8")
        embodiment.reset(spec)
        if len(getattr(embodiment, "arms", ())) < 2:
            raise InfrastructureError("program mode currently supports bimanual embodiments only")
        use_depth = bool(getattr(embodiment, "depth_enabled", False))
        obs = embodiment.observe(depth=use_depth)
        toolset = BimanualPoseToolset(embodiment, obs, enable_depth=use_depth, task_name=str(spec.task))
        instruction = obs.detailed_instruction or obs.instruction
        initial_state = bimanual_pose_summary(obs)["state"]
        for camera, frame in obs.cameras.items():
            recorder.frame(f"initial_{camera}", frame.rgb)

        asker = assistant = None
        budget = CallBudget(self.max_help if self.max_help > 0 else self.max_asks)
        if self.ask_config is not None and budget.limit > 0:
            notes = str(getattr(embodiment, "environment_notes", ""))
            asker = Asker(self.ask_config, context=notes, budget=budget)
            if self.max_help > 0:
                assistant = Assistant(self.ask_config, budget)
        captured = _Tee(sys.stdout)
        api = ProgramAPI(
            toolset,
            recorder,
            self.segmenter,
            deadline=started + self.timeout_s,
            log=lambda text: print(text, file=captured),
            calibration=getattr(embodiment, "camera_model", None),
            table_z=getattr(embodiment, "table_z", None),
            asker=asker,
            assistant=assistant,
            log_tail=lambda: captured.getvalue()[-4000:],
        )
        end_reason, error = "finish", None
        try:
            with contextlib.redirect_stdout(captured):
                namespace: Dict[str, Any] = {"__name__": "task_program"}
                exec(compile(self.source, PROGRAM_FILE, "exec"), namespace)  # noqa: S102 - trusted local program
                entry = namespace.get("run")
                if not callable(entry):
                    raise TypeError("the program must define `def run(api)`")
                entry(api)
        except ProgramStop as stop:
            if stop.reason == "error":
                self._save_text(recorder, captured.getvalue(), None)
                raise InfrastructureError(stop.message) from stop
            end_reason = stop.reason
            error = stop.message or None
        except Exception as exc:  # the program's own failure: recorded, fed back to the RSI loop
            end_reason = "program_error"
            error = _program_traceback(exc)

        # The program stopped short and model calls are left: the model finishes the task. A version that
        # crashes or gives up early then still shows, in its output, how the rest of the task is done.
        final_handover = False
        obs = toolset.obs
        if (
            assistant is not None
            and end_reason in ("finish", "program_error")
            and not obs.success
            and obs.remaining_steps > 0
            and budget.left > 0
        ):
            final_handover = True
            how = "returned" if end_reason == "finish" else f"raised an error ({(error or '').strip().splitlines()[-1][:300]})"
            try:
                with contextlib.redirect_stdout(captured):
                    print(f"[harness] the program {how} before the task succeeded; the model takes over for the rest")
                    api.assist(f"The program that was carrying out the task stopped. Complete the task: {instruction}")
            except ProgramStop as stop:
                if stop.reason == "error":
                    self._save_text(recorder, captured.getvalue(), None)
                    raise InfrastructureError(stop.message) from stop
                if stop.reason != "success":
                    end_reason = stop.reason

        obs = toolset.obs
        if obs.success:
            end_reason = "success"
        for camera, frame in obs.cameras.items():
            recorder.frame(f"final_{camera}", frame.rgb)
        stdout = captured.getvalue()
        self._save_text(recorder, stdout, error if end_reason == "program_error" else None)
        usages = [helper.usage for helper in (asker, assistant) if helper is not None]
        return EpisodeResult(
            spec=spec,
            success=obs.success,
            end_reason=end_reason,
            steps=obs.steps,
            llm_turns=budget.used,
            prompt_tokens=sum(u["prompt_tokens"] for u in usages),
            completion_tokens=sum(u["completion_tokens"] for u in usages),
            seconds=time.time() - started,
            error=error,
            score=obs.score,
            extra={
                "mode": self.mode,
                "program": str(self.program_path),
                "program_sha": self.sha,
                "api_calls": dict(api.calls),
                "observation": "rgbd" if use_depth else "rgb",
                "ask": asker.usage if asker else None,
                # run-time model use: calls allowed and spent, and how they split into questions and hand-over motions
                "help": {
                    "budget": budget.limit,
                    "calls": budget.used,
                    "asks": asker.calls if asker else 0,
                    "assist_calls": assistant.calls if assistant else 0,
                    "handovers": assistant.handovers if assistant else 0,
                    "final_handover": final_handover,  # the harness handed the rest of the task over at the end
                    # who really answered, as named by the endpoint (may differ from the model asked for)
                    "served_model": sorted(
                        {name for name in (getattr(h, "served_model", None) for h in (asker, assistant)) if name}
                    ),
                },
                # motions commanded by the program itself and by the model during hand-overs
                "moves": {"program": api.moves, "program_refused": api.refused,
                          "assist": api.assist_moves, "assist_refused": api.assist_refused},
                "instruction": instruction,
                "initial_state": initial_state,
            },
        )

    @staticmethod
    def _save_text(recorder: Recorder, stdout: str, error: Optional[str]) -> None:
        (recorder.dir / STDOUT_FILE).write_text(stdout, encoding="utf-8")
        if error:
            (recorder.dir / ERROR_FILE).write_text(error, encoding="utf-8")

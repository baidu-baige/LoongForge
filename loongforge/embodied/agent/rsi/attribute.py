# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Turn the episode directories of one program version into a report and failure material.

Reads only what an episode wrote (result.json, program_stdout.txt, frames/),
never simulator state.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Endings that say nothing about the program (service down, simulator crash, missing result).
INFRA_END_REASONS = ("error", "llm_error", "missing")


def is_startup_timeout(episode: "EpisodeReport") -> bool:
    """True when an episode hit a wall-clock timeout before the program executed any step."""
    if episode.end_reason != "timeout" or episode.steps > 0 or episode.stdout.strip():
        return False
    extra = episode.record.get("extra") if isinstance(episode.record.get("extra"), dict) else episode.record
    api_calls = extra.get("api_calls") if isinstance(extra, dict) else None
    if not isinstance(api_calls, dict):
        api_calls = episode.record.get("api_calls")
    if isinstance(api_calls, dict):
        if any(v for k, v in api_calls.items() if k != "state"):
            return False
    return True


@dataclass
class EpisodeReport:
    """One layout's outcome."""

    layout: int
    success: bool
    end_reason: str
    score: float = 0.0
    steps: int = 0
    seconds: float = 0.0
    error: Optional[str] = None
    stdout: str = ""
    directory: Optional[Path] = None
    record: Dict[str, Any] = field(default_factory=dict)
    help_calls: int = 0  # model calls the program spent at run time (questions and hand-over motions)
    refused: int = 0  # the program's own motions the planner refused

    @property
    def valid(self) -> bool:
        """Whether this episode judged the program (False for infrastructure failures)."""
        return self.end_reason not in INFRA_END_REASONS

    def line(self) -> str:
        """One-line summary."""
        text = f"layout {self.layout}: {'SUCCESS' if self.success else 'FAIL'} end={self.end_reason}"
        text = f"{text} score={self.score:.2f} env_steps={self.steps}"
        extra = self.record.get("extra") or self.record
        moves = extra.get("moves") if isinstance(extra.get("moves"), dict) else None
        if moves:
            text += f" program_moves={moves.get('program', 0)} (refused {moves.get('program_refused', 0)})"
        if self.help_calls or (moves and moves.get("assist")):
            text += f" model_calls={self.help_calls}"
            if moves:
                text += f" (model moves {moves.get('assist', 0)}, refused {moves.get('assist_refused', 0)})"
        if is_startup_timeout(self):
            text += " [simulator startup timeout before program ran; not caused by program perception/locate calls]"
        return text


@dataclass
class VersionReport:
    """All layouts of one program version."""

    version: int
    episodes: List[EpisodeReport]

    @property
    def valid(self) -> List[EpisodeReport]:
        return [e for e in self.episodes if e.valid]

    @property
    def invalid_layouts(self) -> List[int]:
        return [e.layout for e in self.episodes if not e.valid]

    @property
    def successes(self) -> int:
        return sum(1 for e in self.valid if e.success)

    @property
    def mean_score(self) -> float:
        valid = self.valid
        return sum(e.score for e in valid) / len(valid) if valid else 0.0

    @property
    def mean_help(self) -> float:
        """Model calls per judged episode."""
        valid = self.valid
        return sum(e.help_calls for e in valid) / len(valid) if valid else 0.0

    @property
    def max_help(self) -> int:
        """The most model calls any judged episode spent."""
        return max((e.help_calls for e in self.valid), default=0)

    @property
    def refused(self) -> int:
        """Motions of the program the planner refused, over all judged episodes."""
        return sum(e.refused for e in self.valid)

    def headline(self) -> str:
        """e.g. '1/3 success, mean score 0.38'."""
        text = f"{self.successes}/{len(self.valid)} success, mean score {self.mean_score:.2f}"
        if self.max_help:
            text += f", {self.mean_help:.1f} model calls per episode (max {self.max_help})"
        if self.refused:
            text += f", {self.refused} refused program moves"
        if self.invalid_layouts:
            text += f", layouts {self.invalid_layouts} not judged (infrastructure failure)"
        return text

    def to_dict(self) -> Dict[str, Any]:
        """JSON form for lineage.jsonl."""
        return {
            "successes": self.successes,
            "judged": len(self.valid),
            "mean_score": round(self.mean_score, 4),
            "not_judged": self.invalid_layouts,
            "mean_help": round(self.mean_help, 2),
            "max_help": self.max_help,
            "refused": self.refused,
            "layouts": {
                str(e.layout): {"success": e.success, "end_reason": e.end_reason, "score": e.score, "steps": e.steps,
                                "help_calls": e.help_calls, "refused": e.refused, "seconds": round(e.seconds)}
                for e in self.episodes
            },  # fmt: skip
        }


def collect(run_out: Path, suite: str, task: str, layouts: List[int], version: int = 0) -> VersionReport:
    """Read ``<run_out>/<suite>/<task>/init<i>/`` for every layout; a missing result counts as not judged."""
    episodes: List[EpisodeReport] = []
    for layout in layouts:
        directory = Path(run_out) / suite / task / f"init{layout}"
        try:
            record = json.loads((directory / "result.json").read_text())
        except (OSError, ValueError):
            episodes.append(EpisodeReport(layout, False, "missing", directory=directory))
            continue
        stdout_file = directory / "program_stdout.txt"
        extra = record.get("extra") if isinstance(record.get("extra"), dict) else record
        moves = extra.get("moves") if isinstance(extra.get("moves"), dict) else {}
        episodes.append(
            EpisodeReport(
                layout=layout,
                success=bool(record.get("success")),
                end_reason=str(record.get("end_reason")),
                score=float(record.get("score") or 0.0),
                steps=int(record.get("steps") or 0),
                seconds=float(record.get("seconds") or 0.0),
                error=record.get("error"),
                stdout=stdout_file.read_text(errors="replace") if stdout_file.exists() else "",
                directory=directory,
                record=record,
                help_calls=int(record.get("llm_turns") or 0),
                refused=int(moves.get("program_refused") or 0),
            )
        )
    return VersionReport(version, episodes)


def _clip(text: str, limit: int) -> str:
    """Keep the head and the tail of a long text."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return f"{text[:head]}\n... [{len(text) - limit} characters omitted] ...\n{text[-(limit - head):]}"


def detailed_episodes(report: VersionReport, max_detailed: int = 3) -> List[EpisodeReport]:
    """The episodes whose output is worth reading: failures first, then the successes that leaned most on the model.

    A success bought with model calls is material too: its output shows what
    the model did during the hand-overs, which is what the next version has
    to do by itself. One slot is kept for such an episode when there is one.
    """
    failed = sorted((e for e in report.valid if not e.success), key=is_startup_timeout)
    helped = sorted((e for e in report.valid if e.success and e.help_calls), key=lambda e: -e.help_calls)
    keep_failed = max_detailed - 1 if helped and len(failed) >= max_detailed else max_detailed
    return (failed[:keep_failed] + helped)[:max_detailed]


def feedback_text(report: VersionReport, max_detailed: int = 3, stdout_chars: int = 4000) -> str:
    """Per-layout results, then the program's own output and error for the layouts picked by ``detailed_episodes``."""
    lines = [f"Result: {report.headline()}"] + [f"- {e.line()}" for e in report.valid]
    for episode in detailed_episodes(report, max_detailed):
        kind = "Layout" if episode.success else "Failed layout"
        lines.append(f"\n### {kind} {episode.layout} (end={episode.end_reason}, model calls {episode.help_calls})")
        initial = episode.record.get("initial_state")
        if initial:
            lines.append(f"Arm state at the start: {json.dumps(initial)}")
        lines.append("Program output:\n```\n" + (_clip(episode.stdout, stdout_chars).strip() or "(nothing printed)") + "\n```")
        if episode.error:
            lines.append("Error:\n```\n" + _clip(str(episode.error), 2000).strip() + "\n```")
    return "\n".join(lines)


def failure_frames(report: VersionReport, max_episodes: int = 2) -> List[Tuple[str, Path]]:
    """(caption, png path) of the first and last head-camera frames of the first failed layouts."""
    frames: List[Tuple[str, Path]] = []
    picked = 0
    for episode in report.valid:
        if episode.success or episode.directory is None or picked >= max_episodes:
            continue
        picked += 1
        for moment in ("initial", "final"):
            matches = sorted((episode.directory / "frames").glob(f"*_{moment}_cam_head.png"))
            if matches:
                frames.append((f"Layout {episode.layout}, head camera, {moment} frame", matches[-1]))
    return frames

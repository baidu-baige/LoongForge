# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Episodes a model drove step by step (``--mode pose``), as material for writing a task program.

A direct-drive episode records every ``move_eef`` call with the model's own
note, the commanded targets and what the planner answered (``trace.jsonl``).
The successful ones show a strategy, tool orientations, heights and motion
splits that are known to work on this robot; the refused calls show what does
not. Only what the episode wrote is read, never simulator state.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_STATE_LINE = re.compile(r"^((?:left|right)_[a-z_]+)=(-?\d+(?:\.\d+)?)$", re.MULTILINE)


@dataclass
class Demo:
    """One direct-drive episode."""

    layout: int
    success: bool
    score: float
    end_reason: str
    turns: int
    steps: int
    moves: List[Dict[str, Any]] = field(default_factory=list)  # {"targets", "note", "outcome", "steps", "message"}
    initial_state: Dict[str, float] = field(default_factory=dict)
    directory: Optional[Path] = None

    @property
    def refused(self) -> int:
        return sum(1 for move in self.moves if move["outcome"] == "refused")

    def headline(self) -> str:
        """e.g. 'layout 1: SUCCESS, 43 moves (2 refused), 516 env steps'."""
        outcome = "SUCCESS" if self.success else f"FAILED (end={self.end_reason}, score {self.score:.2f})"
        return f"layout {self.layout}: {outcome}, {len(self.moves)} moves ({self.refused} refused), {self.steps} env steps"


def _initial_state(directory: Path) -> Dict[str, float]:
    """Arm state before the first move, from the first observation sent to the model."""
    try:
        with open(directory / "transcript.jsonl", encoding="utf-8") as handle:
            for line in handle:
                message = json.loads(line)
                if message.get("role") != "user":
                    continue
                content = message.get("content")
                parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
                text = "\n".join(str(p.get("text", "")) for p in parts if p.get("type") == "text")
                return {name: float(value) for name, value in _STATE_LINE.findall(text) if "joint" not in name}
    except (OSError, ValueError):
        pass
    return {}


def load_demo(directory: Path) -> Optional[Demo]:
    """The episode in ``directory``; None when it is not a judged direct-drive episode."""
    try:
        record = json.loads((directory / "result.json").read_text())
    except (OSError, ValueError):
        return None
    if record.get("mode") != "pose" or record.get("end_reason") in ("error", "llm_error"):
        return None
    moves: List[Dict[str, Any]] = []
    try:
        with open(directory / "trace.jsonl", encoding="utf-8") as handle:
            for line in handle:
                call = json.loads(line)
                if call.get("tool") != "move_eef":
                    continue
                arguments, result = call.get("arguments") or {}, call.get("result") or {}
                moves.append(
                    {
                        "targets": arguments.get("targets") or {},
                        "note": str(arguments.get("note") or "").strip(),
                        "outcome": str(result.get("outcome") or result.get("error") or "unknown"),
                        "steps": int(result.get("executed_steps") or 0),
                        "message": result.get("message"),
                    }
                )
    except (OSError, ValueError):
        return None
    return Demo(
        layout=int(record.get("init_idx", -1)),
        success=bool(record.get("success")),
        score=float(record.get("score") or 0.0),
        end_reason=str(record.get("end_reason")),
        turns=int(record.get("llm_turns") or 0),
        steps=int(record.get("steps") or 0),
        moves=moves,
        initial_state=_initial_state(directory),
        directory=directory,
    )


def load_demos(root: Path, suite: str, task: str) -> List[Demo]:
    """Every judged direct-drive episode under ``<root>/<suite>/<task>/init<i>/``, by layout."""
    demos = [load_demo(directory) for directory in sorted((Path(root) / suite / task).glob("init*"))]
    return sorted((d for d in demos if d is not None and d.moves), key=lambda d: d.layout)


def select(demos: List[Demo], max_demos: int = 3) -> List[Demo]:
    """The episodes worth showing: successes first (fewest refused moves, then fewest moves).

    When fewer than ``max_demos`` succeeded, the failed episodes that scored
    partial credit fill up, best score first; episodes with score 0 are not shown.
    """
    wins = sorted((d for d in demos if d.success), key=lambda d: (d.refused, len(d.moves)))
    partial = sorted((d for d in demos if not d.success and d.score > 0), key=lambda d: -d.score)
    return (wins + partial)[: max(0, max_demos)]


def demo_text(demo: Demo, note_chars: int = 220) -> str:
    """One episode as text: every move in order with the model's note and the planner's answer."""
    lines = [f"### Episode on {demo.headline()}"]
    if demo.initial_state:
        lines.append(f"Arm state at the start: {json.dumps(demo.initial_state)}")
    used = 0
    for index, move in enumerate(demo.moves, start=1):
        used += move["steps"]
        answer = "REFUSED (robot did not move)" if move["outcome"] == "refused" else f"{move['outcome']}, {move['steps']} steps"
        note = move["note"][:note_chars]
        lines.append(f"{index}. {json.dumps(move['targets'])} -> {answer} [total {used}] | {note}")
    return "\n".join(lines)


def demos_text(demos: List[Demo]) -> str:
    """All selected episodes, with what they are and how to read them."""
    if not demos:
        return ""
    wins = sum(1 for d in demos if d.success)
    kind = (
        f"{wins} of them completed the task"
        if wins
        else "none completed the task, they only earned partial credit, so they show a reachable first part"
    )
    head = (
        f"Below are {len(demos)} recorded episodes of this task in which a vision-language model drove the robot "
        f"one `move_eef` call at a time, looking at the cameras before every call; {kind}. Each line is one call: "
        "the targets it named (same dimension names and units as `api.move`), what the planner answered, the env "
        "steps used so far, and the model's own note. What the successful episodes did is known to work on this "
        "robot: the order of sub-goals, which arm takes which object, the tool orientation and how it was reached "
        "from the home pose, approach, grasp, lift and release heights, gripper values, how long reaches were "
        "split, and how the arms were brought home. REFUSED calls show what the planner does not accept. The "
        "object positions belong to that layout only; in the program they must come from measurements at run time."
    )
    return head + "\n\n" + "\n\n".join(demo_text(d) for d in demos)


def demo_frames(demos: List[Demo], max_episodes: int = 3) -> List[Tuple[str, Path]]:
    """(caption, png path): the head-camera view before the first move of the first episodes."""
    frames: List[Tuple[str, Path]] = []
    for demo in demos[:max_episodes]:
        if demo.directory is None:
            continue
        matches = sorted((demo.directory / "frames").glob("*_cam_head.png"))
        if matches:
            frames.append((f"Recorded episode on layout {demo.layout}, head camera before the first move", matches[0]))
    return frames

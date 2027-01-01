# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional Turn-(-1) initial-frame visual goal anchoring before turn-0 actions.

Runs a single isolated vision-language call (``tools=None``) on the initial
observation before the agent acts, and injects the resulting concise text anchor
once into the tail of the system prompt (``messages[0]``). Because the anchor is
written once before turn 0 and never mutated afterward, all main-loop KV-cache
prefix invariants (monotonic watermark image eviction, initial-image pinning,
``reasoning_history="all"``, and JPEG URL caching) remain intact.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from loongforge.embodied.agent.core.types import Obs
from loongforge.embodied.agent.planners.llm import (
    LLMClient,
    LLMError,
    image_part,
    text_part,
)

logger = logging.getLogger(__name__)

_OVERVIEW_CAMERA_HINTS = ("head", "agentview", "overview", "global", "third_person")


def _is_overview_camera(camera: str, part: Dict[str, Any]) -> bool:
    cam = str(camera or part.get("camera") or "").lower()
    if cam:
        return any(hint in cam for hint in _OVERVIEW_CAMERA_HINTS)
    frame = part.get("frame")
    return bool(frame) and any(hint in Path(str(frame)).name.lower() for hint in _OVERVIEW_CAMERA_HINTS)


GOAL_SPEC_CAMERAS_MODES = ("all", "head")
GOAL_SPEC_SECTION_TITLE = "## GOAL ANCHOR (INITIAL-FRAME SPEC)"

GOAL_SPEC_SYSTEM_PROMPT = (
    "You ground a short robot task instruction against the robot's initial camera images "
    "before it moves. Be concrete, concise, and strictly faithful to what is visible. "
    "Never invent unseen details, step-by-step plans, or extra constraints."
)

GOAL_SPEC_USER_TEMPLATE = """Task instruction: {instruction}

Inspect the initial camera images below (taken before any robot motion) and write a brief visual goal anchor using ONLY these three sections (at most 10 short bullet lines total):

1. Visible entities: For each task-relevant object or target region visible now, give a concise appearance label (color, shape, or category — without relative spatial words) plus its rough location in the scene. Explicitly distinguish distractors when similar items appear. If a referenced entity is occluded or absent, write "not yet visible".
2. Initial visual facts: Record any episode-specific information visible now that could later be obscured, moved, or lost (such as markings, text/symbols, initial colors, relative sizes, or starting positions/orientations), including any required deduction verified directly from the images. Write "none" if not applicable.
3. Observable goal state: State strictly what must hold when the task is complete (e.g., centered, upright, fully inside, aligned, or closed where implied by the instruction).
   - If any target, sequence, or external state is not yet present and will only be revealed during execution, write "determined during execution" — never guess it.
   - If the instruction specifies an action or ordered sequence whose execution is not fully captured by a single static final image, state the required action/sequence condition rather than inventing a static end-state only.
   - Add no unstated constraints, robot arm/reset poses, or execution steps."""

GOAL_SPEC_HEADER = (
    "Initial-frame visual goal anchor (written before any move; if closer views or execution "
    "reveal a misreading or newly revealed state, trust the live cameras and the original "
    "task instruction over this anchor):"
)

GOAL_SPEC_HIER_NOTE = (
    "For `vla_act`, keep omitting `instruction` on standard tasks for verbatim pass-through — "
    "never paste this anchor into `vla_act(instruction=...)`, and do not skip Turn-0 `vla_act` "
    "solely because this anchor is present."
)


def normalize_goal_spec_cameras(mode: str) -> str:
    """Validate camera selection mode for Goal Step."""
    norm = str(mode or "all").strip().lower()
    if norm not in GOAL_SPEC_CAMERAS_MODES:
        raise ValueError(
            f"unsupported goal_spec_cameras {mode!r}; expected one of {GOAL_SPEC_CAMERAS_MODES}"
        )
    return norm


@dataclass
class GoalSpecConfig:
    """Configuration for optional initial-frame Goal Step anchoring."""

    enabled: bool = False
    cameras: str = "all"
    model: Optional[str] = None
    max_tokens: Optional[int] = None
    reasoning_effort: Optional[str] = None
    include_hints: bool = False

    def __post_init__(self) -> None:
        self.cameras = normalize_goal_spec_cameras(self.cameras)


@dataclass
class GoalSpecResult:
    """Audit record and text output of one Turn-(-1) Goal Step call."""

    status: str  # "ok" | "empty" | "error"
    text: str
    reasoning: Optional[str]
    model: str
    served_model: Optional[str]
    cameras: List[str]
    frame_paths: List[str]
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    seconds: float
    system_prompt: str
    user_prompt: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Full JSON-serializable record for ``goal_spec.json``."""
        record: Dict[str, Any] = {
            "status": self.status,
            "model": self.model,
            "served_model": self.served_model,
            "cameras": list(self.cameras),
            "frame_paths": list(self.frame_paths),
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "text": self.text,
            "reasoning": self.reasoning,
            "seconds": round(float(self.seconds), 3),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "cached_tokens": int(self.cached_tokens),
        }
        if self.error is not None:
            record["error"] = self.error
        return record

    def meta_summary(self) -> Dict[str, Any]:
        """Compact summary embedded inside episode ``meta.json``."""
        summary: Dict[str, Any] = {
            "status": self.status,
            "model": self.model,
            "served_model": self.served_model,
            "cameras": list(self.cameras),
            "frame_paths": list(self.frame_paths),
            "seconds": round(float(self.seconds), 3),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "cached_tokens": int(self.cached_tokens),
            "text": self.text,
        }
        if self.error is not None:
            summary["error"] = self.error
        return summary


class GoalSpecifier:
    """Generate a concise initial-frame visual goal anchor using an isolated LLM call."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        cameras: str = "all",
        system_prompt: str = GOAL_SPEC_SYSTEM_PROMPT,
        user_template: str = GOAL_SPEC_USER_TEMPLATE,
        header: str = GOAL_SPEC_HEADER,
        hier_note: str = GOAL_SPEC_HIER_NOTE,
        include_hints: bool = False,
    ) -> None:
        self.llm = llm
        self.cameras = normalize_goal_spec_cameras(cameras)
        self.system_prompt = system_prompt
        self.user_template = user_template
        self.header = header
        self.hier_note = hier_note
        self.include_hints = bool(include_hints)

    def _select_cameras(
        self,
        obs: Obs,
        image_parts: Optional[Mapping[str, Dict[str, Any]]],
    ) -> List[Tuple[str, Dict[str, Any]]]:
        pairs: List[Tuple[str, Dict[str, Any]]] = []
        for camera, frame in obs.cameras.items():
            part = image_parts.get(camera) if image_parts is not None else None
            if part is None:
                part = image_part(frame.rgb)
            pairs.append((camera, part))
        if self.cameras == "head" and pairs:
            overview = [(cam, part) for cam, part in pairs if _is_overview_camera(cam, part)]
            return overview or [pairs[0]]
        return pairs

    def generate(
        self,
        instruction: str,
        obs: Obs,
        *,
        image_parts: Optional[Mapping[str, Dict[str, Any]]] = None,
        hints: str = "",
    ) -> GoalSpecResult:
        """Run one isolated ``tools=None`` VLM call on initial frames.

        Reuses ``image_parts`` dict objects from the initial observation message
        when provided so JPEG encoding populates ``_data_url_cache`` once and
        Turn 0 hits cache in O(1). Returns ``status="error"`` on ``LLMError`` so
        callers can log ``goal_spec.json`` and terminate with ``llm_error``.
        """
        user_prompt = self.user_template.replace("{instruction}", (instruction or "").strip())
        if self.include_hints and hints and hints.strip():
            user_prompt = f"{user_prompt}\n\nAdditional context:\n{hints.strip()}"

        selected = self._select_cameras(obs, image_parts)
        parts: List[Dict[str, Any]] = [text_part(user_prompt)]
        selected_cameras: List[str] = []
        frame_paths: List[str] = []
        for camera, part in selected:
            rgb = part["image"]
            height, width = rgb.shape[:2]
            parts.append(text_part(f"[{camera}] {width}x{height}"))
            parts.append(part)
            selected_cameras.append(camera)
            if part.get("frame"):
                frame_paths.append(str(part["frame"]))

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": parts},
        ]

        usage_before = (
            int(getattr(self.llm.usage, "prompt_tokens", 0)),
            int(getattr(self.llm.usage, "completion_tokens", 0)),
            int(getattr(self.llm.usage, "cached_tokens", 0)),
        )
        model_name = str(getattr(getattr(self.llm, "config", None), "model", "unknown"))
        started = time.perf_counter()
        try:
            reply = self.llm.chat(messages)
        except LLMError as exc:
            elapsed = time.perf_counter() - started
            return GoalSpecResult(
                status="error",
                text="",
                reasoning=None,
                model=model_name,
                served_model=getattr(self.llm, "served_model", None),
                cameras=selected_cameras,
                frame_paths=frame_paths,
                prompt_tokens=int(getattr(self.llm.usage, "prompt_tokens", 0)) - usage_before[0],
                completion_tokens=int(getattr(self.llm.usage, "completion_tokens", 0)) - usage_before[1],
                cached_tokens=int(getattr(self.llm.usage, "cached_tokens", 0)) - usage_before[2],
                seconds=elapsed,
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                error=str(exc),
            )

        elapsed = time.perf_counter() - started
        prompt_tokens = int(getattr(self.llm.usage, "prompt_tokens", 0)) - usage_before[0]
        completion_tokens = int(getattr(self.llm.usage, "completion_tokens", 0)) - usage_before[1]
        cached_tokens = int(getattr(self.llm.usage, "cached_tokens", 0)) - usage_before[2]

        # Normalize across Chat Completions (reasoning + reasoning_content) and Responses API (reasoning).
        reasoning_raw = reply.get("reasoning") or reply.get("reasoning_content")
        reasoning = str(reasoning_raw) if reasoning_raw else None
        text = str(reply.get("content") or "").strip()
        if not text:
            if reasoning:
                logger.warning(
                    "goal_spec returned empty content with non-empty reasoning (%d chars); "
                    "consider raising --goal-spec-max-tokens",
                    len(reasoning),
                )
            else:
                logger.warning("goal_spec returned empty content")
            status = "empty"
        else:
            status = "ok"

        return GoalSpecResult(
            status=status,
            text=text,
            reasoning=reasoning,
            model=model_name,
            served_model=getattr(self.llm, "served_model", None),
            cameras=selected_cameras,
            frame_paths=frame_paths,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            seconds=elapsed,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )

    def format_section(self, result: GoalSpecResult, *, is_hier: bool = False) -> str:
        """Render the immutable system-prompt suffix for a successful Goal Step result."""
        if result.status != "ok" or not result.text:
            return ""
        section = f"{GOAL_SPEC_SECTION_TITLE}\n\n{self.header}\n\n{result.text}"
        if is_hier and self.hier_note:
            section = f"{section}\n\n{self.hier_note}"
        return section

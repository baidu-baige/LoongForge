# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Questions a running task program puts to a vision-language model (``api.ask``).

Each question is a separate single-turn request: the question, a short
description of the situation and the camera images the program named. The
reply is parsed as one JSON object so the program can use it directly.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from loongforge.embodied.agent.planners.llm import LLMClient, LLMConfig, image_part, text_part

SYSTEM_PROMPT = """You are the eyes of a program that controls a dual-arm robot. The program asks one question about the attached camera images; answer it from what the images show.

{context}

Reply with ONE JSON object only, containing the keys the question asks for. No prose and no code fences. If something cannot be seen or judged, use null for that key."""


def parse_json_object(text: str) -> Dict[str, Any]:
    """The JSON object in a model reply; ``{"error": ..., "raw": ...}`` when there is none."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    return {"error": "the reply was not a JSON object", "raw": text[:500]}


class CallBudget:
    """Model calls one episode may spend at run time; questions and hand-overs draw on the same budget."""

    def __init__(self, limit: int) -> None:
        self.limit = max(0, int(limit))
        self.used = 0

    @property
    def left(self) -> int:
        return max(0, self.limit - self.used)

    def take(self) -> bool:
        """Spend one call; False when none is left."""
        if self.used >= self.limit:
            return False
        self.used += 1
        return True


class Asker:
    """Answers the questions of one episode, at most ``max_calls`` of them (or what ``budget`` allows)."""

    def __init__(
        self, config: LLMConfig, max_calls: int = 8, context: str = "", budget: Optional[CallBudget] = None
    ) -> None:
        self.budget = budget or CallBudget(max_calls)
        self.calls = 0
        self._llm = LLMClient(config)
        self._system = SYSTEM_PROMPT.replace("{context}", context.strip() or "(no description of the setup)")

    @property
    def served_model(self) -> Optional[str]:
        """The model that answered the latest question, as named by the endpoint."""
        return getattr(self._llm, "served_model", None)

    @property
    def usage(self) -> Dict[str, int]:
        usage = self._llm.usage
        return {"calls": usage.calls, "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}

    def ask(self, question: str, images: Sequence[Tuple[str, np.ndarray]], situation: str = "") -> Dict[str, Any]:
        """One answer as a dict; endpoint failures raise ``LLMError``."""
        if not self.budget.take():
            return {"error": f"model-call budget used up ({self.budget.limit} per episode)"}
        self.calls += 1
        content: List[Dict[str, Any]] = [text_part(f"{situation}\n\nQuestion: {question}".strip())]
        for caption, rgb in images:
            content.append(text_part(f"[{caption}]"))
            content.append(image_part(rgb, caption))
        reply = self._llm.chat([{"role": "system", "content": self._system}, {"role": "user", "content": content}])
        return parse_json_object(reply.get("content") or "")

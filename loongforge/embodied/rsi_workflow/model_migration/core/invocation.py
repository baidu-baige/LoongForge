# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Natural-language skill invocation.

The supported shape is the one the skills are documented with::

    使用skill:model-adaptation对<模型名>进行模型移植，
    base_path = <BASE>、<BASE2>
    transplant_path = <TRANSPLANT>
    landing_dir = loongforge/embodied
    scope = all

   使用precision-alignment对<模型名>做精度对齐， ...

The parser is deliberately tolerant about the prose around the invocation
(unrecognised sentences are ignored) but strict about the parameters that
matter: unknown keys, missing required keys, ambiguous values and placeholder
model names are rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

__all__ = [
    "Invocation",
    "InvocationError",
    "SKILL_MODEL_ADAPTATION",
    "SKILL_PRECISION_ALIGNMENT",
    "parse_invocation",
    "parse_invocations",
]

SKILL_MODEL_ADAPTATION = "model-adaptation"
SKILL_PRECISION_ALIGNMENT = "precision-alignment"

SKILL_ALIASES = {
    "model-adaptation": SKILL_MODEL_ADAPTATION,
    "model_adaptation": SKILL_MODEL_ADAPTATION,
    "modeladaptation": SKILL_MODEL_ADAPTATION,
    "模型移植": SKILL_MODEL_ADAPTATION,
    "模型迁移": SKILL_MODEL_ADAPTATION,
    "precision-alignment": SKILL_PRECISION_ALIGNMENT,
    "precision_alignment": SKILL_PRECISION_ALIGNMENT,
    "precisionalignment": SKILL_PRECISION_ALIGNMENT,
    "精度对齐": SKILL_PRECISION_ALIGNMENT,
    "精度校准": SKILL_PRECISION_ALIGNMENT,
}

# Keys a skill invocation may carry.  ``base_path`` is a list; every other key
# is scalar.  ``dataset_root`` is the only override of the dataset rule.
PATH_LIST_KEYS = frozenset({"base_path"})
SCALAR_KEYS = frozenset(
    {
        "transplant_path",
        "landing_dir",
        "scope",
        "base_log_dir",
        "transplant_log_dir",
        "dataset_root",
        "spec_path",
    }
)
KNOWN_KEYS = PATH_LIST_KEYS | SCALAR_KEYS

REQUIRED_KEYS = {
    SKILL_MODEL_ADAPTATION: ("base_path", "transplant_path", "landing_dir", "scope"),
    SKILL_PRECISION_ALIGNMENT: ("base_path", "transplant_path", "landing_dir", "scope"),
}

_ALLOWED_SCOPES = {
    "all",
    "dataset",
    "data",
    "network",
    "model",
    "trainer",
    "input",
    "forward",
    "backward",
    "precision",
}

_PLACEHOLDER_MODELS = {
    "模型名",
    "model",
    "model_name",
    "<model>",
    "<模型名>",
    "your-model",
    "your_model",
}

# A skill marker, the model name, and the Chinese action verb.  ``[模型名]`` and
# ``【模型名】`` are accepted so a template copied verbatim fails on the
# placeholder check instead of producing a weird model name.
_MARKER_RE = re.compile(
    r"使用\s*(?:skill\s*[:：]\s*)?"
    r"(?P<skill>[A-Za-z][A-Za-z0-9_.-]*|[\u4e00-\u9fff]+)\s*对\s*"
    r"(?P<model>\[[^\]]*\]|【[^】]*】|[^\s，,。；;]+?)\s*"
    r"(?:进行|做)\s*(?P<action>[^\s，,。；;\n]+)"
)

_PARAM_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>.+)$")
_SEGMENT_SPLIT_RE = re.compile(r"[\n\r；;，]")
_LEADING_BULLET_RE = re.compile(r"^\s*(?:\d+[.、)]|[-*•])\s*")


class InvocationError(ValueError):
    """Raised when a skill invocation cannot be interpreted unambiguously."""


@dataclass(frozen=True)
class Invocation:
    """One parsed skill invocation."""

    skill: str
    model: str
    params: Mapping[str, tuple[str, ...]]
    raw: str

    def value(self, key: str, default: str | None = None) -> str | None:
        values = self.params.get(key)
        if not values:
            return default
        return values[0]

    def paths(self, key: str) -> tuple[str, ...]:
        return tuple(self.params.get(key, ()))

    def require(self, keys: tuple[str, ...]) -> None:
        missing = [key for key in keys if not self.params.get(key)]
        if missing:
            raise InvocationError(
                f"skill '{self.skill}' requires {', '.join(missing)} "
                f"(model: {self.model})"
            )

    def to_dict(self) -> dict:
        return {
            "skill": self.skill,
            "model": self.model,
            "params": {key: list(values) for key, values in self.params.items()},
            "raw": self.raw,
        }


def parse_invocations(text: str) -> list[Invocation]:
    """Parse every invocation in ``text``, preserving order."""

    if not text or not text.strip():
        raise InvocationError("empty invocation text")

    matches = list(_MARKER_RE.finditer(text))
    if not matches:
        raise InvocationError(
            "no skill invocation found; expected e.g. "
            "'使用skill:model-adaptation对<模型名>进行模型移植'"
        )

    invocations: list[Invocation] = []
    for index, match in enumerate(matches):
        block_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        block = text[match.end() : block_end]
        skill = _canonical_skill(match.group("skill"), match.group("action"))
        model = _clean_model(match.group("model"))
        params = _parse_params(block, skill)
        invocation = Invocation(skill=skill, model=model, params=params, raw=match.group(0) + block)
        invocation.require(REQUIRED_KEYS[skill])
        _validate_scope(invocation)
        invocations.append(invocation)
    return invocations


def parse_invocation(text: str) -> Invocation:
    """Parse exactly one invocation."""

    invocations = parse_invocations(text)
    if len(invocations) != 1:
        raise InvocationError(
            f"expected exactly one invocation, found {len(invocations)}; "
            "run them one at a time"
        )
    return invocations[0]


def _canonical_skill(raw_skill: str, action: str) -> str:
    key = raw_skill.strip().lower().replace(" ", "")
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]

    # Fall back to the action verb when the name is spelled loosely.
    if any(token in action for token in ("移植", "迁移")):
        return SKILL_MODEL_ADAPTATION
    if any(token in action for token in ("对齐", "校准")):
        return SKILL_PRECISION_ALIGNMENT

    if "adapt" in key or "migrat" in key or "transplant" in key:
        return SKILL_MODEL_ADAPTATION
    if "precision" in key or "align" in key:
        return SKILL_PRECISION_ALIGNMENT

    raise InvocationError(
        f"unknown skill '{raw_skill}'; expected one of "
        f"{sorted(set(SKILL_ALIASES.values()))}"
    )


def _clean_model(raw_model: str) -> str:
    model = raw_model.strip().strip("[]【】").strip()
    if not model:
        raise InvocationError("empty model name")
    if model.lower() in _PLACEHOLDER_MODELS or model in _PLACEHOLDER_MODELS:
        raise InvocationError(
            f"model name '{raw_model}' is a placeholder; pass the real model name "
            "the skill should migrate"
        )
    if "\x00" in model:
        raise InvocationError("model name contains a NUL byte")
    return model


def _parse_params(block: str, skill: str) -> dict[str, tuple[str, ...]]:
    params: dict[str, tuple[str, ...]] = {}
    for segment in _SEGMENT_SPLIT_RE.split(block):
        segment = _LEADING_BULLET_RE.sub("", segment).strip()
        if not segment:
            continue
        segment = segment.replace("＝", "=").strip()
        match = _PARAM_RE.match(segment)
        if not match:
            # Surrounding prose is allowed; only key=value segments are data.
            continue

        key = match.group("key").lower()
        if key not in KNOWN_KEYS:
            raise InvocationError(
                f"unknown parameter '{key}' for skill '{skill}'; "
                f"known: {', '.join(sorted(KNOWN_KEYS))}"
            )
        raw_value = _unquote(match.group("value").strip())
        if not raw_value:
            raise InvocationError(f"parameter '{key}' has an empty value")

        if key in PATH_LIST_KEYS:
            values = tuple(part.strip() for part in re.split(r"[、]", raw_value) if part.strip())
        else:
            values = (raw_value,)
            if len(re.split(r"[、]", raw_value)) > 1:
                raise InvocationError(f"parameter '{key}' takes a single value")
        if key in params:
            raise InvocationError(f"parameter '{key}' is specified more than once")
        params[key] = values
    return params


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"', "“", "”"):
        return value[1:-1].strip()
    return value


def _validate_scope(invocation: Invocation) -> None:
    scope = invocation.value("scope") or ""
    parts = [part.strip().lower() for part in re.split(r"[、,/]", scope) if part.strip()]
    if not parts:
        raise InvocationError(f"scope must not be empty (model: {invocation.model})")
    unknown = [part for part in parts if part not in _ALLOWED_SCOPES]
    if unknown:
        raise InvocationError(
            f"unknown scope value(s) {unknown}; allowed: {', '.join(sorted(_ALLOWED_SCOPES))}"
        )

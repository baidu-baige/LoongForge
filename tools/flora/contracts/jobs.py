# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Normalized jobs exchanged with the external FLORA runtime.

The upstream annotation CLI accepts a JSONL row with ``id``, ``video`` and
optional wrist views/profile/instruction.  The Rewarder accepts a different
JSONL row with ``id``, ``task`` and ``videos``.  Dataset manifests in the
workspace are richer than either protocol, so adapters normalize into these
two job types and this module emits only fields understood by upstream.

Camera roles: annotation takes the main view alone, or main plus both wrist
views.  A single-arm wrist view (``wrist``, e.g. LIBERO ``eye_in_hand``) has
no upstream annotation slot; it is kept on the job for provenance and used
only by Rewarder collages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
from typing import Any


# Upstream captioner CLI caps job ids at 96 characters, Rewarder at 128.
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
PROFILES = ("human", "yam", "dex", "tianji")
MAX_REWARDER_VIEWS = 4


def _require_identifier(value: object, field_name: str) -> str:
    """Return ``value`` if it is a valid upstream job id; raise ValueError otherwise."""
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(
            f"{field_name} must start with an alphanumeric character, contain "
            "only letters, digits, '.', '_' or '-', and be at most 96 characters"
        )
    return value


def _as_path(value: str | Path, field_name: str) -> Path:
    """Return ``value`` as a resolved absolute path; raise ValueError if it is empty."""
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{field_name} must be a nonempty path")
    return Path(value).expanduser().resolve()


def _path_for_json(path: Path, base_dir: Path) -> str:
    """Prefer portable relative paths when the job file and media share a tree."""
    try:
        if os.path.commonpath([path, base_dir]) == path.anchor:
            return str(path)
        return os.path.relpath(path, base_dir)
    except ValueError:
        return str(path)


def finite_nonnegative(value: object, field_name: str) -> float:
    """Return ``value`` as a float if it is a finite number >= 0; raise ValueError otherwise."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a finite number >= 0")
    return float(value)


@dataclass(frozen=True)
class AnnotationJob:
    """One episode/cut entering TempSeg -> Captioner."""

    episode_id: str
    dataset: str
    video: Path
    profile: str = "human"
    left_wrist: Path | None = None
    right_wrist: Path | None = None
    wrist: Path | None = None
    yam32: bool = False
    instruction: str = ""
    source_start_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_id", _require_identifier(self.episode_id, "id"))
        _require_identifier(self.dataset, "dataset")
        object.__setattr__(self, "video", _as_path(self.video, "video"))
        if not isinstance(self.profile, str) or self.profile.lower() not in PROFILES:
            raise ValueError(f"profile must be one of {', '.join(PROFILES)}")
        object.__setattr__(self, "profile", self.profile.lower())
        if (self.left_wrist is None) != (self.right_wrist is None):
            raise ValueError("left_wrist and right_wrist must be provided together")
        if self.left_wrist is not None:
            if self.wrist is not None:
                raise ValueError("wrist is a single-arm view; do not combine it with left_wrist/right_wrist")
            if self.profile == "human":
                raise ValueError("the human profile accepts one video; use yam, dex, or tianji with wrist views")
            object.__setattr__(self, "left_wrist", _as_path(self.left_wrist, "left_wrist"))
            object.__setattr__(self, "right_wrist", _as_path(self.right_wrist, "right_wrist"))
        if self.wrist is not None:
            object.__setattr__(self, "wrist", _as_path(self.wrist, "wrist"))
        if self.yam32 and (self.profile != "yam" or self.left_wrist is None):
            raise ValueError("yam32 requires yam with both wrist videos")
        if not isinstance(self.instruction, str) or len(self.instruction.strip()) > 2000:
            raise ValueError("instruction must be a string of at most 2000 characters")
        object.__setattr__(
            self, "source_start_s",
            finite_nonnegative(self.source_start_s, "source_start_s"),
        )
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")

    @property
    def unused_camera_roles(self) -> tuple[str, ...]:
        """Camera roles present on the job but not sent to upstream annotation."""
        return ("wrist",) if self.wrist is not None else ()

    def upstream_row(self, base_dir: Path) -> dict[str, Any]:
        """Return the exact row shape consumed by ``captioner/infer.py``."""
        row: dict[str, Any] = {
            "id": self.episode_id,
            "video": _path_for_json(self.video, base_dir),
            "profile": self.profile,
            "yam32": self.yam32,
        }
        if self.left_wrist is not None and self.right_wrist is not None:
            row["left_wrist"] = _path_for_json(self.left_wrist, base_dir)
            row["right_wrist"] = _path_for_json(self.right_wrist, base_dir)
        if self.instruction.strip():
            row["instruction"] = self.instruction
        return row


@dataclass(frozen=True)
class ScoreJob:
    """One episode entering Outcome or Dense scoring."""

    episode_id: str
    dataset: str
    task: str
    videos: tuple[Path, ...]
    source_start_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_id", _require_identifier(self.episode_id, "id"))
        _require_identifier(self.dataset, "dataset")
        if not isinstance(self.task, str) or not self.task.strip():
            raise ValueError("task must be nonempty text")
        if not isinstance(self.videos, tuple) or not 1 <= len(self.videos) <= MAX_REWARDER_VIEWS:
            raise ValueError(f"videos must contain 1 to {MAX_REWARDER_VIEWS} camera paths")
        object.__setattr__(
            self, "videos", tuple(_as_path(path, "videos") for path in self.videos)
        )
        object.__setattr__(
            self, "source_start_s",
            finite_nonnegative(self.source_start_s, "source_start_s"),
        )
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")

    def upstream_row(self, base_dir: Path) -> dict[str, Any]:
        """Return the exact row shape consumed by FLORA's Rewarder CLIs."""
        return {
            "id": self.episode_id,
            "task": self.task,
            "videos": [_path_for_json(path, base_dir) for path in self.videos],
        }

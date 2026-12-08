# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Task-specific boundaries of the RSI loop.

The loop, feedback report and episode files use one JSON/JSONL protocol. A task
adapter supplies semantics that cannot be shared safely: task description,
demonstration rendering and candidate execution. This keeps RoboDojo's bimanual
pose schema from being mistaken for a universal robot schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from loongforge.embodied.agent.embodiments.robodojo import cameras as rd_cameras
from loongforge.embodied.agent.embodiments.robodojo import pose as rd_pose
from loongforge.embodied.agent.embodiments.robodojo.recipes import load_task_recipe
from loongforge.embodied.agent.rsi.demos import Demo, demo_frames, demos_text, load_demos, select
from loongforge.embodied.agent.toolsets.code import api_doc

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ExecutionSpec:
    """How a candidate is launched on a benchmark."""

    embodiment: str
    extra_args: Sequence[str] = ()


class TaskAdapter(Protocol):
    """Task-dependent operations used by the RSI loop."""

    name: str
    schema_version: int
    embodiment: str

    def recipe(self, task: str) -> Optional[str]: ...
    def api_doc(self, *, depth: bool, max_asks: int, max_help: int) -> str: ...
    def bounds_summary(self) -> str: ...
    def load_demos(self, root: Path, suite: str, task: str) -> List[Demo]: ...
    def select_demos(self, demos: List[Demo], max_demos: int) -> List[Demo]: ...
    def demos_text(self, demos: List[Demo]) -> str: ...
    def demo_frames(self, demos: List[Demo], max_episodes: int = 3) -> List[Tuple[str, Path]]: ...
    def execution(self, task: str) -> ExecutionSpec: ...


class RoboDojoAdapter:
    """Built-in adapter preserving the original bimanual RoboDojo path."""

    name = "robodojo"
    schema_version = SCHEMA_VERSION
    embodiment = "robodojo"

    def recipe(self, task: str) -> Optional[str]:
        return load_task_recipe(task)

    def api_doc(self, *, depth: bool, max_asks: int, max_help: int) -> str:
        return api_doc(depth=depth, max_asks=max_asks, table_z=rd_cameras.TABLE_Z, max_help=max_help).strip()

    def bounds_summary(self) -> str:
        return rd_pose.bounds_summary()

    def load_demos(self, root: Path, suite: str, task: str) -> List[Demo]:
        return load_demos(root, suite, task)

    def select_demos(self, demos: List[Demo], max_demos: int) -> List[Demo]:
        return select(demos, max_demos)

    def demos_text(self, demos: List[Demo]) -> str:
        return demos_text(demos)

    def demo_frames(self, demos: List[Demo], max_episodes: int = 3) -> List[Tuple[str, Path]]:
        return demo_frames(demos, max_episodes)

    def execution(self, task: str) -> ExecutionSpec:
        return ExecutionSpec(self.embodiment)


_REGISTRY: Dict[str, TaskAdapter] = {RoboDojoAdapter.name: RoboDojoAdapter()}


def register_adapter(adapter: TaskAdapter) -> None:
    """Register an adapter under its unique name."""
    if not adapter.name or adapter.name in _REGISTRY:
        raise ValueError(f"duplicate or empty RSI task adapter name: {adapter.name!r}")
    _REGISTRY[adapter.name] = adapter


def get_adapter(name: str) -> TaskAdapter:
    """Resolve an adapter with a useful error for an unknown benchmark."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(_REGISTRY)) or "none"
        raise ValueError(f"unknown RSI task adapter {name!r}; registered adapters: {available}") from exc


def adapter_names() -> List[str]:
    """Names of all registered adapters."""
    return sorted(_REGISTRY)


def feedback_metadata(adapter: TaskAdapter, task: str, split: Any) -> Dict[str, Any]:
    """Versioned provenance stored with each run and shown to the program writer."""
    return {
        "adapter": adapter.name,
        "schema_version": adapter.schema_version,
        "task": task,
        "train_layouts": list(split.dev),
        "holdout_layouts": list(split.holdout),
    }
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-specific shard planning for RoboCasa365."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from loongforge.evaluation.embodied.adapters.robocasa365 import (
    get_robocasa365_horizon,
    resolve_robocasa365_tasks,
)
from loongforge.evaluation.embodied.orchestrator.planning import (
    Shard,
    _benchmark,
    _order_shards,
    _ranges,
    _scene_snapshot_dir,
    chunk_size,
)


def robocasa365_tasks(config: Dict[str, Any]) -> List[str]:
    """Resolve the RoboCasa365 task list from ``benchmark.tasks`` or ``benchmark.task_name``."""
    benchmark = _benchmark(config)
    return resolve_robocasa365_tasks(benchmark.get("tasks"), str(benchmark.get("task_name") or ""))


def _robocasa365_seed_mode(config: Dict[str, Any]) -> str:
    """Resolve ``benchmark.env_seed_mode`` for RoboCasa365 (defaults to ``per_task``)."""
    mode = str(_benchmark(config).get("env_seed_mode") or "per_task").strip().lower()
    if mode not in {"per_task", "per_episode"}:
        raise ValueError(
            f"benchmark.env_seed_mode must be 'per_task' or 'per_episode', got {mode!r}"
        )
    return mode


def assert_per_task_not_split(config: Dict[str, Any], shards: List[Shard]) -> None:
    """Reject a RoboCasa365 plan that splits one task across processes in ``per_task`` mode.

    When ``benchmark.scene_snapshot_dir`` is configured, each shard restores the
    exact pre-reset RNG state before ``env.reset()``, so splitting is safe.
    """
    if _scene_snapshot_dir(config):
        return
    default_mode = _robocasa365_seed_mode(config)
    seen: set[Tuple[Any, ...]] = set()
    for shard in shards:
        patch = (shard.get("overrides") or {}).get("benchmark") or {}
        mode = str(patch.get("env_seed_mode") or default_mode)
        if mode != "per_task":
            continue
        key: Tuple[Any, ...] = (patch.get("task_name"),)
        if int(patch.get("episode_offset") or 0) > 0 or key in seen:
            raise ValueError(
                "env_seed_mode='per_task' cannot split a task across processes: "
                f"shard {shard.get('id')!r} would replay earlier scenes. "
                "Use one shard per task (episode_offset=0), per_episode seeding, "
                "or benchmark.scene_snapshot_dir."
            )
        seen.add(key)


def plan_robocasa365(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """RoboCasa365: task or episode-chunk shards ordered by horizon.

    In default ``per_task`` mode without ``benchmark.scene_snapshot_dir``, each
    task stays in a single shard (``episode_offset=0``) so sequential resets
    preserve the official RNG stream. With ``benchmark.scene_snapshot_dir`` (or
    ``env_seed_mode: per_episode``), tasks split by ``episodes_per_chunk`` and
    optional ``long_task_steps`` / ``long_task_episodes_per_chunk`` so heavy
    4,350-step tasks fan out across slots under ``plan_order: lpt_long``.
    """
    benchmark = _benchmark(config)
    tasks = robocasa365_tasks(config)
    episodes = max(1, int(benchmark.get("episodes_per_task") or 50))
    if benchmark.get("seed") is not None:
        base_seed = int(benchmark["seed"])
    else:
        base_seed = int((config.get("run") or {}).get("seed") or 0)
    seed_mode = _robocasa365_seed_mode(config)
    can_split = bool(_scene_snapshot_dir(config)) or seed_mode == "per_episode"
    chunk_override = int(benchmark.get("episodes_per_chunk") or 0)
    long_steps = int(benchmark.get("long_task_steps") or 0)
    long_chunk = int(benchmark.get("long_task_episodes_per_chunk") or 0)
    auto_chunk = min(episodes, chunk_size(episodes * max(1, len(tasks)), total_workers))

    shards: List[Shard] = []
    for task in tasks:
        try:
            horizon = get_robocasa365_horizon(task, fallback_to_pkg=False)
        except ValueError:
            horizon = int(benchmark.get("max_steps") or 1000)
        if not can_split:
            ranges = [(0, episodes)]
        else:
            chunk = chunk_override
            if long_chunk > 0 and long_steps > 0 and horizon >= long_steps:
                chunk = long_chunk
            if chunk <= 0:
                chunk = auto_chunk
            ranges = list(_ranges(0, episodes, min(episodes, max(1, chunk))))
        for offset, count in ranges:
            shards.append(
                {
                    "id": f"{task}/eps={offset}-{offset + count - 1}",
                    "overrides": {
                        "benchmark": {
                            "task_name": task,
                            "episode_offset": offset,
                            "episodes_per_task": count,
                            "seed": base_seed,
                        }
                    },
                    "expected": count,
                    "_schedule_group": task,
                    "_estimated_cost": horizon,
                }
            )
    ordered = _order_shards(shards, config)
    assert_per_task_not_split(config, ordered)
    return ordered

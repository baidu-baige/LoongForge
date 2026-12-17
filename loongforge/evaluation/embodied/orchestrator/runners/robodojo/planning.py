# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Plan original RoboDojo units; the simulator allocates replacement layouts."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from loongforge.evaluation.embodied.orchestrator.planning import Shard, _interleave, _ranges, chunk_size

from .layout_refill import available_layouts


def retry_shard(shard: Shard) -> Shard:
    """Resume one original transaction; the runner recovers only its unfinished slots."""
    retry = copy.deepcopy(shard)
    retry.setdefault("overrides", {}).setdefault("run", {})["resume"] = True
    return retry


def kit_group_units(config: dict[str, Any]) -> int:
    """The legacy reuse switch: values above one select a resident Kit per slot."""
    raw = (config.get("benchmark") or {}).get("kit_group_units")
    if raw is None:
        return 1
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"benchmark.kit_group_units must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"benchmark.kit_group_units must be >= 1, got {value}")
    return value


def _task_episodes(benchmark: dict[str, Any]) -> dict[str, int]:
    mapping = benchmark.get("task_episodes")
    if mapping:
        return {str(task): int(count) for task, count in mapping.items()}
    tasks = benchmark.get("tasks")
    if isinstance(tasks, str):
        tasks = [tasks]
    if not tasks and benchmark.get("task_name"):
        tasks = [benchmark["task_name"]]
    if not tasks:
        raise ValueError("robodojo planning needs benchmark.task_name, benchmark.tasks or benchmark.task_episodes")
    count = int(benchmark.get("eval_num") or benchmark.get("episodes_per_task") or 1)
    return {str(task): count for task in tasks}


def _layout_pool(config: dict[str, Any], task: str) -> list[int] | None:
    """Resolve eligibility; only fixed-layout mode permits an official skip."""
    benchmark = config.get("benchmark") or {}
    if not benchmark.get("layout_fallback", True):
        return None
    explicit = (benchmark.get("task_layout_pool") or {}).get(task)
    if explicit is not None:
        return [int(i) for i in explicit] if isinstance(explicit, (list, tuple)) else list(range(int(explicit)))
    explicit = benchmark.get("fallback_layout_ids")
    if explicit is not None:
        return [int(i) for i in explicit]

    root = (config.get("env") or {}).get("robodojo_root")
    if root:
        env = benchmark.get("env_cfg_type") or "arx_x5"
        seed = int(benchmark.get("seed") or 0)
        directory = Path(root).resolve() / "Assets" / "Eval_Layout" / "RoboDojo" / env / str(seed)
        try:
            if directory.is_dir():
                return available_layouts(directory, task)
        except OSError:
            pass
    return []


def plan_robodojo(config: dict[str, Any], total_workers: int) -> list[Shard]:
    """Slice each task's primary layouts; all slices see its same ordered spare pool."""
    kit_group_units(config)  # Validate the switch, without grouping original units.
    benchmark = config.get("benchmark") or {}
    tasks = _task_episodes(benchmark)
    explicit_ids = benchmark.get("task_layout_ids") or {}
    estimates = {str(task): float(sec) for task, sec in (benchmark.get("task_est_sec") or {}).items()}
    long_est = float(benchmark.get("long_task_est_sec") or 0)
    long_chunk = int(benchmark.get("long_task_episodes_per_chunk") or 0)
    chunk_default = int(benchmark.get("episodes_per_chunk") or 0)
    if chunk_default <= 0:
        chunk_default = chunk_size(sum(tasks.values()), total_workers)

    def is_long(task: str) -> bool:
        return long_est > 0 and estimates.get(task, 0.0) >= long_est

    per_task: dict[str, list[Shard]] = {}
    for task, count in tasks.items():
        if count <= 0:
            raise ValueError(f"robodojo task {task!r} must request at least one episode, got {count}")
        ids = [int(i) for i in explicit_ids.get(task, benchmark.get("layout_ids") or range(count))]
        if len(ids) != count:
            raise ValueError(f"task_layout_ids[{task!r}] has {len(ids)} ids, task_episodes says {count}")
        main = set(ids)
        if len(main) != count:
            raise ValueError(f"task_layout_ids[{task!r}] contains duplicate primary layout ids")
        pool = _layout_pool(config, task)
        # Override any base fallback_layout_ids even when explicitly disabled.
        fallback = None if pool is None else [i for i in dict.fromkeys(pool) if i not in main]
        chunk = long_chunk if long_chunk > 0 and is_long(task) else chunk_default
        per_task[task] = [
            {
                "id": f"{task}/eps={offset}-{offset + size - 1}",
                "overrides": {"benchmark": {
                    "task_name": task, "layout_ids": ids[offset:offset + size],
                    "fallback_layout_ids": fallback, "episode_offset": offset, "eval_num": size,
                    "env_cfg_type": benchmark.get("env_cfg_type") or "arx_x5",
                    "seed": int(benchmark.get("seed") or 0),
                }},
                "expected": size,
            }
            for offset, size in _ranges(0, count, chunk)
        ]

    order = str(benchmark.get("plan_order") or "task").strip().lower()
    if order == "task":
        return [shard for shards in per_task.values() for shard in shards]
    if order == "interleave":
        return _interleave(list(per_task.values()))
    if order in ("lpt", "lpt_long"):
        ordered = sorted(tasks, key=lambda task: -estimates.get(task, 0.0) * tasks[task])
        if order == "lpt":
            return _interleave([per_task[task] for task in ordered])
        return _interleave([per_task[task] for task in ordered if is_long(task)]) + _interleave(
            [per_task[task] for task in ordered if not is_long(task)]
        )
    raise ValueError(f"benchmark.plan_order must be one of ['task', 'interleave', 'lpt', 'lpt_long'], got {order!r}")

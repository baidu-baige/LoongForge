# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-specific shard planning for VLABench."""

from __future__ import annotations

import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loongforge.evaluation.embodied.adapters.vlabench import (
    VLABENCH_PRIMITIVE_10_TASKS,
    load_track_episode_configs,
    resolve_task_max_episode_length,
    resolve_vlabench_root,
)
from loongforge.evaluation.embodied.orchestrator.planning import (
    Shard,
    _benchmark,
    _order_shards,
    _ranges,
    chunk_size,
)


def resolve_vlabench_task_id(
    task_name: str,
    *,
    track_tasks: Optional[Sequence[str]] = None,
) -> int:
    """Return a deterministic non-negative integer ``task_id`` for a VLABench task.

    Within a track JSON, uses the 0-based key order of the track's task table so
    every task in a ``(benchmark, task_suite)`` gets a distinct, stable integer id
    compatible with ``metrics/results.py`` and ``completed_episode_keys``.
    Outside track mode, uses the index in :data:`VLABENCH_PRIMITIVE_10_TASKS` or a
    deterministic CRC32 fallback for custom tasks.
    """
    if track_tasks is not None:
        ordered = list(track_tasks)
        if task_name in ordered:
            return ordered.index(task_name)
    if task_name in VLABENCH_PRIMITIVE_10_TASKS:
        return VLABENCH_PRIMITIVE_10_TASKS.index(task_name)
    return int(zlib.crc32(str(task_name).encode("utf-8")) & 0x7FFFFFFF)


def _normalize_str_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        return [item.strip() for item in text.replace(",", " ").split() if item.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [str(raw).strip()]


def resolve_vlabench_work_items(config: Dict[str, Any]) -> List[Tuple[str, str, int]]:
    """Resolve ``[(track, task_name, n_episodes), ...]`` from a VLABench YAML config.

    When ``benchmark.tracks`` or ``benchmark.track`` / ``benchmark.suite`` is set,
    loads each track JSON from ``VLABENCH_ROOT`` and clamps per-task episodes to
    ``len(track_json[task])`` (crucial for ``track_2_cross_category`` where some
    tasks have fewer than 50 episode configs).
    """
    benchmark = _benchmark(config)
    env_cfg = config.get("env") or {}
    vlabench_root = resolve_vlabench_root(
        str(benchmark.get("vlabench_root") or (env_cfg.get("vlabench_root") if isinstance(env_cfg, dict) else "") or "")
    )
    tracks = _normalize_str_list(benchmark.get("tracks"))
    if not tracks:
        single_track = str(benchmark.get("track") or benchmark.get("suite") or "").strip()
        if single_track:
            tracks = [single_track]

    task_filter = _normalize_str_list(benchmark.get("tasks"))
    single_task = str(benchmark.get("task_name") or "").strip()
    if single_task and not task_filter:
        task_filter = [single_task]

    max_tasks = int(benchmark.get("max_tasks") or 0)
    requested_eps = int(benchmark.get("episodes_per_task") or 0)
    episode_offset = max(0, int(benchmark.get("episode_offset") or 0))

    items: List[Tuple[str, str, int]] = []
    if tracks:
        for track in tracks:
            track_data = load_track_episode_configs(track, vlabench_root=vlabench_root)
            available_tasks = list(track_data.keys())
            if task_filter:
                tasks = [t for t in task_filter if t in track_data]
                missing = [t for t in task_filter if t not in track_data]
                if missing:
                    raise ValueError(f"Tasks {missing!r} not found in VLABench track {track!r}")
            else:
                tasks = available_tasks
            if max_tasks > 0:
                tasks = tasks[:max_tasks]
            for task in tasks:
                total_avail = len(track_data[task])
                remaining = max(0, total_avail - episode_offset)
                if requested_eps > 0:
                    count = min(requested_eps, remaining)
                else:
                    count = remaining
                if count > 0:
                    items.append((track, task, count))
    else:
        tasks = task_filter or list(VLABENCH_PRIMITIVE_10_TASKS)
        if max_tasks > 0:
            tasks = tasks[:max_tasks]
        count = requested_eps if requested_eps > 0 else 50
        for task in tasks:
            items.append(("", task, count))

    return items


def plan_vlabench(config: Dict[str, Any], total_workers: int) -> List[Shard]:
    """Split VLABench ``(track, task)`` items into deterministic episode-indexed shards.

    Each episode in ``configs/evaluation/tracks/<track>.json`` loads deterministically
    from its pre-generated ``episode_config[task][idx]``, so episode-level sharding
    across concurrent workers requires no RNG snapshots.
    """
    benchmark = _benchmark(config)
    items = resolve_vlabench_work_items(config)
    if not items:
        raise ValueError("No VLABench (track, task) episodes resolved from benchmark config")

    base_offset = max(0, int(benchmark.get("episode_offset") or 0))
    total_episodes = sum(count for _, _, count in items)
    chunk_override = int(benchmark.get("episodes_per_chunk") or 0)
    auto_chunk = chunk_size(total_episodes, total_workers)
    env_cfg = config.get("env") or {}
    vlabench_root = resolve_vlabench_root(
        str(benchmark.get("vlabench_root") or (env_cfg.get("vlabench_root") if isinstance(env_cfg, dict) else "") or "")
    )
    max_steps_override = int(benchmark.get("max_steps") or 0)

    track_task_orders: Dict[str, List[str]] = {}
    shards: List[Shard] = []
    for track, task, count in items:
        if track and track not in track_task_orders:
            track_task_orders[track] = list(
                load_track_episode_configs(track, vlabench_root=vlabench_root).keys()
            )
        task_id = resolve_vlabench_task_id(task, track_tasks=track_task_orders.get(track))
        task_steps = resolve_task_max_episode_length(
            task,
            vlabench_root=vlabench_root,
            max_steps_override=max_steps_override,
        )
        step_chunk = chunk_override if chunk_override > 0 else auto_chunk
        step_chunk = min(count, max(1, step_chunk))
        for local_offset, shard_count in _ranges(0, count, step_chunk):
            abs_offset = base_offset + local_offset
            prefix = f"{track}/{task}" if track else task
            overrides_bench: Dict[str, Any] = {
                "task_name": task,
                "task_id": task_id,
                "tasks": None,
                "tracks": None,
                "episode_offset": abs_offset,
                "episodes_per_task": shard_count,
            }
            if track:
                overrides_bench["track"] = track
            shards.append(
                {
                    "id": f"{prefix}/eps={abs_offset}-{abs_offset + shard_count - 1}",
                    "overrides": {"benchmark": overrides_bench},
                    "expected": shard_count,
                    "_schedule_group": prefix,
                    "_estimated_cost": task_steps * shard_count,
                }
            )
    return _order_shards(shards, config)

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-specific shard planning for RoboCasa365."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _record_split(record: Dict[str, Any]) -> Optional[str]:
    """Extract the RoboCasa365 split name from a JSONL result record, if present."""
    env_split = record.get("env_split")
    if isinstance(env_split, str) and env_split.strip():
        return env_split.strip()
    ep_id = str(record.get("episode_id") or "")
    if ep_id.startswith("robocasa365/"):
        parts = ep_id.split("/")
        if len(parts) >= 3 and parts[1].strip():
            return parts[1].strip()
    return None


def ensure_output_dir_split_consistent(output_dir: Any, split: str) -> None:
    """Reject reusing a RoboCasa365 ``output_dir`` whose existing data belongs to another split."""
    if not output_dir:
        return
    out = Path(str(output_dir))
    if not out.is_dir():
        return
    expected_split = str(split or "pretrain").strip() or "pretrain"
    found_splits: set[str] = set()

    plan_path = out / "plan.json"
    if plan_path.is_file():
        try:
            plan_data = json.loads(plan_path.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            plan_data = None
        shards = plan_data.get("shards") if isinstance(plan_data, dict) else plan_data
        if isinstance(shards, list):
            for shard in shards:
                if not isinstance(shard, dict):
                    continue
                patch = (shard.get("overrides") or {}).get("benchmark") or {}
                s = patch.get("split")
                if isinstance(s, str) and s.strip():
                    found_splits.add(s.strip())

    cfg_paths: List[Path] = []
    eff_cfg = out / "effective_config.json"
    if eff_cfg.is_file():
        cfg_paths.append(eff_cfg)
    cfg_paths.extend(sorted(out.glob("server_*.json")))
    for cfg_path in cfg_paths:
        try:
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            continue
        if not isinstance(cfg_data, dict):
            continue
        bench = cfg_data.get("benchmark") or {}
        if isinstance(bench, dict) and str(bench.get("name") or "").strip().lower() == "robocasa365":
            s = str(bench.get("split") or "pretrain").strip() or "pretrain"
            found_splits.add(s)

    result_paths: List[Path] = []
    direct = out / "results.jsonl"
    if direct.is_file():
        result_paths.append(direct)
    result_paths.extend(sorted(out.glob("worker_*/results.jsonl")))
    for res_path in result_paths:
        for line in res_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                s = _record_split(rec)
                if s:
                    found_splits.add(s)

    mismatched = sorted(s for s in found_splits if s != expected_split)
    if mismatched:
        raise ValueError(
            f"Cannot reuse RoboCasa365 output_dir {out} with benchmark.split={expected_split!r}: "
            f"existing artifacts/records belong to split(s) {mismatched}. "
            "Use a fresh run.output_dir."
        )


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
    split = str(benchmark.get("split") or "pretrain").strip() or "pretrain"
    ensure_output_dir_split_consistent((config.get("run") or {}).get("output_dir"), split)
    seed_mode = _robocasa365_seed_mode(config)
    snapshot_dir = _scene_snapshot_dir(config)
    can_split = bool(snapshot_dir) or seed_mode == "per_episode"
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
            bench_override: Dict[str, Any] = {
                "task_name": task,
                "split": split,
                "episode_offset": offset,
                "episodes_per_task": count,
                "seed": base_seed,
                "env_seed_mode": seed_mode,
            }
            if snapshot_dir:
                bench_override["scene_snapshot_dir"] = snapshot_dir
            shards.append(
                {
                    "id": f"{task}/eps={offset}-{offset + count - 1}",
                    "overrides": {"benchmark": bench_override},
                    "expected": count,
                    "_schedule_group": task,
                    "_estimated_cost": horizon,
                }
            )
    ordered = _order_shards(shards, config)
    assert_per_task_not_split(config, ordered)
    return ordered

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Coordinated RoboDojo transactions: worker config, dispatch and coverage."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable

from loongforge.evaluation.embodied.orchestrator import coordinator
from loongforge.evaluation.embodied.orchestrator.planning import Shard
from loongforge.evaluation.embodied.orchestrator.validation import read_unit_records, validate

from .planning import kit_group_units, retry_shard


def _digest(value: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def _pool_identity(benchmark: dict[str, Any]) -> dict[str, Any]:
    return {
        "task": benchmark.get("task_name"),
        "env": benchmark.get("env_cfg_type") or "arx_x5",
        "seed": int(benchmark.get("seed") or 0),
    }


def shard_config(
    config: dict[str, Any], shard: Shard, external_url: str, output_dir: str,
    gpu: int | None = None, pin_gpu: bool = False, worker_index: int | None = None,
) -> dict[str, Any]:
    """Build one original unit's config, independent of its assigned slot and attempt."""
    cfg = coordinator._shard_config(config, shard, external_url, output_dir, gpu, pin_gpu, worker_index)
    benchmark = cfg["benchmark"]
    run = cfg["run"]
    round_id = run.get("run_id") or "lf_robodojo"
    root = Path(output_dir).resolve().parent
    pool = _pool_identity(benchmark)
    spare_ids = benchmark.get("fallback_layout_ids")
    original_id = shard.get("original_id") or shard["id"]
    digest = _digest({
        **pool, "root": str(root), "shard": original_id,
        "primary": [int(i) for i in (benchmark.get("layout_ids") or [])],
        "spares": None if spare_ids is None else [int(i) for i in spare_ids],
        "offset": int(benchmark.get("episode_offset") or 0),
        "count": int(benchmark.get("eval_num") or shard["expected"]),
    })
    run["run_id"] = f"{round_id}_{digest}"
    run["layout_pool_path"] = str(root / "layout_pools" / f"{_digest({**pool, 'round': round_id})}.json")
    if kit_group_units(cfg) > 1:
        run["kit_unit_run_id"] = run["run_id"]
        run["kit_unit_output_dir"] = str(root / "kit_units" / f"unit_{digest}")
        benchmark["original_unit_id"] = original_id
    return cfg


def _completed_run_id(worker: Path) -> str | None:
    try:
        summary = json.loads((worker / "robodojo_summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (isinstance(summary, dict) and summary.get("completed") is True and
            type(summary.get("returncode")) is int and summary["returncode"] == 0):
        run_id = summary.get("run_id")
        if isinstance(run_id, str) and run_id:
            return run_id
    return None


def _unit_rows(
    output_dir: Path, index: int, shard: Shard,
) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Recognize only rows that can fill a slot of this original transaction."""
    benchmark = shard["overrides"]["benchmark"]
    task, env, seed = _pool_identity(benchmark).values()
    offset = int(benchmark.get("episode_offset") or 0)
    main = benchmark["layout_ids"]
    spares = set(benchmark.get("fallback_layout_ids") or ())
    strict = benchmark.get("fallback_layout_ids") is not None
    completed_run_id = _completed_run_id(output_dir / f"worker_{index}")
    seen_slots: set[int] = set()
    seen_layouts: set[int] = set()
    rows = []
    duplicates = []
    for row in read_unit_records(output_dir, index):
        idx = row.get("episode_idx")
        layout = row.get("layout_id")
        if type(idx) is not int or type(layout) is not int or not offset <= idx < offset + len(main):
            continue
        if (row.get("benchmark"), row.get("task_suite"), row.get("env_cfg_type"), row.get("seed")) != (
            "robodojo", task, env, seed
        ):
            continue
        planned = main[idx - offset]
        if layout != planned and layout not in spares:
            continue
        if completed_run_id and row.get("run_id") != completed_run_id:
            continue
        if row.get("skipped") and (strict or not completed_run_id or layout != planned or
                                   row.get("skip_category") not in {"unstable_layout", "physx_abandoned"}):
            continue
        if not row.get("skipped") and (row.get("planned_layout_id") != planned or
                                       type(row.get("success")) not in (int, bool) or row["success"] not in (0, 1)):
            continue
        if idx in seen_slots or layout in seen_layouts:
            duplicates.append(f"{task}/{env}/seed{seed}/layout{layout}")
            continue
        seen_slots.add(idx)
        seen_layouts.add(layout)
        rows.append({**row, "episode_id": f"{task}/{env}/seed{seed}/episode{idx}"})
    return bool(completed_run_id) and len(seen_slots) == int(shard["expected"]) and not duplicates, rows, duplicates


def unit_completed(output_dir: Path, index: int, shard: Shard) -> bool:
    """A matching set of logical slots AND an authoritative summary are required."""
    completed, _, _ = _unit_rows(output_dir, index, shard)
    return completed


def report(output_dir: Path, shards: list[Shard]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the original units and report only real episodes in the score."""
    expected = {shard["id"]: int(shard["expected"]) for shard in shards}
    rows_by_unit = []
    rejected = []
    duplicates = set()
    owners: dict[str, set[str]] = defaultdict(set)
    scored: dict[str, bool] = {}
    for index, shard in enumerate(shards):
        completed, rows, repeated = _unit_rows(output_dir, index, shard)
        if not completed:
            rejected.append(shard["id"])
        duplicates.update(repeated)
        rows_by_unit.append(rows)
        pool = _pool_identity(shard["overrides"]["benchmark"])
        for row in rows:
            actual = f"{pool['task']}/{pool['env']}/seed{pool['seed']}/layout{row['layout_id']}"
            owners[actual].add(shard["id"])
            if not row.get("skipped"):
                scored[actual] = bool(row.get("success"))
    duplicates.update(actual for actual, shards_seen in owners.items() if len(shards_seen) > 1)
    validation = validate(expected, list(expected), rows_by_unit)
    validation["completion_failed_shards"] = rejected
    if rejected or duplicates:
        validation["ok"] = False
    if duplicates:
        validation["duplicates"] = len(duplicates)
        validation["duplicate_examples"] = sorted(duplicates)[:10]
    successes = sum(scored.values())
    summary = {"n_episodes": len(scored), "successes": successes,
               "success_rate": successes / len(scored) if scored else None}
    validation.update(evaluated=len(scored), successes=successes, success_rate=summary["success_rate"])
    return validation, summary


def run_resident_batch(
    config: dict[str, Any], shards: list[Shard], indices: list[int],
    slots: list[tuple[str, int]], output_dir: Path,
    timeout_sec: float = 0.0, stagger_sec: float = 0.0, *,
    max_attempts: int | None = None,
    stats_out: dict[str, Any] | None = None,
) -> tuple[dict[int, int], list[int]]:
    """Keep one resident per slot; push retries ahead of untouched transactions."""
    from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner as runner

    pending = deque(indices)
    free = deque(range(len(slots)))
    attempts: dict[int, int] = defaultdict(int)
    attempts_by_gpu: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    attempts_by_slot: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    returncodes = {}
    cancel = threading.Event()
    sessions = [runner.ResidentKitSession(output_dir / "kit_sessions" / f"slot_{i}", cancel)
                for i in range(len(slots))]
    pool = {}
    last_launch = {}
    if max_attempts is None:
        max_attempts = coordinator.MAX_ATTEMPTS + coordinator.MAX_REPAIR_ROUNDS
    event_path = output_dir / "kit_dispatch.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    def event(kind, index, slot, **extra):
        with event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": kind, "unit_id": shards[index]["id"],
                                     "index": index, "slot": slot, "time": time.time(), **extra}) + "\n")

    def execute(index, slot, retry):
        url, gpu = slots[slot]
        shard = retry_shard(shards[index]) if retry else shards[index]
        worker = output_dir / f"worker_{index}"
        (worker / "robodojo_summary.json").unlink(missing_ok=True)
        cfg = shard_config(config, shard, url, str(worker),
                           gpu=gpu, pin_gpu=True, worker_index=index)
        args = runner._apply_config(runner.build_argparser().parse_args([]), cfg)
        if timeout_sec > 0:
            args.timeout_sec = min(float(args.timeout_sec or timeout_sec), timeout_sec)
        return runner.run_resident_unit(args, sessions[slot])

    executor = ThreadPoolExecutor(max_workers=max(1, len(slots)), thread_name_prefix="kit-slot")
    try:
        while pending or pool:
            while pending and free:
                eligible = [s for s in free if time.monotonic() - last_launch.get(slots[s][1], -float("inf"))
                            >= stagger_sec]
                if not eligible:
                    break
                index = pending[0]
                # Prefer a free alternative GPU on retry, without waiting for it.
                ready = min(eligible, key=lambda s: (
                    attempts_by_gpu[index][slots[s][1]], attempts_by_slot[index][s],
                ))
                free.remove(ready)
                pending.popleft()
                attempt = attempts[index]
                attempts[index] += 1
                attempts_by_gpu[index][slots[ready][1]] += 1
                attempts_by_slot[index][ready] += 1
                last_launch[slots[ready][1]] = time.monotonic()
                event("launch", index, ready, attempt=attempt)
                pool[executor.submit(execute, index, ready, attempt > 0)] = (index, ready)
            if not pool:
                cancel.wait(0.02)
                continue
            finished, _ = wait(pool, timeout=0.02, return_when=FIRST_COMPLETED)
            for future in finished:
                index, slot = pool.pop(future)
                free.appendleft(slot)
                try:
                    summary = future.result()
                except Exception as exc:
                    sessions[slot].close()
                    summary = {"returncode": 1, "completed": False, "error": str(exc)}
                rc = int(summary.get("returncode") or 0)
                if summary.get("completed") is not True:
                    rc = rc or 1
                returncodes[index] = rc
                event("finish", index, slot, returncode=rc, error=summary.get("error") or "")
                if rc and rc != coordinator.GAVE_UP_RETURNCODE and attempts[index] < max_attempts:
                    pending.appendleft(index)
                    event("retry", index, slot, attempt=attempts[index])
    finally:
        cancel.set()
        executor.shutdown(wait=True, cancel_futures=True)
        for session in sessions:
            session.close()
    if stats_out is not None:
        total_attempts = sum(attempts.values())
        total_retries = sum(max(0, count - 1) for count in attempts.values())
        repair_rounds_used = max(
            (max(0, count - coordinator.MAX_ATTEMPTS) for count in attempts.values()),
            default=0,
        )
        stats_out.update(
            resident_unit_attempts=total_attempts,
            resident_retries=total_retries,
            repair_rounds=repair_rounds_used,
        )
    return returncodes, sorted(index for index, rc in returncodes.items() if rc)


def run_shards(
    config: dict[str, Any], shards: list[Shard], slots: list[tuple[str, int]], output_dir: Path,
    dispatch: Callable, *, timeout_sec: float, stagger_sec: float, max_repair_rounds: int,
    stats_out: dict[str, Any] | None = None,
) -> tuple[list[int], int]:
    """Execute the original plan. The worker index is reused, including for repair."""
    indices = list(range(len(shards)))
    if kit_group_units(config) > 1:
        resident_stats: dict[str, Any] = {}
        _, failed = run_resident_batch(
            config, shards, indices, slots, output_dir, timeout_sec, stagger_sec,
            max_attempts=coordinator.MAX_ATTEMPTS + max_repair_rounds,
            stats_out=resident_stats,
        )
        if stats_out is not None:
            stats_out.update(
                resident_retries=int(resident_stats.get("resident_retries", 0)),
                resident_unit_attempts=int(resident_stats.get("resident_unit_attempts", 0)),
            )
        return failed, int(resident_stats.get("repair_rounds", 0))

    def launch_config(config, shard, url, worker, **placement):
        # Resume from official artifacts, never from a previous worker verdict.
        (Path(worker) / "robodojo_summary.json").unlink(missing_ok=True)
        return shard_config(config, shard, url, worker, **placement)

    returncodes, failed = dispatch(shards, indices, build_config=launch_config, completion=unit_completed)
    gave_up = [i for i in failed if returncodes.get(i) == coordinator.GAVE_UP_RETURNCODE]
    retryable = [i for i in failed if returncodes.get(i) != coordinator.GAVE_UP_RETURNCODE]
    repairs = 0
    while retryable and repairs < max_repair_rounds:
        retry_plan = list(shards)
        for index in retryable:
            retry_plan[index] = retry_shard(shards[index])
        returncodes, next_failed = dispatch(
            retry_plan, retryable, build_config=launch_config, completion=unit_completed
        )
        gave_up.extend(i for i in next_failed if returncodes.get(i) == coordinator.GAVE_UP_RETURNCODE)
        retryable = [i for i in next_failed if returncodes.get(i) != coordinator.GAVE_UP_RETURNCODE]
        repairs += 1
    return sorted(set(gave_up) | set(retryable)), repairs

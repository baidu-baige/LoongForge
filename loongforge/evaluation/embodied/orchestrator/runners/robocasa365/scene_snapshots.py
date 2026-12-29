# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Scene RNG snapshots for RoboCasa365 ``per_task`` seeding.

In official ``per_task`` mode a task environment is seeded once and reused across
sequential ``env.reset()`` calls. Episode-level sharding across worker processes
would otherwise replay the first scenes on every shard.

This module records ``env.unwrapped.env.rng.bit_generator.state`` plus
``np.random`` and Python ``random`` immediately before each reset, letting any
worker process jump directly to ``episode_idx`` and reproduce sequential scenes
bit-identically.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import multiprocessing as mp
import os
import pickle
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

SNAPSHOT_VERSION = 1


def robocasa365_snapshot_filename(split: str, task_name: str, seed: int) -> str:
    """Stable file name for one RoboCasa365 task's snapshot list."""
    return f"robocasa365__{split}__{task_name}__seed{seed}.pkl"


def robocasa365_snapshot_path(
    directory: str | Path, split: str, task_name: str, seed: int
) -> Path:
    """Path of one RoboCasa365 task's snapshot file."""
    return Path(directory) / robocasa365_snapshot_filename(split, task_name, seed)


def _extract_robocasa365_rng(env: Any) -> Any:
    """Return the underlying RoboCasa Kitchen ``np.random.Generator`` object."""
    inner = getattr(env, "unwrapped", env)
    k_env = getattr(inner, "env", inner)
    rng = getattr(k_env, "rng", None)
    if rng is None:
        raise AttributeError(
            f"RoboCasa365 environment {type(k_env).__name__} has no .rng attribute"
        )
    return rng


def dump_robocasa365_snapshots(
    env_factory: Callable[[], Any],
    episodes: int,
    path: str | Path,
    reset: Callable[[Any], Any] | None = None,
    close: Callable[[Any], Any] | None = None,
) -> Dict[str, Any]:
    """Record pre-reset RNG states for ``episodes`` sequential RoboCasa365 resets."""
    env = env_factory()
    do_reset = reset or (lambda e: e.reset())
    env_rng_states: List[Any] = []
    np_states: List[Any] = []
    py_states: List[Any] = []
    try:
        for _ in range(int(episodes)):
            rng = _extract_robocasa365_rng(env)
            env_rng_states.append(copy.deepcopy(rng.bit_generator.state))
            np_states.append(np.random.get_state())
            py_states.append(random.getstate())
            do_reset(env)
    finally:
        if close is not None:
            close(env)
        else:
            try:
                inner = getattr(env, "unwrapped", env)
                if hasattr(inner, "env") and hasattr(inner.env, "close"):
                    inner.env.close()
                if hasattr(env, "close"):
                    env.close()
            except Exception:
                pass
    payload = {
        "version": SNAPSHOT_VERSION,
        "benchmark": "robocasa365",
        "env_rng": env_rng_states,
        "np": np_states,
        "py": py_states,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(out)
    loaded_env, loaded_np, loaded_py = load_robocasa365_snapshots(out)
    if (
        len(loaded_env) != int(episodes)
        or len(loaded_np) != int(episodes)
        or len(loaded_py) != int(episodes)
    ):
        raise RuntimeError(
            f"{out}: wrote {len(loaded_env)} states but {episodes} were requested"
        )
    return {
        "path": str(out),
        "episodes": int(episodes),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def load_robocasa365_snapshots(
    path: str | Path,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """Load ``(env_rng_states, np_states, py_states)`` from a RoboCasa365 snapshot file."""
    payload = pickle.loads(Path(path).read_bytes())
    if payload.get("version") != SNAPSHOT_VERSION:
        raise ValueError(
            f"unsupported scene snapshot version: {payload.get('version')!r} in {path}"
        )
    if "env_rng" not in payload:
        raise ValueError(f"snapshot file {path} is missing RoboCasa365 env_rng states")
    return payload["env_rng"], payload["np"], payload["py"]


def apply_robocasa365_snapshot(
    env: Any, env_rng_state: Any, np_state: Any, py_state: Any
) -> None:
    """Restore RoboCasa365 RNG states captured immediately before an episode reset."""
    rng = _extract_robocasa365_rng(env)
    rng.bit_generator.state = copy.deepcopy(env_rng_state)
    np.random.set_state(np_state)
    random.setstate(py_state)


def _robocasa365_env_factory(
    task_name: str, split: str, seed: int, gpu_id: str = ""
) -> Callable[[], Any]:
    """Build the zero-arg RoboCasa365 env factory matching ``robocasa365_runner``."""
    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365_runner import (
        _apply_sim_cpu_threads,
        _make_gym_env,
    )

    def factory() -> Any:
        _apply_sim_cpu_threads(1)
        if gpu_id:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
        np.random.seed(int(seed))
        random.seed(int(seed))
        return _make_gym_env(
            task_name=task_name,
            split=split,
            seed=int(seed),
            enable_render=True,
            cuda_visible_devices=str(gpu_id),
        )

    return factory


def plan_robocasa365_jobs(
    tasks: List[str],
    split: str,
    seed: int,
    episodes: int,
    out: str,
    gpus: str = "",
) -> List[Tuple[str, str, int, int, str, str]]:
    """Expand RoboCasa365 tasks into independent snapshot jobs with round-robin EGL GPUs."""
    gpu_list = [g.strip() for g in str(gpus or "").split(",") if g.strip()]
    jobs: List[Tuple[str, str, int, int, str, str]] = []
    for idx, task_name in enumerate(tasks):
        gpu_id = gpu_list[idx % len(gpu_list)] if gpu_list else ""
        jobs.append(
            (str(split), str(task_name), int(seed), int(episodes), str(out), gpu_id)
        )
    return jobs


def generate_one_robocasa365(
    job: Tuple[str, str, int, int, str, str],
    make_env: Callable[[], Any] | None = None,
) -> Dict[str, Any]:
    """Generate and verify one RoboCasa365 task's snapshot file."""
    split, task_name, seed, episodes, out, gpu_id = job
    if make_env is None:
        make_env = _robocasa365_env_factory(task_name, split, seed, gpu_id=gpu_id)
    target = robocasa365_snapshot_path(out, split, task_name, seed)
    info = dump_robocasa365_snapshots(make_env, episodes, target)
    info.update({"suite": f"robocasa365/{split}", "task": task_name, "seed": seed})
    return info


def _run_robocasa365_job(
    job: Tuple[str, str, int, int, str, str],
    make_env: Callable[[], Any] | None = None,
) -> Dict[str, Any]:
    """Pool entry point for RoboCasa365 snapshot generation."""
    try:
        return {"ok": True, **generate_one_robocasa365(job, make_env=make_env)}
    except Exception as error:  # noqa: BLE001 - reported in the summary
        split, task_name = job[0], job[1]
        return {
            "ok": False,
            "suite": f"robocasa365/{split}",
            "task": task_name,
            "error": f"{type(error).__name__}: {error}",
        }


def _report(result: Dict[str, Any], index: int, total: int) -> None:
    """Print one task's progress line (success or failure)."""
    if result["ok"]:
        print(
            f"[{index}/{total}] {result['suite']} task {result['task']}: "
            f"{result['episodes']} snapshots -> {result['path']} "
            f"(sha256={result['sha256'][:12]})",
            flush=True,
        )
    else:
        print(
            f"[{index}/{total}] FAILED {result['suite']} task {result['task']}: {result['error']}",
            flush=True,
        )


def main() -> None:
    """Generate bit-exact pre-reset RNG snapshots for RoboCasa365 tasks."""
    from loongforge.evaluation.embodied.adapters.robocasa365 import (
        resolve_robocasa365_tasks,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Record the pre-reset RNG state of every RoboCasa365 episode so a "
            "per_task run can be sharded by episode (see benchmark.scene_snapshot_dir)."
        )
    )
    parser.add_argument(
        "--benchmark",
        default="robocasa365",
        choices=["robocasa365"],
        help="kept for CLI compatibility (always robocasa365)",
    )
    parser.add_argument(
        "--tasks",
        default="target50",
        help="RoboCasa365 task preset (e.g. target50) or comma-separated task names",
    )
    parser.add_argument(
        "--split",
        default="pretrain",
        choices=["pretrain", "target", "all"],
        help="RoboCasa365 split (default: pretrain)",
    )
    parser.add_argument(
        "--gpus",
        default="",
        help="comma-separated EGL GPU ids for parallel workers, e.g. 0,1,2,3,4,5,6,7",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="snapshots per task; must be >= benchmark.episodes_per_task",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel task workers (default 1 = serial)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="output directory for snapshot files",
    )
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")

    raw_tasks = [t.strip() for t in str(args.tasks or "").split(",") if t.strip()]
    task_arg: Any = raw_tasks[0] if len(raw_tasks) == 1 else raw_tasks
    tasks = resolve_robocasa365_tasks(task_arg)
    if not tasks:
        parser.error("no RoboCasa365 task to snapshot")

    rc_jobs = plan_robocasa365_jobs(
        tasks, args.split, args.seed, args.episodes, args.out, gpus=args.gpus
    )
    if args.jobs > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(args.jobs, len(rc_jobs))) as pool:
            results = []
            for index, result in enumerate(
                pool.imap_unordered(_run_robocasa365_job, rc_jobs), start=1
            ):
                results.append(result)
                _report(result, index, len(rc_jobs))
    else:
        results = [_run_robocasa365_job(job) for job in rc_jobs]
        for index, result in enumerate(results, start=1):
            _report(result, index, len(rc_jobs))

    failed = [r for r in results if not r["ok"]]
    if failed:
        raise SystemExit(
            f"{len(failed)}/{len(results)} snapshot jobs failed; rerun to complete"
        )


if __name__ == "__main__":
    main()

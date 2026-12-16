# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Scene RNG snapshots for ``per_task`` seeding (LIBERO & RoboCasa365).

In official ``per_task`` mode the env is seeded once and reused, so the scene an
episode sees depends on the *number of resets already performed in that process*.
That makes episode-level sharding incorrect: every shard would replay the first
scenes. This module records the RNG state just before each reset and lets a
worker restore the right state before its own reset, so any episode can run in
any process.

- LIBERO: captures ``np.random`` and Python ``random`` (~2.5 KB/episode).
- RoboCasa365: captures ``env.unwrapped.env.rng.bit_generator.state`` plus
  ``np.random`` and Python ``random`` so episode-level sharding reproduces
  sequential ``env.reset()`` scenes bit-identically.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import pickle
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

SNAPSHOT_VERSION = 1


def snapshot_filename(suite: str, task_id: int, seed: int) -> str:
    """Stable file name for one LIBERO task's snapshot list."""
    return f"{suite}__task{task_id}__seed{seed}.pkl"


def snapshot_path(directory: str | Path, suite: str, task_id: int, seed: int) -> Path:
    """Path of one LIBERO task's snapshot file."""
    return Path(directory) / snapshot_filename(suite, task_id, seed)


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
        raise AttributeError(f"RoboCasa365 environment {type(k_env).__name__} has no .rng attribute")
    return rng


def dump_snapshots(
    env_factory: Callable[[], Any],
    episodes: int,
    path: str | Path,
    reset: Callable[[Any], Any] | None = None,
) -> Dict[str, Any]:
    """Record the RNG state before each of ``episodes`` LIBERO resets.

    ``env_factory`` must create and seed the env exactly like the runner does
    (create -> seed -> return). ``reset`` defaults to ``env.reset()``; tests can
    inject a cheap consumer instead of a real simulation.
    """
    env = env_factory()
    do_reset = reset or (lambda e: e.reset())
    np_states: List[Any] = []
    py_states: List[Any] = []
    for _ in range(int(episodes)):
        np_states.append(np.random.get_state())
        py_states.append(random.getstate())
        do_reset(env)
    payload = {"version": SNAPSHOT_VERSION, "np": np_states, "py": py_states}
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(out)
    return {
        "path": str(out),
        "episodes": int(episodes),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def load_snapshots(path: str | Path) -> Tuple[List[Any], List[Any]]:
    """Load ``(np_states, py_states)`` from a LIBERO snapshot file."""
    payload = pickle.loads(Path(path).read_bytes())
    if payload.get("version") != SNAPSHOT_VERSION:
        raise ValueError(f"unsupported scene snapshot version: {payload.get('version')!r} in {path}")
    return payload["np"], payload["py"]


def apply_snapshot(np_state: Any, py_state: Any) -> None:
    """Restore the LIBERO RNG states captured before an episode's reset."""
    np.random.set_state(np_state)
    random.setstate(py_state)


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
    if len(loaded_env) != int(episodes) or len(loaded_np) != int(episodes) or len(loaded_py) != int(episodes):
        raise RuntimeError(f"{out}: wrote {len(loaded_env)} states but {episodes} were requested")
    return {
        "path": str(out),
        "episodes": int(episodes),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }


def load_robocasa365_snapshots(path: str | Path) -> Tuple[List[Any], List[Any], List[Any]]:
    """Load ``(env_rng_states, np_states, py_states)`` from a RoboCasa365 snapshot file."""
    payload = pickle.loads(Path(path).read_bytes())
    if payload.get("version") != SNAPSHOT_VERSION:
        raise ValueError(f"unsupported scene snapshot version: {payload.get('version')!r} in {path}")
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


def _libero_env_factory(suite_name: str, task_id: int, seed: int, resolution: int) -> Callable[[], Any]:
    """Build the zero-arg env factory the runner would use (imports libero lazily).

    Importing here keeps ``import scene_snapshots`` free of the LIBERO/MuJoCo
    stack, so the planning unit tests can exercise this module without it.
    """
    from libero.libero import benchmark as libero_benchmark

    from loongforge.evaluation.embodied.orchestrator.runners.libero_runner import _get_libero_env

    task = libero_benchmark.get_benchmark_dict()[suite_name]().get_task(task_id)

    def factory() -> Any:
        env, _ = _get_libero_env(task, resolution, seed)
        return env

    return factory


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


def _libero_n_tasks(suite_name: str) -> int:
    """Task count of a suite (imports LIBERO lazily)."""
    from libero.libero import benchmark as libero_benchmark

    suites = libero_benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise SystemExit(f"unknown LIBERO suite {suite_name!r}; available: {sorted(suites)}")
    return int(suites[suite_name]().n_tasks)


def plan_jobs(
    suites: List[str],
    task: int,
    seed: int,
    episodes: int,
    resolution: int,
    out: str,
    n_tasks: Callable[[str], int] | None = None,
) -> List[Tuple[str, int, int, int, int, str]]:
    """Expand ``(--suites, --task)`` into one LIBERO job per ``(suite, task_id)``.

    Each job writes its own ``{suite}__task{k}__seed{seed}.pkl``, so jobs are
    fully independent and can run in any order / in parallel. ``n_tasks`` is
    injectable for tests; production resolves it from LIBERO.
    """
    if n_tasks is None:
        n_tasks = _libero_n_tasks
    jobs: List[Tuple[str, int, int, int, int, str]] = []
    for suite_name in suites:
        if not suite_name:
            continue
        ids = [int(task)] if task >= 0 else list(range(n_tasks(suite_name)))
        jobs.extend(
            (suite_name, task_id, int(seed), int(episodes), int(resolution), str(out))
            for task_id in ids
        )
    return jobs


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
        jobs.append((str(split), str(task_name), int(seed), int(episodes), str(out), gpu_id))
    return jobs


def generate_one(
    job: Tuple[str, int, int, int, int, str],
    make_env: Callable[[], Any] | None = None,
) -> Dict[str, Any]:
    """Generate and verify one LIBERO task's snapshot file.

    ``make_env`` is injectable for tests; production resolves it from LIBERO.
    The file is read back so a truncated write fails here instead of during the
    evaluation run (``has N states but episode_idx=...``).
    """
    suite_name, task_id, seed, episodes, resolution, out = job
    if make_env is None:
        make_env = _libero_env_factory(suite_name, task_id, seed, resolution)
    target = snapshot_path(out, suite_name, task_id, seed)
    info = dump_snapshots(make_env, episodes, target)
    np_states, py_states = load_snapshots(target)
    if len(np_states) != episodes or len(py_states) != episodes:
        raise RuntimeError(
            f"{target}: wrote {len(np_states)} states but {episodes} were requested"
        )
    info.update({"suite": suite_name, "task": task_id, "seed": seed})
    return info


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


def _run_job(
    job: Tuple[str, int, int, int, int, str],
    make_env: Callable[[], Any] | None = None,
) -> Dict[str, Any]:
    """Pool entry point: never raises, so one bad task does not hide the rest."""
    try:
        return {"ok": True, **generate_one(job, make_env=make_env)}
    except Exception as error:  # noqa: BLE001 - reported in the summary
        suite_name, task_id = job[0], job[1]
        return {"ok": False, "suite": suite_name, "task": task_id, "error": f"{type(error).__name__}: {error}"}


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
            f"[snapshots] [{index:3d}/{total}] {result['suite']}/task={result['task']} "
            f"n={result['episodes']} -> {result['path']} ({result['sha256'][:12]})",
            flush=True,
        )
    else:
        print(
            f"[snapshots] [{index:3d}/{total}] FAILED {result['suite']}/task={result['task']}: "
            f"{result['error']}",
            flush=True,
        )


def main() -> None:
    """Generate snapshots for LIBERO suites or RoboCasa365 tasks."""
    parser = argparse.ArgumentParser(
        description="Record the pre-reset RNG state of every episode so a "
        "per_task run can be sharded by episode (see benchmark.scene_snapshot_dir)."
    )
    parser.add_argument(
        "--benchmark",
        default="libero",
        choices=["libero", "robocasa365"],
        help="target benchmark family (default: libero)",
    )
    parser.add_argument("--suite", default="libero_10", help="LIBERO single suite (kept for compatibility)")
    parser.add_argument("--suites", default="", help="LIBERO comma-separated suites, e.g. libero_10,libero_object")
    parser.add_argument("--task", type=int, default=-1, help="LIBERO task id (-1 = every task in the suite)")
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
        help="RoboCasa365 comma-separated EGL GPU ids for parallel workers, e.g. 0,1,2,3,4,5,6,7",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--episodes",
        type=int,
        default=50,
        help="snapshots per task; must be >= benchmark.episodes_per_task",
    )
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--jobs", type=int, default=1, help="parallel task workers (default 1 = serial)")
    parser.add_argument("--out", required=True, help="output directory for snapshot files")
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")

    if args.benchmark == "robocasa365":
        from loongforge.evaluation.embodied.adapters.robocasa365 import resolve_robocasa365_tasks

        raw_tasks = [t.strip() for t in str(args.tasks or "").split(",") if t.strip()]
        task_arg: Any = raw_tasks[0] if len(raw_tasks) == 1 else raw_tasks
        tasks = resolve_robocasa365_tasks(task_arg)
        if not tasks:
            parser.error("no RoboCasa365 task to snapshot")
        rc_jobs = plan_robocasa365_jobs(
            tasks, args.split, args.seed, args.episodes, args.out, gpus=args.gpus
        )
        if args.jobs > 1:
            import multiprocessing as mp

            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(args.jobs, len(rc_jobs))) as pool:
                results = []
                for index, result in enumerate(pool.imap_unordered(_run_robocasa365_job, rc_jobs), start=1):
                    results.append(result)
                    _report(result, index, len(rc_jobs))
        else:
            results = [_run_robocasa365_job(job) for job in rc_jobs]
            for index, result in enumerate(results, start=1):
                _report(result, index, len(rc_jobs))
    else:
        suites = [name.strip() for name in (args.suites or args.suite).split(",") if name.strip()]
        if not suites:
            parser.error("no suite given")
        jobs = plan_jobs(suites, args.task, args.seed, args.episodes, args.resolution, args.out)
        if not jobs:
            parser.error("no task to snapshot")

        # Suite objects live in the child processes: one task per process keeps the
        # MuJoCo/osmesa state isolated, exactly like running the CLI per task.
        if args.jobs > 1:
            from multiprocessing import Pool

            with Pool(processes=min(args.jobs, len(jobs))) as pool:
                results = []
                for index, result in enumerate(pool.imap_unordered(_run_job, jobs), start=1):
                    results.append(result)
                    _report(result, index, len(jobs))
        else:
            results = [_run_job(job) for job in jobs]
            for index, result in enumerate(results, start=1):
                _report(result, index, len(jobs))

    failed = [result for result in results if not result["ok"]]
    print(f"[snapshots] {len(results) - len(failed)}/{len(results)} tasks written to {args.out}")
    if failed:
        names = ", ".join(f"{result['suite']}/task={result['task']}" for result in failed)
        print(f"[snapshots] {len(failed)} failed (see the lines above): {names}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

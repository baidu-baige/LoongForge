# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Rewarder job preparation and execution through the upstream CLIs."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, suppress
import json
import os
from pathlib import Path
import signal
import subprocess
from typing import Any

from contracts.jobs import ScoreJob
from steps import write_json_atomic, write_jsonl_atomic
from steps.config import WorkspaceConfig
from steps.scheduling import allocate, estimate_dense_windows
from steps.upstream import REWARDER_MODULES, check_rewarder_gpu, runtime_env

_SHARD_KEYS = {"output_file", "log_file", "ids", "command"}


def _cost(mode: str, job: ScoreJob) -> float:
    """Estimate relative GPU time of one job for shard balancing."""
    if mode == "dense":
        return estimate_dense_windows(
            job.metadata.get("duration_s"),
            job.metadata.get("fps"),
        )
    return 1.0


def prepare_rewarder_plan(
    config: WorkspaceConfig,
    jobs: list[ScoreJob],
    run_dir: Path,
    *,
    mode: str,
    shard_count: int = 1,
    strategy: str = "lpt",
    with_rationale: bool = False,
    frame_scores: bool = False,
) -> dict[str, Any]:
    """Write per-shard upstream Rewarder job files and ``plan.json``; run nothing.

    Args:
        config: Workspace paths, Rewarder interpreter and model.
        jobs: Score jobs to distribute.
        run_dir: Directory that receives ``jobs/``, ``<mode>/``, ``logs/`` and ``plan.json``.
        mode: ``outcome`` or ``dense``.
        shard_count: Number of shards, one upstream process each.
        strategy: Sharding strategy, see ``steps.scheduling.STRATEGIES``.
        with_rationale: Pass ``--with-rationale`` to Outcome scoring.
        frame_scores: Pass ``--frame-scores`` to Dense scoring.

    Returns:
        The plan written to ``plan.json``.
    """
    if mode not in REWARDER_MODULES:
        raise ValueError("mode must be outcome or dense")
    if not jobs:
        raise ValueError("jobs must not be empty")
    run_dir = run_dir.expanduser().resolve()
    shards = allocate(jobs, shard_count, lambda job: _cost(mode, job), strategy=strategy)
    jobs_dir = run_dir / "jobs"
    outputs_dir = run_dir / mode
    logs_dir = run_dir / "logs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    model = config.rewarder_model

    plan: dict[str, Any] = {
        "schema_version": "flora_rewarder_plan_v1",
        "mode": mode,
        "model": model,
        "upstream_repo": str(config.upstream_repo),
        "strategy": strategy,
        "shards": [],
    }
    for shard_index, shard_jobs in enumerate(shards):
        job_path = jobs_dir / f"gpu{shard_index}.jsonl"
        output_path = outputs_dir / f"gpu{shard_index}.jsonl"
        log_path = logs_dir / f"gpu{shard_index}.log"
        write_jsonl_atomic(job_path, (job.upstream_row(jobs_dir) for job in shard_jobs))
        # -B: the process runs inside the upstream checkout and must not write __pycache__ there.
        command = [
            str(config.rewarder_python),
            "-B",
            "-m",
            REWARDER_MODULES[mode],
            "--jobs",
            str(job_path),
            "--output",
            str(output_path),
            "--model",
            model,
        ]
        if mode == "outcome" and with_rationale:
            command.append("--with-rationale")
        if mode == "dense" and frame_scores:
            command.append("--frame-scores")
        plan["shards"].append({
            "shard": shard_index,
            "jobs": len(shard_jobs),
            "cost": round(sum(_cost(mode, job) for job in shard_jobs), 3),
            "job_file": str(job_path),
            "output_file": str(output_path),
            "log_file": str(log_path),
            "ids": [job.episode_id for job in shard_jobs],
            "command": command,
            "source_starts_s": {
                job.episode_id: job.source_start_s for job in shard_jobs
            },
        })
    write_json_atomic(run_dir / "plan.json", plan)
    return plan


def _raise_on_sigterm(signum: int, frame: Any) -> None:
    """Turn SIGTERM into SystemExit so the cleanup path runs."""
    raise SystemExit(128 + signum)


def _signal_group(process: subprocess.Popen, signum: int) -> None:
    """Signal the process group of ``process``, which also holds vLLM engine workers."""
    # The group is already gone when every member has exited.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signum)


def _stop(processes: list[subprocess.Popen]) -> None:
    """Terminate running shard process groups, escalating to SIGKILL after 30 s."""
    for process in processes:
        if process.poll() is None:
            _signal_group(process, signal.SIGTERM)
    for process in processes:
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _signal_group(process, signal.SIGKILL)
            process.wait()


def _command_file(output: Path) -> Path:
    """Sidecar recording the planned command that produced ``output``."""
    return output.with_name(output.name + ".command.json")


def _recorded_command(output: Path) -> list[str] | None:
    try:
        command = json.loads(_command_file(output).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return command if isinstance(command, list) else None


def _completed_output(path: Path, expected_ids: list[str]) -> bool:
    """Return True when ``path`` has exactly one valid JSON record per expected id."""
    if not path.is_file():
        return False
    try:
        ids = [
            json.loads(line).get("id")
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (ValueError, AttributeError):
        return False
    return Counter(ids) == Counter(expected_ids)


def execute_rewarder_plan(
    config: WorkspaceConfig,
    plan: dict[str, Any],
    *,
    resume: bool = True,
    overwrite: bool = False,
    gpu_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Run one upstream Rewarder process per unfinished shard and wait for all of them.

    Must be called from the main thread: it installs a SIGTERM handler so that
    a terminated run also stops its shard processes.

    Args:
        config: Workspace paths and offline mode.
        plan: Plan returned by ``prepare_rewarder_plan``.
        resume: Skip shards whose output has the planned ids and was produced by
            the planned command (same model and flags).
        overwrite: Rerun shards with existing or partial output.
        gpu_ids: One distinct CUDA device per shard; required for more than one shard.

    Returns:
        Counts of executed and skipped shards.

    Raises:
        ValueError: The plan or ``gpu_ids`` is invalid.
        FileExistsError: Output exists and ``overwrite`` is not set.
        RuntimeError: A GPU check or a shard failed.
    """
    shards = plan.get("shards") if isinstance(plan, dict) else None
    if not isinstance(shards, list) or not shards or not all(
        isinstance(shard, dict) and _SHARD_KEYS <= shard.keys() for shard in shards
    ):
        raise ValueError("plan has no valid shards; regenerate it with `plan` or `run-score`")
    if gpu_ids is None and len(shards) > 1:
        # Every shard would otherwise start vLLM on the same default device.
        raise ValueError("--gpu-ids is required when running more than one shard")
    if gpu_ids is not None and len(gpu_ids) != len(shards):
        raise ValueError("--gpu-ids count must match number of shards")
    if gpu_ids is not None and len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("--gpu-ids must not repeat a GPU")
    to_launch = []
    for index, shard in enumerate(shards):
        output = Path(shard["output_file"])
        if (
            resume
            and _completed_output(output, shard["ids"])
            and _recorded_command(output) == shard["command"]
        ):
            continue
        if output.exists() and not overwrite:
            raise FileExistsError(
                f"output does not match the plan (ids, model or flags changed): {output}; "
                "pass --overwrite to rerun"
            )
        partial = output.with_suffix(output.suffix + ".partial")
        if partial.exists():
            if not overwrite:
                raise FileExistsError(
                    f"partial output from a failed run exists: {partial}; inspect it or pass --overwrite"
                )
            partial.unlink()
        to_launch.append((index, shard, partial, output))

    env = runtime_env(config, os.environ)
    shard_envs = {}
    for index, *_ in to_launch:
        shard_envs[index] = dict(env)
        if gpu_ids is not None:
            shard_envs[index]["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[index])
        check_rewarder_gpu(config, shard_envs[index])
    failures = []
    # SIGTERM (e.g. from a job scheduler) must also stop child GPU processes.
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_on_sigterm)
    with ExitStack() as stack:
        stack.callback(signal.signal, signal.SIGTERM, previous_sigterm)
        running = []
        try:
            for index, shard, partial, output in to_launch:
                command = list(shard["command"])
                command[command.index("--output") + 1] = str(partial)
                log = stack.enter_context(Path(shard["log_file"]).open("a", encoding="utf-8"))
                # A new session gives each shard its own process group, so cleanup
                # reaches vLLM workers; Ctrl-C reaches them through the except below.
                process = subprocess.Popen(
                    command,
                    cwd=str(config.upstream_repo),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=shard_envs[index],
                    start_new_session=True,
                )
                running.append((index, shard, partial, output, process))
            for index, shard, partial, output, process in running:
                code = process.wait()
                # Reap engine workers that outlived the shard's main process.
                _signal_group(process, signal.SIGKILL)
                if code != 0:
                    failures.append({"shard": index, "returncode": code, "log": shard["log_file"]})
                elif not _completed_output(partial, shard["ids"]):
                    failures.append({"shard": index, "returncode": code, "log": shard["log_file"],
                                     "error": "output does not contain one valid JSON line per job"})
                else:
                    os.replace(partial, output)
                    # Written after the output: a crash in between leaves no
                    # record, which makes the next run require --overwrite.
                    write_json_atomic(_command_file(output), shard["command"])
        except BaseException:
            # Do not leave GPU jobs running when a launch fails or the user interrupts;
            # a second SIGTERM must not cut this cleanup short.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            _stop([process for *_, process in running])
            raise
    if failures:
        raise RuntimeError(f"Rewarder shards failed: {json.dumps(failures, ensure_ascii=False)}")
    return {"executed": len(to_launch), "skipped": len(shards) - len(to_launch)}

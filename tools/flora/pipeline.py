# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""High-level orchestration for FLORA annotation and scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from adapters import get_dataset_profile, load_annotation_jobs, load_score_jobs
from contracts.jobs import AnnotationJob
from steps import write_json_atomic, write_jsonl_atomic
from steps.config import WorkspaceConfig
from steps.rewarder import execute_rewarder_plan, prepare_rewarder_plan
from steps.scheduling import allocate


def plan_annotation(
    manifest: Path,
    *,
    dataset: str,
    video_root: Path | None,
    output_dir: Path,
    shard_count: int = 1,
    strategy: str = "lpt",
    profile_override: str | None = None,
    task_as_instruction: bool = False,
) -> dict[str, Any]:
    """Write per-shard job files for upstream ``captioner/infer.py --input-jsonl`` and ``plan.json``.

    ``run-annotation`` does not read these files; they serve runs of the upstream CLI.

    Args:
        manifest: JSONL manifest of episodes.
        dataset: Dataset adapter name or alias.
        video_root: Directory holding ``<id>.mp4`` for rows without a ``video`` field.
        output_dir: Receives ``jobs/gpu<N>.jsonl`` and ``plan.json``.
        shard_count: Number of job files.
        strategy: Sharding strategy, see ``steps.scheduling.STRATEGIES``.
        profile_override: Annotation profile for every row.
        task_as_instruction: Use the task text when a row has no instruction.

    Returns:
        The plan written to ``plan.json``.
    """
    manifest = manifest.expanduser().resolve()
    profile = get_dataset_profile(dataset)
    jobs = load_annotation_jobs(
        manifest,
        profile,
        profile_override=profile_override,
        video_root=video_root,
        task_as_instruction=task_as_instruction,
    )

    def cost(job: AnnotationJob) -> float:
        """Balance shards by video duration when the manifest provides it."""
        return float(job.metadata.get("duration_s") or 1.0)

    shards = allocate(jobs, shard_count, cost, strategy=strategy)
    output_dir = output_dir.expanduser().resolve()
    jobs_dir = output_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": "flora_annotation_plan_v1",
        "dataset": profile.name,
        "manifest": str(manifest),
        "strategy": strategy,
        "shards": [],
    }
    for index, shard_jobs in enumerate(shards):
        job_file = jobs_dir / f"gpu{index}.jsonl"
        # Upstream resolves job paths relative to the job file, not the manifest.
        write_jsonl_atomic(job_file, (job.upstream_row(jobs_dir) for job in shard_jobs))
        plan["shards"].append({
            "shard": index,
            "jobs": len(shard_jobs),
            "cost": round(sum(cost(job) for job in shard_jobs), 3),
            "job_file": str(job_file),
            "ids": [job.episode_id for job in shard_jobs],
            "source_starts_s": {job.episode_id: job.source_start_s for job in shard_jobs},
        })
    write_json_atomic(output_dir / "plan.json", plan)
    return plan


def plan_score(
    config: WorkspaceConfig,
    manifest: Path,
    *,
    mode: str,
    dataset: str,
    video_root: Path | None,
    output_dir: Path,
    shard_count: int = 1,
    strategy: str = "lpt",
    with_rationale: bool = False,
    frame_scores: bool = False,
) -> dict[str, Any]:
    """Load score jobs from ``manifest`` and write the Rewarder plan.

    Args:
        config: Workspace paths, Rewarder interpreter and model.
        manifest: JSONL manifest of episodes.
        mode: ``outcome`` or ``dense``.
        dataset: Dataset adapter name or alias.
        video_root: Directory holding ``<id>.mp4`` for rows without a ``video`` field.
        output_dir: Run directory passed to ``prepare_rewarder_plan``.
        shard_count: Number of shards.
        strategy: Sharding strategy, see ``steps.scheduling.STRATEGIES``.
        with_rationale: Pass ``--with-rationale`` to Outcome scoring.
        frame_scores: Pass ``--frame-scores`` to Dense scoring.

    Returns:
        The plan written to ``plan.json``.
    """
    jobs = load_score_jobs(manifest, get_dataset_profile(dataset), video_root=video_root)
    return prepare_rewarder_plan(
        config,
        jobs,
        output_dir,
        mode=mode,
        shard_count=shard_count,
        strategy=strategy,
        with_rationale=with_rationale,
        frame_scores=frame_scores,
    )


def run_score(
    config: WorkspaceConfig,
    manifest: Path,
    *,
    mode: str,
    dataset: str,
    video_root: Path | None,
    output_dir: Path,
    shard_count: int,
    strategy: str = "lpt",
    execute: bool = False,
    resume: bool = True,
    overwrite: bool = False,
    gpu_ids: list[int] | None = None,
    with_rationale: bool = False,
    frame_scores: bool = False,
) -> dict[str, Any]:
    """Plan Rewarder jobs and, with ``execute``, run them.

    Args:
        config: Workspace paths, Rewarder interpreter and model.
        manifest: JSONL manifest of episodes.
        mode: ``outcome`` or ``dense``.
        dataset: Dataset adapter name or alias.
        video_root: Directory holding ``<id>.mp4`` for rows without a ``video`` field.
        output_dir: Run directory for jobs, outputs, logs and ``plan.json``.
        shard_count: Number of shards, one upstream process each.
        strategy: Sharding strategy, see ``steps.scheduling.STRATEGIES``.
        execute: Launch the shards; otherwise only plan.
        resume: Skip shards whose output already matches the plan.
        overwrite: Rerun shards with existing or partial output.
        gpu_ids: One distinct CUDA device per shard.
        with_rationale: Pass ``--with-rationale`` to Outcome scoring.
        frame_scores: Pass ``--frame-scores`` to Dense scoring.

    Returns:
        The plan path and, with ``execute``, the execution summary.
    """
    plan = plan_score(
        config,
        manifest,
        mode=mode,
        dataset=dataset,
        video_root=video_root,
        output_dir=output_dir,
        shard_count=shard_count,
        strategy=strategy,
        with_rationale=with_rationale,
        frame_scores=frame_scores,
    )
    result = {"planned": True, "plan": str(output_dir.expanduser().resolve() / "plan.json")}
    if execute:
        result["execution"] = execute_rewarder_plan(
            config, plan, resume=resume, overwrite=overwrite, gpu_ids=gpu_ids
        )
    return result

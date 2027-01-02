# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Stage-cached TempSeg -> Captioner execution.

Upstream ``DataEnginePipeline.annotate`` loads TempSeg and Captioner for each
video.  This adapter keeps the tested upstream functions but runs two stages:
all TempSeg work with one loaded model, then all Captioner work with one loaded
model.  TempSeg boundaries are persisted before captioning so failed or partial
runs can resume without recomputing segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Iterable

from contracts.jobs import AnnotationJob
from steps import file_sha256, write_json_atomic
from steps.config import WorkspaceConfig
from steps.upstream import check_annotation_gpu, load_annotation_modules
from steps.validate import (
    ANNOTATION_SCHEMA,
    TEMPSEG_SCHEMA,
    validate_annotation_record,
    validate_segmentation_consistency,
    validate_tempseg_record,
)


logger = logging.getLogger(__name__)

STAGES = ("all", "tempseg", "captioner")
UPSTREAM_SOURCE_CLOCK = (
    "seconds relative to the first native source presentation timestamp"
)


@dataclass
class PreparedInputs:
    """Probed upstream videos by camera role, with the canonical upstream profile."""

    videos: dict[str, Any]
    canonical_profile: str


class _StageSession:
    """Keep the last loaded model across videos.

    Upstream ``Session.load`` reloads weights on every call, and
    ``pipeline.segment``/``caption_*`` call it once per video.  Wrapping the
    session (instead of patching the upstream class) keeps one load per stage.
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self._kind: str | None = None
        self._loaded: Any = None

    def load(self, kind: str) -> Any:
        """Return the loaded ``kind`` model, loading it only when the kind changes."""
        if kind != self._kind:
            # Drop the previous model first; otherwise upstream close() cannot
            # free its GPU memory before the next model loads.
            self._kind = self._loaded = None
            self._loaded = self._session.load(kind)
            self._kind = kind
        return self._loaded

    def close(self) -> None:
        self._kind = self._loaded = None
        self._session.close()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare_inputs(upstream: Any, job: AnnotationJob) -> PreparedInputs:
    """Probe and validate a job's videos with upstream ``_inputs``; no model is loaded."""
    videos, canonical = upstream.api.DataEnginePipeline._inputs(
        job.video,
        profile=job.profile,
        left_wrist=job.left_wrist,
        right_wrist=job.right_wrist,
        yam32=job.yam32,
        instruction=job.instruction,
    )
    return PreparedInputs(videos=videos, canonical_profile=canonical)


def _current_input_sha256(job: AnnotationJob) -> dict[str, str]:
    """Hash the cameras upstream receives for ``job``, keyed like upstream ``input_sha256``."""
    paths = {"main": job.video}
    if job.left_wrist is not None:
        paths.update(left_wrist=job.left_wrist, right_wrist=job.right_wrist)
    return {role: file_sha256(path) for role, path in paths.items()}


def _check_record_inputs(job: AnnotationJob, record: dict[str, Any], input_sha256: dict[str, str]) -> None:
    """Raise ValueError when a stored stage record was made for another job or other inputs.

    Covers everything upstream annotation depends on: the camera videos (by
    content), profile, yam32 and instruction.  Upstream canonical profile names
    (``YAM``, ``Human``, ...) are the job profile names in other case.
    """
    if (
        record.get("episode_id", record.get("id")) != job.episode_id
        or record.get("dataset") != job.dataset
    ):
        raise ValueError("record does not match the current job")
    if str(record.get("profile", "")).lower() != job.profile:
        raise ValueError(f"profile changed for {job.episode_id}: {record.get('profile')} -> {job.profile}")
    if record.get("yam32", False) != job.yam32:
        raise ValueError(f"yam32 changed for {job.episode_id}")
    if record.get("instruction", "") != job.instruction:
        raise ValueError(f"instruction changed for {job.episode_id}")
    if record.get("input_sha256") != input_sha256:
        raise ValueError(f"input videos changed for {job.episode_id}")


def _check_tempseg_inputs(
    job: AnnotationJob,
    prepared: PreparedInputs,
    record: dict[str, Any],
) -> None:
    """Raise ValueError when a stored TempSeg record was made for different inputs."""
    _check_record_inputs(job, record, {role: video.sha256 for role, video in prepared.videos.items()})


def _tempseg_record(
    job: AnnotationJob,
    prepared: PreparedInputs,
    segments: list[dict[str, Any]],
    audit: list[dict[str, Any]],
    model_revisions: Any,
    include_audit: bool,
) -> dict[str, Any]:
    """Build the persisted TempSeg result that the Captioner stage resumes from."""
    canonical_segments = []
    for segment in segments:
        metadata = segment.get("metadata", {})
        canonical_segments.append({
            "start_s": float(segment["start_s"]),
            "end_s": float(segment["end_s"]),
            "segmentation_provenance": metadata.get(
                "segmentation_provenance", "fine"
            ),
        })
    instance = {
        "schema_version": TEMPSEG_SCHEMA,
        "episode_id": job.episode_id,
        "dataset": job.dataset,
        "duration_s": float(prepared.videos["main"].duration_s),
        "profile": prepared.canonical_profile,
        "yam32": job.yam32,
        "instruction": job.instruction,
        "source_clock": UPSTREAM_SOURCE_CLOCK,
        "source_start_s": job.source_start_s,
        "camera_roles": list(prepared.videos),
        "input_sha256": {
            role: video.sha256 for role, video in prepared.videos.items()
        },
        "segments": canonical_segments,
        "temporal_window_count": len(audit),
        "model_revisions": model_revisions,
    }
    if job.unused_camera_roles:
        instance["unused_camera_roles"] = list(job.unused_camera_roles)
    if include_audit:
        instance["temporal_audit"] = audit
    return validate_tempseg_record(instance)


def _annotation_record(
    job: AnnotationJob,
    tempseg: dict[str, Any],
    captions: list[dict[str, Any]],
    caption_audit: list[dict[str, Any]],
    model_revisions: Any,
    elapsed_s: float,
    include_audit: bool,
) -> dict[str, Any]:
    """Build the final annotation record from a validated TempSeg record and captions."""
    rows = []
    for caption, source in zip(captions, tempseg.get("segments", []), strict=True):
        row = dict(caption)
        row["segmentation_provenance"] = source.get("segmentation_provenance", "fine")
        rows.append(row)
    result = {
        "schema_version": ANNOTATION_SCHEMA,
        "id": job.episode_id,
        "dataset": job.dataset,
        "duration_s": tempseg.get("duration_s"),
        "segments": rows,
        "elapsed_s": round(elapsed_s, 2),
        "source_clock": tempseg.get("source_clock"),
        "source_start_s": tempseg.get("source_start_s", 0.0),
        "camera_roles": tempseg.get("camera_roles"),
        "profile": tempseg.get("profile"),
        "yam32": job.yam32,
        "instruction": job.instruction,
        "model_revisions": model_revisions,
        "input_sha256": tempseg.get("input_sha256"),
    }
    if "unused_camera_roles" in tempseg:
        result["unused_camera_roles"] = tempseg["unused_camera_roles"]
    if include_audit:
        result["caption_inputs"] = caption_audit
    return validate_annotation_record(result)


def _existing_allowed(path: Path, resume: bool, overwrite: bool) -> bool:
    """Return True to reuse ``path``; raise FileExistsError if it may not be reused or replaced."""
    if not path.exists():
        return False
    if overwrite:
        return False
    if resume:
        return True
    raise FileExistsError(f"output already exists: {path}; pass --overwrite to recompute")


def _tempseg_paths(output_dir: Path, jobs: Iterable[AnnotationJob]) -> dict[str, Path]:
    return {job.episode_id: output_dir / "tempseg" / f"{job.episode_id}.json" for job in jobs}


def _annotation_paths(output_dir: Path, jobs: Iterable[AnnotationJob]) -> dict[str, Path]:
    return {
        job.episode_id: output_dir / "annotations" / f"{job.episode_id}.json"
        for job in jobs
    }


def run_annotation(
    config: WorkspaceConfig,
    jobs: list[AnnotationJob],
    output_dir: Path,
    *,
    stage: str = "all",
    resume: bool = True,
    overwrite: bool = False,
    include_audit: bool = False,
) -> dict[str, Any]:
    """Run TempSeg, Captioner, or both with one model load per stage.

    Args:
        config: Workspace paths for the upstream checkout and model cache.
        jobs: Annotation jobs with unique ids.
        output_dir: Receives ``tempseg/<id>.json`` and ``annotations/<id>.json``.
        stage: One of ``STAGES``; ``captioner`` needs existing TempSeg results.
        resume: Reuse existing valid results instead of failing on them.
        overwrite: Recompute existing results; takes precedence over ``resume``.
        include_audit: Also store upstream window and caption inputs.

    Returns:
        Counts of computed TempSeg and Captioner results and of skipped stage results.

    Raises:
        ValueError: Jobs, inputs, or stored results are invalid or stale.
        FileExistsError: A result exists and neither ``resume`` nor ``overwrite`` is set.
        RuntimeError: The GPU check failed or upstream is incompatible.
    """
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {', '.join(STAGES)}")
    if not jobs:
        raise ValueError("jobs must not be empty")
    duplicate_ids = {job.episode_id for job in jobs}
    if len(duplicate_ids) != len(jobs):
        raise ValueError("annotation jobs contain duplicate id values")
    output_dir = output_dir.expanduser().resolve()
    tempseg_paths = _tempseg_paths(output_dir, jobs)
    annotation_paths = _annotation_paths(output_dir, jobs)
    pending_tempseg: list[AnnotationJob] = []
    pending_captioner: list[AnnotationJob] = []
    # Content hashes of the current inputs, computed once per job for every
    # cached result checked below (same ids as upstream input_sha256).
    current_sha256: dict[str, dict[str, str]] = {}

    def check_cached(job: AnnotationJob, path: Path, record: dict[str, Any]) -> None:
        # A cached result is reused only if it was made for the current videos,
        # profile, yam32 and instruction, not merely for the same episode id.
        if job.episode_id not in current_sha256:
            current_sha256[job.episode_id] = _current_input_sha256(job)
        try:
            _check_record_inputs(job, record, current_sha256[job.episode_id])
        except ValueError as exc:
            raise ValueError(f"{path} is stale: {exc}; pass --overwrite") from exc

    if stage in {"all", "tempseg"}:
        for job in jobs:
            path = tempseg_paths[job.episode_id]
            if _existing_allowed(path, resume, overwrite):
                check_cached(job, path, validate_tempseg_record(_load_json(path)))
                continue
            pending_tempseg.append(job)
    recompute_tempseg = {job.episode_id for job in pending_tempseg}
    if stage in {"all", "captioner"}:
        for job in jobs:
            path = annotation_paths[job.episode_id]
            if _existing_allowed(path, resume, overwrite):
                annotation = validate_annotation_record(_load_json(path))
                check_cached(job, path, annotation)
                tempseg_path = tempseg_paths[job.episode_id]
                if job.episode_id in recompute_tempseg:
                    raise ValueError(f"{path} exists but {tempseg_path} is missing; pass --overwrite")
                if tempseg_path.is_file():
                    # A TempSeg rerun must not silently keep captions made for other boundaries.
                    try:
                        validate_segmentation_consistency(_load_json(tempseg_path), annotation)
                    except ValueError as exc:
                        raise ValueError(f"{path} is stale against {tempseg_path}: {exc}; pass --overwrite") from exc
                continue
            tempseg_path = tempseg_paths[job.episode_id]
            if job.episode_id not in recompute_tempseg:
                if not tempseg_path.is_file():
                    raise FileNotFoundError(f"TempSeg result missing for {job.episode_id}: {tempseg_path}")
                # Captions will be made from this record: check it now, not after a model load.
                check_cached(job, tempseg_path, validate_tempseg_record(_load_json(tempseg_path)))
            pending_captioner.append(job)

    if not pending_tempseg and not pending_captioner:
        skipped = 0
        if stage in {"all", "tempseg"}:
            skipped += len(jobs)
        if stage in {"all", "captioner"}:
            skipped += len(jobs)
        return {"tempseg": 0, "captioner": 0, "skipped": skipped}

    upstream = load_annotation_modules(config)
    skipped_tempseg = len(jobs) - len(pending_tempseg) if stage in {"all", "tempseg"} else 0
    skipped_captioner = len(jobs) - len(pending_captioner) if stage in {"all", "captioner"} else 0
    summary = {
        "tempseg": 0,
        "captioner": 0,
        "skipped": skipped_tempseg + skipped_captioner,
    }
    # Check the GPU first (fast), then probe every input on CPU, so neither a
    # busy GPU nor a bad video is found only after a model load.
    check_annotation_gpu()
    cache: dict[str, PreparedInputs] = {}
    for job in [*pending_tempseg, *pending_captioner]:
        if job.episode_id not in cache:
            try:
                cache[job.episode_id] = _prepare_inputs(upstream, job)
            except ValueError as exc:
                raise ValueError(f"{job.episode_id}: {exc}") from exc
    session = _StageSession(upstream.models.Session())
    try:
        if pending_tempseg:
            for number, job in enumerate(pending_tempseg, 1):
                prepared = cache[job.episode_id]
                pool = (
                    "yam32"
                    if job.yam32
                    else upstream.config.PROFILE_POOLS[prepared.canonical_profile]
                )
                segments, audit = upstream.pipeline.segment(
                    prepared.videos,
                    pool,
                    session,
                    job.instruction,
                    lambda *args, **kwargs: None,
                )
                record = _tempseg_record(
                    job,
                    prepared,
                    segments,
                    audit,
                    upstream.config.MODELS,
                    include_audit,
                )
                write_json_atomic(tempseg_paths[job.episode_id], record)
                summary["tempseg"] += 1
                logger.info(
                    "[tempseg] %d/%d %s windows=%d segments=%d",
                    number, len(pending_tempseg), job.episode_id, len(audit), len(segments),
                )
        if pending_captioner:
            for number, job in enumerate(pending_captioner, 1):
                started = time.monotonic()
                tempseg = validate_tempseg_record(_load_json(tempseg_paths[job.episode_id]))
                prepared = cache[job.episode_id]
                _check_tempseg_inputs(job, prepared, tempseg)
                segments = [
                    {"start_s": row.get("start_s"), "end_s": row.get("end_s")}
                    for row in tempseg.get("segments", [])
                ]
                if len(prepared.videos) == 3:
                    captions, caption_audit = upstream.pipeline.caption_three(
                        prepared.videos,
                        segments,
                        session,
                        job.instruction,
                        lambda *args, **kwargs: None,
                        profile=prepared.canonical_profile,
                    )
                else:
                    captions, caption_audit = upstream.pipeline.caption_single(
                        prepared.videos,
                        segments,
                        prepared.canonical_profile,
                        session,
                        job.instruction,
                        lambda *args, **kwargs: None,
                    )
                record = _annotation_record(
                    job,
                    tempseg,
                    captions,
                    caption_audit,
                    upstream.config.MODELS,
                    time.monotonic() - started,
                    include_audit,
                )
                validate_segmentation_consistency(tempseg, record)
                write_json_atomic(annotation_paths[job.episode_id], record)
                summary["captioner"] += 1
                logger.info(
                    "[captioner] %d/%d %s segments=%d",
                    number, len(pending_captioner), job.episode_id, len(captions),
                )
    finally:
        session.close()
    return summary

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Generic JSONL adapters for annotation and scoring manifests.

Camera fields in a manifest row are either role-named (``video`` for the main
view, plus ``left_wrist``/``right_wrist`` for bimanual robots or ``wrist`` for
a single arm) or a Rewarder ``videos`` list already in collage order.  Role
names are mapped to each upstream protocol here:

- Annotation: main alone, or main + both wrists.  ``wrist`` is not sent.
- Rewarder: ``[main]``, ``[main, wrist]`` or ``[left_wrist, main, right_wrist]``,
  the view orders documented by upstream FLORA.

Every row of one manifest must use the same camera layout; mixed layouts are
rejected instead of scoring or annotating episodes from different views.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from contracts.jobs import AnnotationJob, ScoreJob, finite_nonnegative


_METADATA_KEYS = (
    "dataset",
    "source_repo",
    "source_revision",
    "source_url",
    "source_path",
    "source_video_path",
    "source_bucket",
    "source_vendor_id",
    "source_batch_id",
    "source_shard",
    "source_episode_index",
    "release",
    "video_start_s",
    "video_end_s",
    "duration_s",
    "fps",
    "task_family",
    "sha256",
    "size_bytes",
    "selection_evidence",
)
_NUMERIC_METADATA_KEYS = ("duration_s", "fps")
_WRIST_ROLES = ("left_wrist", "right_wrist", "wrist")
_ROLE_FIELDS = ("video", *_WRIST_ROLES)


@dataclass(frozen=True)
class DatasetProfile:
    """Per-dataset defaults: record name, annotation profile, and which row fields hold text."""

    name: str
    annotation_profile: str = "human"
    score_task_fields: tuple[str, ...] = ("task",)
    instruction_fields: tuple[str, ...] = ("instruction",)
    default_video_name: str = "{id}.mp4"


def read_jsonl(path: Path) -> list[tuple[int, dict[str, Any]]]:
    """Return ``(line_number, row)`` pairs, skipping blank lines."""
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected one JSON object per line")
        rows.append((line_number, row))
    if not rows:
        raise ValueError(f"{path}: no JSONL rows")
    return rows


def _resolve(value: object, base_dir: Path, field_name: str) -> Path:
    """Resolve a manifest path; relative paths are relative to the manifest directory."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty path string")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base_dir / path).resolve()


def _episode_id(row: dict[str, Any], seen: set[str]) -> str:
    """Return the row id and record it in ``seen``; raise ValueError if missing or repeated."""
    episode_id = row.get("id")
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("id must be a nonempty string")
    if episode_id in seen:
        raise ValueError(f"duplicate id {episode_id!r}")
    seen.add(episode_id)
    return episode_id


def _role_cameras(
    row: dict[str, Any],
    episode_id: str,
    manifest_dir: Path,
    video_root: Path | None,
    default_video_name: str,
) -> dict[str, Path]:
    """Resolve role-named cameras; the main view may come from ``--video-root``."""
    if "video" in row:
        cameras = {"main": _resolve(row["video"], manifest_dir, "video")}
    elif video_root is not None:
        name = default_video_name.format(id=episode_id)
        cameras = {"main": (video_root.expanduser() / name).resolve()}
    else:
        raise ValueError("row has no video/videos field; pass --video-root to resolve by episode id")
    for role in _WRIST_ROLES:
        value = row.get(role)
        if value is not None:
            cameras[role] = _resolve(value, manifest_dir, role)
    if ("left_wrist" in cameras) != ("right_wrist" in cameras):
        raise ValueError("left_wrist and right_wrist must be provided together")
    if "wrist" in cameras and "left_wrist" in cameras:
        raise ValueError("wrist is a single-arm view; do not combine it with left_wrist/right_wrist")
    return cameras


def _collage_videos(row: dict[str, Any], manifest_dir: Path) -> tuple[Path, ...] | None:
    """Return an explicit Rewarder ``videos`` list, or None for role-named rows."""
    if "videos" not in row:
        return None
    if any(field in row for field in _ROLE_FIELDS):
        raise ValueError("use either videos or video/wrist fields, not both")
    videos = row["videos"]
    if not isinstance(videos, list) or not videos:
        raise ValueError("videos must be a nonempty list")
    return tuple(_resolve(value, manifest_dir, f"videos[{index}]") for index, value in enumerate(videos))


def _rewarder_order(cameras: dict[str, Path]) -> tuple[Path, ...]:
    """Order role-named cameras as the upstream Rewarder collage was trained."""
    main = cameras.get("main")
    if main is None:
        raise ValueError("row has no main camera")
    left, right, wrist = cameras.get("left_wrist"), cameras.get("right_wrist"), cameras.get("wrist")
    if left is not None and right is not None:
        return (left, main, right)
    if wrist is not None:
        return (main, wrist)
    return (main,)


def _check_exists(paths: Iterable[Path]) -> None:
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"video not found: {path}")


def _check_uniform_layout(manifest: Path, layouts: list[str]) -> None:
    """Raise ValueError when manifest rows use different camera layouts."""
    counts = Counter(layouts)
    if len(counts) > 1:
        summary = ", ".join(f"{layout}={count}" for layout, count in sorted(counts.items()))
        raise ValueError(f"{manifest}: rows mix camera layouts ({summary}); split the manifest by layout")


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Copy the source-identity fields kept in plans and results."""
    metadata = {key: row[key] for key in _METADATA_KEYS if key in row}
    # Shard planning reads these as costs; reject strings and negatives here.
    for key in _NUMERIC_METADATA_KEYS:
        if metadata.get(key) is not None:
            finite_nonnegative(metadata[key], key)
    return metadata


def _yam32(row: dict[str, Any]) -> bool:
    """Return the row's yam32 flag; raise ValueError unless it is a JSON boolean."""
    value = row.get("yam32", False)
    if not isinstance(value, bool):
        raise ValueError("yam32 must be true or false")
    return value


def _source_start_s(row: dict[str, Any]) -> object:
    """Return the clip start in the source video; JSON null means absent (0.0).

    ``video_start_s`` and its alias ``source_start_s`` must agree when both are
    present; the job contract validates the value.
    """
    values = [row.get(key) for key in ("video_start_s", "source_start_s") if row.get(key) is not None]
    if len(values) == 2 and values[0] != values[1]:
        raise ValueError("video_start_s and source_start_s disagree")
    return values[0] if values else 0.0


def _nonempty_text(row: dict[str, Any], fields: Iterable[str]) -> str:
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def load_annotation_jobs(
    manifest: Path,
    profile: DatasetProfile,
    *,
    profile_override: str | None = None,
    video_root: Path | None = None,
    task_as_instruction: bool = False,
    check_exists: bool = False,
) -> list[AnnotationJob]:
    """Load annotation jobs; raise ValueError with the manifest line on bad rows.

    ``job.dataset`` is the adapter name; a row's own ``dataset`` field is kept
    in metadata as source identity.

    Args:
        manifest: JSONL manifest; relative video paths resolve against its directory.
        profile: Dataset adapter defaults.
        profile_override: Annotation profile for every row, ahead of the row's ``profile``.
        video_root: Directory holding ``<id>.mp4`` for rows without a ``video`` field.
        task_as_instruction: Use the task text when a row has no instruction.
        check_exists: Raise FileNotFoundError for missing videos.
    """
    manifest = manifest.expanduser().resolve()
    manifest_dir = manifest.parent
    jobs: list[AnnotationJob] = []
    layouts: list[str] = []
    seen: set[str] = set()
    for line_number, row in read_jsonl(manifest):
        try:
            episode_id = _episode_id(row, seen)
            videos = _collage_videos(row, manifest_dir)
            if videos is None:
                cameras = _role_cameras(row, episode_id, manifest_dir, video_root, profile.default_video_name)
            elif len(videos) == 1:
                cameras = {"main": videos[0]}
            else:
                raise ValueError(
                    "multi-view videos lists are in Rewarder collage order; for annotation "
                    "name the cameras with video plus left_wrist/right_wrist or wrist"
                )
            if check_exists:
                _check_exists(cameras.values())
            instruction = _nonempty_text(row, profile.instruction_fields)
            if not instruction and task_as_instruction:
                instruction = _nonempty_text(row, profile.score_task_fields)
            jobs.append(AnnotationJob(
                episode_id=episode_id,
                dataset=profile.name,
                video=cameras.get("main"),
                profile=profile_override or row.get("profile") or profile.annotation_profile,
                left_wrist=cameras.get("left_wrist"),
                right_wrist=cameras.get("right_wrist"),
                wrist=cameras.get("wrist"),
                yam32=_yam32(row),
                instruction=instruction,
                source_start_s=_source_start_s(row),
                metadata=_metadata(row),
            ))
        except ValueError as exc:
            raise ValueError(f"{manifest}:{line_number}: {exc}") from exc
        layouts.append("+".join(cameras))
    _check_uniform_layout(manifest, layouts)
    return jobs


def load_score_jobs(
    manifest: Path,
    profile: DatasetProfile,
    *,
    video_root: Path | None = None,
    check_exists: bool = False,
) -> list[ScoreJob]:
    """Load Rewarder jobs; raise ValueError with the manifest line on bad rows.

    Args:
        manifest: JSONL manifest; relative video paths resolve against its directory.
        profile: Dataset adapter defaults.
        video_root: Directory holding ``<id>.mp4`` for rows without a ``video`` field.
        check_exists: Raise FileNotFoundError for missing videos.
    """
    manifest = manifest.expanduser().resolve()
    manifest_dir = manifest.parent
    jobs: list[ScoreJob] = []
    layouts: list[str] = []
    seen: set[str] = set()
    for line_number, row in read_jsonl(manifest):
        try:
            episode_id = _episode_id(row, seen)
            task = _nonempty_text(row, profile.score_task_fields)
            if not task:
                raise ValueError(f"no task text in {profile.score_task_fields}")
            videos = _collage_videos(row, manifest_dir)
            if videos is None:
                cameras = _role_cameras(row, episode_id, manifest_dir, video_root, profile.default_video_name)
                videos = _rewarder_order(cameras)
                layout = "+".join(cameras)
            else:
                layout = f"videos[{len(videos)}]"
            if check_exists:
                _check_exists(videos)
            jobs.append(ScoreJob(
                episode_id=episode_id,
                dataset=profile.name,
                task=task,
                videos=videos,
                source_start_s=_source_start_s(row),
                metadata=_metadata(row),
            ))
        except ValueError as exc:
            raise ValueError(f"{manifest}:{line_number}: {exc}") from exc
        layouts.append(layout)
    _check_uniform_layout(manifest, layouts)
    return jobs

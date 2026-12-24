# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Validation for stage-local FLORA outputs."""

from __future__ import annotations

import math
from typing import Any

TEMPSEG_SCHEMA = "flora_tempseg_v1"
ANNOTATION_SCHEMA = "flora_demo_annotation_v1"
# Keys the Captioner stage reads from a TempSeg record written by an earlier run.
_TEMPSEG_FIELDS = {
    "source_clock": str,
    "camera_roles": list,
    "profile": str,
    "input_sha256": dict,
}


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _score(value: object, high: int) -> bool:
    return type(value) is int and 1 <= value <= high


def _in_range(value: object, low: float, high: float) -> bool:
    return _finite(value) and low <= value <= high


def rewarder_record_problem(
    mode: str,
    record: object,
    *,
    with_rationale: bool = False,
    frame_scores: bool = False,
) -> str | None:
    """Describe why ``record`` is not a complete upstream Rewarder result, or return None.

    Follows the records written by upstream ``terminal_reward.py`` (``outcome``)
    and ``dense_reward.py`` (``dense``).  Upstream writes no per-episode failure
    records: an answer that cannot be parsed stops the run.  Dense clips whose
    answer did not parse are scored normal and counted in ``invalid_clips``; such
    a record is complete but degraded and must be reported, not hidden.

    Args:
        mode: ``outcome`` or ``dense``.
        record: One parsed output line.
        with_rationale: The run passed ``--with-rationale`` (outcome).
        frame_scores: The run passed ``--frame-scores`` (dense).
    """
    if not isinstance(record, dict):
        return "record must be a JSON object"
    if mode == "outcome":
        probabilities = record.get("probabilities")
        if not _score(record.get("score"), 5):
            return "score must be an integer from 1 to 5"
        if (
            not isinstance(probabilities, dict)
            or set(probabilities) != {"1", "2", "3", "4", "5"}
            or not all(_in_range(value, 0.0, 1.0) for value in probabilities.values())
            # Upstream rounds each probability to 4 decimals.
            or abs(sum(probabilities.values()) - 1.0) > 1e-3
        ):
            return "probabilities must give P(1..5) summing to 1"
        if not _in_range(record.get("expected_score"), 1.0, 5.0):
            return "expected_score must be within [1, 5]"
        if not _in_range(record.get("progress"), 0.0, 1.0):
            return "progress must be within [0, 1]"
        rationale = record.get("rationale")
        if with_rationale and not (isinstance(rationale, str) and rationale.strip()):
            return "rationale is missing although --with-rationale was passed"
        return None
    if mode == "dense":
        num_frames, clips = record.get("num_frames"), record.get("clips")
        per_second, segments = record.get("per_second"), record.get("segments")
        if type(num_frames) is not int or num_frames <= 0:
            return "num_frames must be a positive integer"
        if not _score(record.get("worst_score"), 3) or not _in_range(record.get("mean_score"), 1.0, 3.0):
            return "worst_score and mean_score must be within the 1-3 scale"
        if not isinstance(per_second, list) or not per_second or not all(_score(value, 3) for value in per_second):
            return "per_second must be a nonempty list of 1-3 scores"
        if not isinstance(segments, list) or not all(
            isinstance(segment, dict) and _score(segment.get("score"), 3) for segment in segments
        ):
            return "segments must be objects with a 1-3 score"
        if not isinstance(clips, list) or not clips or not all(
            isinstance(clip, dict) and isinstance(clip.get("valid"), bool) for clip in clips
        ):
            return "clips must be a nonempty list of clip answers"
        if record.get("invalid_clips") != sum(not clip["valid"] for clip in clips):
            return "invalid_clips must count the clips whose answer did not parse"
        if frame_scores:
            values = record.get("frame_scores")
            if not isinstance(values, list) or len(values) != num_frames or not all(_score(v, 3) for v in values):
                return "frame_scores must give one 1-3 score per frame (--frame-scores)"
        return None
    raise ValueError(f"unknown Rewarder mode {mode!r}")


def validate_intervals(
    segments: object,
    duration_s: object,
    *,
    require_caption: bool,
) -> list[dict[str, Any]]:
    """Check that segments lie within ``[0, duration_s]``; raise ValueError otherwise.

    Args:
        segments: Segment objects with ``start_s`` and ``end_s``.
        duration_s: Video duration in seconds.
        require_caption: Also require a status, and a caption when status is complete.
    """
    if not _finite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive and finite")
    if not isinstance(segments, list):
        raise ValueError("segments must be an array")
    checked = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"segments[{index}] must be an object")
        start, end = segment.get("start_s"), segment.get("end_s")
        if not (_finite(start) and _finite(end) and 0 <= start < end <= duration_s + 0.001):
            raise ValueError(
                f"segments[{index}] must satisfy 0 <= start_s < end_s <= duration_s: {start}, {end}"
            )
        if require_caption:
            status = segment.get("status")
            if not isinstance(status, str) or not status.strip():
                raise ValueError(f"segments[{index}] has no status")
            caption = segment.get("caption", "")
            if not isinstance(caption, str):
                raise ValueError(f"segments[{index}].caption must be a string")
            if status == "complete" and not caption.strip():
                raise ValueError(
                    f"segments[{index}] has complete status but no caption"
                )
        checked.append(segment)
    return checked


def validate_tempseg_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a TempSeg record unchanged; raise ValueError if the Captioner cannot use it."""
    if not isinstance(record, dict):
        raise ValueError("TempSeg record must be an object")
    if record.get("schema_version") != TEMPSEG_SCHEMA:
        raise ValueError("unsupported TempSeg schema_version")
    for key, kind in _TEMPSEG_FIELDS.items():
        if not isinstance(record.get(key), kind):
            raise ValueError(f"TempSeg record field {key!r} must be a {kind.__name__}")
    validate_intervals(record.get("segments"), record.get("duration_s"), require_caption=False)
    return record


def validate_annotation_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return an annotation record unchanged; raise ValueError on a bad schema or segment."""
    if not isinstance(record, dict):
        raise ValueError("annotation record must be an object")
    if record.get("schema_version") != ANNOTATION_SCHEMA:
        raise ValueError("unsupported annotation schema_version")
    validate_intervals(record.get("segments"), record.get("duration_s"), require_caption=True)
    return record


def validate_segmentation_consistency(
    tempseg: dict[str, Any],
    annotation: dict[str, Any],
    *,
    tolerance_s: float = 1e-5,
) -> None:
    """Raise ValueError unless the captions keep the TempSeg segment boundaries.

    Args:
        tempseg: Validated TempSeg record.
        annotation: Validated annotation record for the same episode.
        tolerance_s: Allowed boundary difference in seconds.
    """
    segments = tempseg.get("segments", [])
    captions = annotation.get("segments", [])
    if len(segments) != len(captions):
        raise ValueError(
            f"TempSeg has {len(segments)} segments but Captioner has {len(captions)}"
        )
    for index, (source, cap) in enumerate(zip(segments, captions)):
        for key in ("start_s", "end_s"):
            if abs(float(source[key]) - float(cap[key])) > tolerance_s:
                raise ValueError(f"segment {index} {key} changed after TempSeg")

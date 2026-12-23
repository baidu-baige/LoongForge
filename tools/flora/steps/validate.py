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

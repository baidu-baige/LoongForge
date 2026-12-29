# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Balanced acceptance shared by solving, raster checks and export."""

from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class ReviewProfile:
    name: str
    position_m: float
    rotation_rad: float
    mean_work_region_occlusion: float
    max_work_region_occlusion: float
    mean_hand_proximal_occlusion: float
    max_arm_image_fraction: float

    def as_dict(self):
        return asdict(self)

    def pixel_checks(self, measurements):
        names = (
            "mean_work_region_occlusion",
            "max_work_region_occlusion",
            "mean_hand_proximal_occlusion",
            "max_arm_image_fraction",
        )
        return {
            name: bool(np.isfinite(measurements[name]) and measurements[name] <= getattr(self, name)) for name in names
        }


PROFILES = {
    "balanced": ReviewProfile("balanced", 0.01, 0.30, 0.10, 0.50, 0.10, 0.70),
}


def get_profile(value="balanced"):
    if isinstance(value, ReviewProfile):
        if value != PROFILES["balanced"]:
            raise ValueError("Only the balanced gripper review profile is supported")
        return PROFILES["balanced"]
    try:
        return PROFILES[value]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Unknown gripper review profile: {value!r}") from error


def validate_inputs(q, times, positions, rotations, masks):
    q = np.asarray(q)
    times = np.asarray(times)
    n = len(q)
    if q.ndim != 2 or n < 4 or times.shape != (n,):
        raise ValueError("At least four states and one timestamp per state are required")
    if not np.isfinite(q).all() or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("States must be finite and timestamps strictly increasing")
    if np.shape(positions) != (n, 2, 3) or np.shape(rotations) != (n, 2, 3, 3):
        raise ValueError("TCP targets must match the input frame count and two arms")
    masks = np.asarray(masks, dtype=bool)
    if masks.shape != (n, 2) or not masks.any():
        raise ValueError("At least one valid TCP target is required")
    if not np.isfinite(np.asarray(positions)[masks]).all() or not np.isfinite(np.asarray(rotations)[masks]).all():
        raise ValueError("Valid TCP targets must be finite")


def select_windows(weights, max_windows=2, window_size=72, padding=8):
    """Choose disjoint failure intervals from measurements, without episode identifiers."""
    scores = np.asarray(weights, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Window weights must be a finite nonnegative vector")
    if max_windows < 0 or window_size < 4 or padding < 0:
        raise ValueError("Invalid local repair budget")
    remaining = scores.copy()
    windows = []
    for _ in range(max_windows):
        if len(scores) < 4 or remaining.max(initial=0.0) <= 0:
            break
        size = min(len(scores), window_size)
        start = int(np.argmax(np.convolve(remaining, np.ones(size), mode="valid")))
        active = np.flatnonzero(remaining[start : start + size] > 0) + start
        lo = max(0, min(int(active[0]) - padding, len(scores) - 4))
        hi = min(len(scores), max(int(active[-1]) + padding + 1, lo + 4))
        if any(lo < old_hi and hi > old_lo for old_lo, old_hi in windows):
            remaining[start : start + size] = 0.0
            continue
        windows.append((lo, hi))
        remaining[lo:hi] = 0.0
    return windows

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dataset manifest adapters.

Each dataset has a small profile describing how task text and media are
resolved.  The actual parsing logic stays generic so new datasets can be added
without changing the FLORA runtime calls.
"""

from .base import DatasetProfile, load_annotation_jobs, load_score_jobs
from .egoverse import SPEC as EGOVERSE
from .human1m import SPEC as HUMAN1M
from .libero_long import SPEC as LIBERO_LONG
from .robotwin import SPEC as ROBOTWIN

_SPECS = {
    "libero_long": LIBERO_LONG,
    "libero-long": LIBERO_LONG,
    "libero": LIBERO_LONG,
    "robotwin": ROBOTWIN,
    "egoverse": EGOVERSE,
    "human1m": HUMAN1M,
    "human-1m": HUMAN1M,
    "human_1m": HUMAN1M,
}


def get_dataset_profile(name: str) -> DatasetProfile:
    """Return the adapter for a dataset name or alias; raise ValueError if unknown."""
    try:
        return _SPECS[name.strip().lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(set(spec.name for spec in _SPECS.values())))
        raise ValueError(f"unknown dataset {name!r}; supported: {supported}") from exc


__all__ = [
    "DatasetProfile",
    "get_dataset_profile",
    "load_annotation_jobs",
    "load_score_jobs",
]

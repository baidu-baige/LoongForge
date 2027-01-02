# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-name normalization and landing-path conventions."""

from __future__ import annotations

import re
from pathlib import Path

__all__ = [
    "dataset_dir_for",
    "example_dir_for",
    "model_name_candidates",
    "normalize_model_name",
    "resolve_model_package",
]


def normalize_model_name(name: str) -> str:
    """Canonical slug: ``My-Model0.7`` / ``My_Model_0.7`` -> ``my_model07``.

    Registry keys in ``loongforge/embodied/train/config_map.py`` follow this
    convention (lowercase, ``-`` -> ``_``, dots removed).  CJK characters are
    preserved so a Chinese model name still resolves to a directory.
    """

    raw = name.strip().strip("[]【】").strip()
    slug = raw.lower().replace("-", "_")
    slug = re.sub(r"[.\s]+", "", slug)
    slug = re.sub(r"[^0-9a-z_\u4e00-\u9fff]+", "_", slug)
    slug = re.sub(r"_+", "_", slug).strip("_")
    if "." in raw:
        # A dotted version tag is part of the name, not a word separator:
        # ``My-Model-0.7`` -> ``my_model07`` (not ``my_model_07``).
        slug = re.sub(r"_(?=\d)", "", slug)
    return slug


def model_name_candidates(name: str) -> list[str]:
    """Spellings to try when looking for an existing landing directory."""

    raw = name.strip().strip("[]【】").strip()
    variants = [
        normalize_model_name(raw),
        raw.lower(),
        raw.lower().replace("-", "_"),
        raw.lower().replace(".", "_"),
        raw.lower().replace("-", "_").replace(".", "_"),
    ]
    seen: set[str] = set()
    ordered: list[str] = []
    for variant in variants:
        if variant and variant not in seen:
            seen.add(variant)
            ordered.append(variant)
    return ordered


def dataset_dir_for(landing_dir: Path, model_name: str) -> Path:
    """``<landing>/data/datasets/<slug>`` — the one place dataset code may land."""

    return Path(landing_dir) / "data" / "datasets" / normalize_model_name(model_name)


def example_dir_for(transplant_path: Path, model_name: str) -> Path:
    return Path(transplant_path) / "examples" / "embodied" / normalize_model_name(model_name)


def resolve_model_package(landing_dir: Path, model_name: str) -> Path | None:
    """Return the existing ``<landing>/model/<name>`` directory, if any."""

    model_root = Path(landing_dir) / "model"
    for candidate in model_name_candidates(model_name):
        path = model_root / candidate
        if path.is_dir():
            return path
    return None

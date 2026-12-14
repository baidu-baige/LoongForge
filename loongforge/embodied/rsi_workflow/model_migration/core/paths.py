# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Small path-safety helpers shared by the scheduler and the gates."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

__all__ = ["ensure_dir", "is_within", "nearest_existing_parent", "sha256_file"]


def is_within(child: Path | str, parent: Path | str) -> bool:
    """True when ``child`` is ``parent`` or below it (both resolved)."""

    child_path = Path(child).expanduser().resolve()
    parent_path = Path(parent).expanduser().resolve()
    try:
        child_path.relative_to(parent_path)
    except ValueError:
        return False
    return True


def nearest_existing_parent(path: Path | str) -> Path | None:
    current = Path(path).expanduser().resolve()
    for candidate in (current, *current.parents):
        if candidate.exists():
            return candidate
    return None


def ensure_dir(path: Path | str) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_writable_dir(path: Path | str) -> bool:
    candidate = Path(path).expanduser()
    if candidate.exists():
        return candidate.is_dir() and os.access(candidate, os.W_OK | os.X_OK)
    parent = nearest_existing_parent(candidate)
    return bool(parent and parent.is_dir() and os.access(parent, os.W_OK | os.X_OK))

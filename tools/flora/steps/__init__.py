# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline steps for the FLORA LoongForge adapter."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


def _json_default(value: Any) -> str:
    """Serialize the non-JSON values that upstream audit records contain."""
    if isinstance(value, (Fraction, Path)):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _replace_text(path: Path, text: str) -> None:
    """Write ``text`` to a temporary sibling, then rename it over ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, payload: object) -> None:
    """Write ``payload`` as JSON through a temporary file so readers never see a partial file.

    Args:
        path: Destination file; parent directories are created.
        payload: JSON-serializable value; Fraction and Path become strings.
    """
    _replace_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default) + "\n",
    )


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes, the digest upstream records as ``input_sha256``."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl_atomic(path: Path, rows: Iterable[object]) -> None:
    """Write one JSON object per line, atomically like ``write_json_atomic``.

    Args:
        path: Destination file; parent directories are created.
        rows: JSON-serializable rows.
    """
    _replace_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

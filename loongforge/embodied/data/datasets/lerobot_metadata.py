# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight LeRobot metadata readers without dataset/video dependencies."""

from __future__ import annotations

import json
from pathlib import Path


_TASK_TEXT_KEYS = (
    "task",
    "language_instruction",
    "instruction",
    "prompt",
    "description",
    "text",
    "__index_level_0__",
)


def _read_task_rows(root: str | Path, version: str | None = None) -> list[dict]:
    """Read raw task metadata rows from v3 ``tasks.parquet`` or v2 ``tasks.jsonl``."""
    root = Path(root)
    parquet_path = root / "meta" / "tasks.parquet"
    if (version == "v3.0" or version is None) and parquet_path.is_file():
        import pyarrow.parquet as pq

        return pq.read_table(parquet_path).to_pylist()
    jsonl_path = root / "meta" / "tasks.jsonl"
    if not jsonl_path.is_file():
        return []
    return [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _extract_task_text(row: dict) -> str | None:
    for key in _TASK_TEXT_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def read_source_tasks(root: str | Path, version: str) -> dict[int, str]:
    """Read ``task_index -> task`` metadata without opening videos or loading datasets."""
    tasks: dict[int, str] = {}
    for row in _read_task_rows(root, version):
        text = _extract_task_text(row)
        if text is not None:
            tasks[int(row["task_index"])] = text
    return tasks


def read_source_task_texts(root: str | Path, version: str | None = None) -> list[str]:
    """Read task strings from a LeRobot root, tolerating entries without ``task_index``."""
    indexed: list[tuple[int, str]] = []
    unindexed: list[str] = []
    for row in _read_task_rows(root, version):
        text = _extract_task_text(row)
        if text is None:
            continue
        if row.get("task_index") is not None:
            indexed.append((int(row["task_index"]), text))
        else:
            unindexed.append(text)
    if indexed and not unindexed:
        return [text for _, text in sorted(indexed, key=lambda item: item[0])]
    return [text for _, text in indexed] + unindexed

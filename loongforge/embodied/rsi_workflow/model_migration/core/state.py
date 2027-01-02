# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resumable run state (one JSON file per run)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

__all__ = ["StateStore"]


class StateStore:
    def __init__(self, path: Path | str, fingerprint: str) -> None:
        self.path = Path(path).expanduser().resolve()
        self.fingerprint = fingerprint
        self.payload = self._load()

    def _load(self) -> dict:
        if not self.path.is_file():
            return {"fingerprint": self.fingerprint, "stages": {}}
        try:
            payload = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {"fingerprint": self.fingerprint, "stages": {}}
        if payload.get("fingerprint") != self.fingerprint:
            # Inputs changed: never trust stage results from another invocation.
            return {"fingerprint": self.fingerprint, "stages": {}}
        return payload

    def reset(self) -> None:
        self.payload = {"fingerprint": self.fingerprint, "stages": {}}
        self._save()

    def is_done(self, stage: str) -> bool:
        return self.payload.get("stages", {}).get(stage, {}).get("status") == "pass"

    def status(self, stage: str) -> str:
        return self.payload.get("stages", {}).get(stage, {}).get("status", "")

    def record(self, stage: str, status: str, detail: str = "") -> None:
        self.payload.setdefault("stages", {})[stage] = {
            "status": status,
            "detail": detail,
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.payload, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.path)

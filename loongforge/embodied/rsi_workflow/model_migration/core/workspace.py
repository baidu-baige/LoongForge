# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-run temporary workspace for generated port profiles.

The RSI tree carries no model-specific code. When a deterministic run needs a
port profile, the profile is synthesised into::

    loongforge/embodied/rsi_workflow/model_migration/temp/<run_id>/

and removed when the run ends — success, failure or exception. The directory is
created lazily and pruned when empty, so a finished run leaves nothing behind.
"""

from __future__ import annotations

import shutil
from pathlib import Path

__all__ = ["TempWorkspace", "temp_root"]


def temp_root() -> Path:
    """``<model_migration>/temp`` — sibling of ``core/``."""

    return Path(__file__).resolve().parent.parent / "temp"


class TempWorkspace:
    """A run-scoped directory that is always removed in :meth:`cleanup`."""

    def __init__(self, run_id: str) -> None:
        self.root = temp_root()
        self.path = self.root / _safe_name(run_id)
        self.created = False

    def create(self) -> Path:
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        self.created = True
        return self.path

    def cleanup(self) -> None:
        """Remove this run's workspace and prune ``temp/`` when empty."""

        if self.created and self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)
        try:
            self.root.rmdir()
        except OSError:
            # Not empty (another concurrent run) — leave it in place.
            pass
        self.created = False


def _safe_name(value: str) -> str:
    cleaned = "".join(
        char if char.isalnum() or char in "-_." else "_" for char in str(value)
    ).strip("._")
    return cleaned or "run"

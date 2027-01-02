# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Runtime paths for the FLORA adapter.

No server-specific path is embedded in the module. The development workspace
can override every path through CLI flags or environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys


def _absolute(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _lexical_absolute(value: str | Path) -> Path:
    """Return an absolute path without following interpreter symlinks."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path)


DEFAULT_REWARDER_MODEL = "nvidia/Flora-Rewarder"


@dataclass(frozen=True)
class WorkspaceConfig:
    """Paths and runtime switches; every path is made absolute on construction."""

    workspace: Path
    upstream_repo: Path
    annotation_python: Path
    rewarder_python: Path
    model_cache: Path | None = None
    offline: bool = False
    # Passed to the upstream Rewarder ``--model``; named like upstream's
    # FLORA_TEMPSEG_REPO/FLORA_CAPTIONER_REPO overrides.
    rewarder_model: str = DEFAULT_REWARDER_MODEL

    def __post_init__(self) -> None:
        object.__setattr__(self, "workspace", _absolute(self.workspace))
        object.__setattr__(self, "upstream_repo", _absolute(self.upstream_repo))
        if self.model_cache is not None:
            object.__setattr__(self, "model_cache", _absolute(self.model_cache))
        object.__setattr__(
            self, "annotation_python", _lexical_absolute(self.annotation_python)
        )
        object.__setattr__(
            self, "rewarder_python", _lexical_absolute(self.rewarder_python)
        )

    @property
    def upstream_annotation_root(self) -> Path:
        """Return the upstream annotation pipeline root."""
        return self.upstream_repo / "captioner"

    @classmethod
    def from_environment(
        cls,
        workspace: str | Path | None = None,
        *,
        upstream_repo: str | Path | None = None,
    ) -> "WorkspaceConfig":
        """Build a config from the FLORA_* variables listed in README.md.

        Args:
            workspace: Workspace root, ahead of ``FLORA_WORKSPACE`` and the current directory.
            upstream_repo: Upstream checkout, ahead of ``FLORA_REPO``; the default
                Rewarder interpreter is derived from it.
        """
        root = _absolute(
            workspace
            or os.environ.get("FLORA_WORKSPACE")
            or Path.cwd()
        )
        repo = _absolute(upstream_repo or os.environ.get("FLORA_REPO") or root / "repo")
        model_cache_value = os.environ.get("FLORA_MODEL_CACHE")
        model_cache = (
            _absolute(model_cache_value) if model_cache_value else None
        )
        # Empty variables count as unset, so ``VAR=`` cannot resolve to the current directory.
        annotation_python = _lexical_absolute(
            os.environ.get("FLORA_ANNOTATION_PYTHON") or sys.executable
        )
        rewarder_python = _lexical_absolute(
            os.environ.get("FLORA_REWARDER_PYTHON") or repo / ".venv-rewarder" / "bin" / "python"
        )
        offline = os.environ.get("FLORA_OFFLINE", "0") == "1"
        return cls(
            workspace=root,
            upstream_repo=repo,
            model_cache=model_cache,
            annotation_python=annotation_python,
            rewarder_python=rewarder_python,
            offline=offline,
            rewarder_model=os.environ.get("FLORA_REWARDER_REPO") or DEFAULT_REWARDER_MODEL,
        )

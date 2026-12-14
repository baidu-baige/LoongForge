# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resolved, absolute configuration for one RSI run."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .invocation import Invocation, SKILL_MODEL_ADAPTATION, SKILL_PRECISION_ALIGNMENT
from .models import dataset_dir_for, example_dir_for, normalize_model_name

__all__ = ["RunConfig", "default_skills_root"]


def default_skills_root() -> Path:
    """``<model_migration>/skills`` — sibling of ``core/``."""

    return Path(__file__).resolve().parent.parent / "skills"


@dataclass(frozen=True)
class RunConfig:
    invocation: Invocation
    model: str
    slug: str
    base_paths: tuple[Path, ...]
    transplant_path: Path
    landing_dir: Path
    scope: str
    base_log_dir: Path
    transplant_log_dir: Path
    dataset_dir: Path
    run_dir: Path
    run_id: str
    skills_root: Path
    spec_path: Path | None = None
    loss_rel_tol: float = 1e-4
    grad_rel_tol: float = 1e-3
    agent_timeout_s: int = 8 * 3600

    # -- derived paths -----------------------------------------------------
    @property
    def model_dir(self) -> Path:
        return self.landing_dir / "model" / self.slug

    @property
    def example_dir(self) -> Path:
        return example_dir_for(self.transplant_path, self.model)

    @property
    def artifact_dir(self) -> Path:
        return self.run_dir / "artifacts"

    @property
    def prompt_dir(self) -> Path:
        return self.run_dir / "prompts"

    @property
    def log_dir(self) -> Path:
        return self.run_dir / "logs"

    def artifact_path(self, skill: str) -> Path:
        return self.artifact_dir / f"{skill}.json"

    # -- construction ------------------------------------------------------
    @classmethod
    def from_invocation(
        cls,
        invocation: Invocation,
        *,
        run_id: str | None = None,
        run_root: Path | str | None = None,
        skills_root: Path | str | None = None,
        loss_rel_tol: float = 1e-4,
        grad_rel_tol: float = 1e-3,
        agent_timeout_s: int = 8 * 3600,
    ) -> "RunConfig":
        transplant = Path(invocation.value("transplant_path") or "").expanduser().resolve()
        if not str(transplant):
            raise ValueError("transplant_path is required")

        landing_raw = Path(invocation.value("landing_dir") or "loongforge/embodied").expanduser()
        landing = landing_raw if landing_raw.is_absolute() else transplant / landing_raw
        landing = landing.resolve()

        model = invocation.model
        slug = normalize_model_name(model)

        base_paths = tuple(
            Path(path).expanduser().resolve() for path in invocation.paths("base_path")
        )

        base_log_dir = invocation.value("base_log_dir")
        if base_log_dir:
            base_log = Path(base_log_dir).expanduser().resolve()
        else:
            base_log = (Path(tempfile.gettempdir()) / "rsi" / slug / "base_log").resolve()

        transplant_log_dir = invocation.value("transplant_log_dir")
        if transplant_log_dir:
            transplant_log = Path(transplant_log_dir).expanduser().resolve()
        else:
            transplant_log = (transplant / ".rsi" / slug / "transplant_log").resolve()

        if base_log == transplant_log:
            raise ValueError(
                "base_log_dir and transplant_log_dir must differ: the reference run "
                "must never write into the transplant's log tree"
            )

        dataset_root = invocation.value("dataset_root")
        dataset_dir = (
            Path(dataset_root).expanduser().resolve()
            if dataset_root
            else dataset_dir_for(landing, model)
        )

        resolved_run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        if run_root is not None:
            run_dir = Path(run_root).expanduser().resolve()
        else:
            run_dir = (transplant_log / "rsi" / slug / resolved_run_id).resolve()

        spec_raw = invocation.value("spec_path")
        spec_path = Path(spec_raw).expanduser().resolve() if spec_raw else None

        return cls(
            invocation=invocation,
            model=model,
            slug=slug,
            base_paths=base_paths,
            transplant_path=transplant,
            landing_dir=landing,
            scope=invocation.value("scope") or "all",
            base_log_dir=base_log,
            transplant_log_dir=transplant_log,
            dataset_dir=dataset_dir,
            run_dir=run_dir,
            run_id=resolved_run_id,
            skills_root=Path(skills_root).resolve() if skills_root else default_skills_root(),
            spec_path=spec_path,
            loss_rel_tol=loss_rel_tol,
            grad_rel_tol=grad_rel_tol,
            agent_timeout_s=agent_timeout_s,
        )

    # -- serialization -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "slug": self.slug,
            "base_paths": [str(path) for path in self.base_paths],
            "transplant_path": str(self.transplant_path),
            "landing_dir": str(self.landing_dir),
            "dataset_dir": str(self.dataset_dir),
            "scope": self.scope,
            "base_log_dir": str(self.base_log_dir),
            "transplant_log_dir": str(self.transplant_log_dir),
            "run_dir": str(self.run_dir),
            "run_id": self.run_id,
            "skills_root": str(self.skills_root),
            "loss_rel_tol": self.loss_rel_tol,
            "grad_rel_tol": self.grad_rel_tol,
            "agent_timeout_s": self.agent_timeout_s,
            "invocation": self.invocation.to_dict(),
        }

    def skills_for_scope(self) -> tuple[str, ...]:
        """Which skills a single run should execute."""

        if self.invocation.skill == SKILL_MODEL_ADAPTATION:
            return (SKILL_MODEL_ADAPTATION, SKILL_PRECISION_ALIGNMENT)
        return (SKILL_PRECISION_ALIGNMENT,)

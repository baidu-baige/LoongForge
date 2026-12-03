# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The RSI scheduler: intake -> preflight -> model-adaptation -> precision -> report."""

from __future__ import annotations

import hashlib
import json
import shutil
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

from .config import RunConfig
from .dataset_layout import LayoutConflict, apply_flatten, plan_flatten, validate_flat
from .gates import (
    FAIL,
    PASS,
    SKIP,
    GateResult,
    has_failures,
    parity_gates,
    preflight,
    structural_gates,
)
from .invocation import SKILL_MODEL_ADAPTATION, SKILL_PRECISION_ALIGNMENT
from .paths import ensure_dir, sha256_file
from .report import write_report
from .runner import AgentBackend, AgentResult, NullBackend
from .skills import SkillPrompt, build_skill_prompt
from .state import StateStore
from .synthesis import synthesize_profile
from .workspace import TempWorkspace, temp_root

__all__ = ["Pipeline", "RunReport", "StageResult"]


@dataclass(frozen=True)
class StageResult:
    name: str
    status: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass
class RunReport:
    status: str
    model: str
    slug: str
    run_id: str
    run_dir: Path
    stages: list[StageResult] = field(default_factory=list)
    gates: list[GateResult] = field(default_factory=list)
    agent_results: list[AgentResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "model": self.model,
            "slug": self.slug,
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "stages": [stage.to_dict() for stage in self.stages],
            "gates": [gate.to_dict() for gate in self.gates],
            "agents": [result.to_dict() for result in self.agent_results],
        }


class Pipeline:
    def __init__(
        self,
        config: RunConfig,
        backend: AgentBackend | None,
        *,
        run_root: Path | str | None = None,
        apply_layout: bool = True,
        skip_precision: bool = False,
        resume: bool = False,
        synth_backend: AgentBackend | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.synth_backend = synth_backend
        self.run_dir = Path(run_root).expanduser().resolve() if run_root else config.run_dir
        self.apply_layout = apply_layout
        self.skip_precision = skip_precision
        self.resume = resume
        self.stages: list[StageResult] = []
        self.gates: list[GateResult] = []
        self.agent_results: list[AgentResult] = []
        self.state = StateStore(self.run_dir / "state.json", _fingerprint(config))

    # -- public ------------------------------------------------------------
    def run(self) -> RunReport:
        """Run the pipeline, cleaning the per-run profile workspace afterwards."""

        workspace = None
        try:
            if self._needs_profile():
                workspace = TempWorkspace(self.config.run_id)
                workspace.create()
                if not self._synthesize_profile(workspace.path):
                    return self._finish("BLOCKED")
            return self._run()
        finally:
            if workspace is not None:
                workspace.cleanup()
            self._cleanup_temp_spec()

    def _cleanup_temp_spec(self) -> None:
        """Remove a ``--spec-path`` profile that lives under ``temp/``.

        Profiles handed in from the temporary area are per-run artifacts: the
        migration ends, the profile goes. A profile outside ``temp/`` is the
        caller's and is never touched.
        """

        spec = self.config.spec_path
        if spec is None:
            return
        parent = spec.resolve().parent
        root = temp_root().resolve()
        try:
            parent.relative_to(root)
        except ValueError:
            return
        shutil.rmtree(parent, ignore_errors=True)
        try:
            root.rmdir()
        except OSError:
            pass

    def _needs_profile(self) -> bool:
        return getattr(self.backend, "name", "") == "builtin" and self.config.spec_path is None

    def _synthesize_profile(self, workspace: Path) -> bool:
        """Author the port profile for this run inside ``workspace``."""

        log_path = self.run_dir / "logs" / "profile-synthesis.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        backend = self.synth_backend
        with open(log_path, "w", encoding="utf-8") as log:
            log.write(f"[rsi] workspace={workspace}\n")
            if backend is None or isinstance(backend, NullBackend) or backend.name == "none":
                detail = (
                    "no profile and no synthesis backend: pass --spec-path, or "
                    "--synth-agent claude|codex|command (with --synth-cmd)"
                )
                log.write(f"[rsi] ERROR: {detail}\n")
                self.stages.append(StageResult("profile-synthesis", "blocked", detail))
                return False
            try:
                spec_path = synthesize_profile(self.config, backend, workspace, log)
            except Exception as exc:  # noqa: BLE001 - surfaced as a blocked stage
                log.write(f"[rsi] ERROR: {exc}\n")
                self.stages.append(StageResult("profile-synthesis", "blocked", str(exc)))
                return False
            self.config = replace(self.config, spec_path=spec_path)
            log.write(f"[rsi] spec={spec_path}\n")
        self.stages.append(StageResult("profile-synthesis", PASS, f"profile: {spec_path}"))
        return True

    def _run(self) -> RunReport:
        pre_gates = preflight(self.config)
        pre_gates.append(
            GateResult(
                "preflight.agent",
                PASS if self.backend is not None and not isinstance(self.backend, NullBackend) else FAIL,
                f"backend={getattr(self.backend, 'name', 'none')}"
                if self.backend is not None
                else "no agent backend",
            )
        )
        self.gates.extend(pre_gates)

        try:
            self._prepare_dirs()
            self._write_json(self.run_dir / "invocation.json", self.config.invocation.to_dict())
            self._write_json(self.run_dir / "config.json", self.config.to_dict())
        except OSError as exc:
            self.stages.append(StageResult("intake", "blocked", f"cannot prepare run dir: {exc}"))
            return self._finish("BLOCKED", write=False)

        self.stages.append(StageResult("intake", PASS, f"run dir: {self.run_dir}"))

        if has_failures(pre_gates):
            detail = "; ".join(
                f"{gate.name}: {gate.detail}" for gate in pre_gates if gate.status == FAIL
            )
            self.stages.append(StageResult("preflight", "blocked", detail))
            return self._finish("BLOCKED")
        self.stages.append(StageResult("preflight", PASS, "all preflight gates passed"))

        if self.config.invocation.skill == SKILL_MODEL_ADAPTATION:
            adaptation = self._run_model_adaptation()
            self.stages.append(adaptation)
            if adaptation.status != PASS:
                return self._finish("FAIL")

        precision = self._run_precision_alignment()
        self.stages.append(precision)
        if precision.status not in (PASS, SKIP):
            return self._finish("FAIL")

        return self._finish("PASS")

    # -- stages ------------------------------------------------------------
    def _run_model_adaptation(self) -> StageResult:
        if self.resume and self.state.is_done(SKILL_MODEL_ADAPTATION):
            self.gates.extend(structural_gates(self.config))
            return StageResult(SKILL_MODEL_ADAPTATION, PASS, "resumed from state.json")

        ensure_dir(self.config.dataset_dir)
        pre_layout = self._flatten("pre")
        prompt = build_skill_prompt(self.config, SKILL_MODEL_ADAPTATION)
        result = self._run_skill(prompt)

        post_layout = self._flatten("post")
        layout_report = {
            "dataset_dir": str(self.config.dataset_dir),
            "rule": "only regular files and one 'transforms' sub-directory",
            "apply_layout": self.apply_layout,
            "pre": pre_layout,
            "post": post_layout,
            "violations": post_layout["violations"],
        }
        self._write_json(self.run_dir / "dataset_layout.json", layout_report)

        gates = structural_gates(self.config)
        if pre_layout["error"] or post_layout["error"]:
            gates.append(
                GateResult(
                    "structure.dataset_flatten",
                    FAIL,
                    pre_layout["error"] or post_layout["error"],
                )
            )
        if post_layout["violations"]:
            gates.append(
                GateResult(
                    "structure.dataset_flatten",
                    FAIL,
                    "; ".join(post_layout["violations"]),
                )
            )
        self.gates.extend(gates)

        ok = result.ok and not has_failures(gates)
        detail = (
            f"agent rc={result.returncode}, log={result.log_path}, "
            f"moved={len(post_layout['manifest'].get('moved', []))}"
        )
        if not ok:
            failures = [gate.name for gate in gates if gate.status == FAIL]
            detail += f", failed gates={failures or ['agent']}"
        return StageResult(SKILL_MODEL_ADAPTATION, PASS if ok else FAIL, detail)

    def _run_precision_alignment(self) -> StageResult:
        if self.skip_precision:
            return StageResult(SKILL_PRECISION_ALIGNMENT, SKIP, "disabled by --skip-precision")

        if self.resume and self.state.is_done(SKILL_PRECISION_ALIGNMENT):
            self.gates.extend(parity_gates(self.config))
            return StageResult(SKILL_PRECISION_ALIGNMENT, PASS, "resumed from state.json")

        prompt = build_skill_prompt(self.config, SKILL_PRECISION_ALIGNMENT)
        result = self._run_skill(prompt)
        gates = parity_gates(self.config)
        self.gates.extend(gates)

        ok = result.ok and not has_failures(gates)
        detail = f"agent rc={result.returncode}, log={result.log_path}"
        if not ok:
            failures = [gate.name for gate in gates if gate.status == FAIL]
            detail += f", failed gates={failures or ['agent']}"
        return StageResult(SKILL_PRECISION_ALIGNMENT, PASS if ok else FAIL, detail)

    # -- helpers -----------------------------------------------------------
    def _run_skill(self, prompt: SkillPrompt) -> AgentResult:
        if self.backend is None:
            raise RuntimeError("no agent backend")
        result = self.backend.run(
            prompt,
            cwd=self.config.transplant_path,
            timeout_s=self.config.agent_timeout_s,
        )
        self.agent_results.append(result)
        self._write_json(self.run_dir / "logs" / f"{prompt.skill}.agent.json", result.to_dict())
        return result

    def _flatten(self, tag: str) -> dict:
        try:
            plan = plan_flatten(self.config.dataset_dir)
        except (OSError, FileNotFoundError) as exc:
            return {
                "tag": tag,
                "manifest": {},
                "violations": [str(exc)],
                "error": str(exc),
            }

        error = ""
        try:
            manifest = apply_flatten(
                plan,
                manifest_path=self.run_dir / f"dataset_layout_{tag}.json",
                dry_run=not self.apply_layout,
            )
        except (LayoutConflict, OSError) as exc:
            manifest = plan.to_dict()
            error = str(exc)

        return {
            "tag": tag,
            "manifest": manifest,
            "violations": validate_flat(self.config.dataset_dir),
            "error": error,
        }

    def _prepare_dirs(self) -> None:
        for path in (
            self.run_dir,
            self.config.artifact_dir,
            self.config.prompt_dir,
            self.config.log_dir,
        ):
            ensure_dir(path)

    def _finish(self, status: str, *, write: bool = True) -> RunReport:
        self.stages.append(StageResult("report", PASS, f"{self.run_dir / 'RSI_REPORT.md'}"))
        report = RunReport(
            status=status,
            model=self.config.model,
            slug=self.config.slug,
            run_id=self.config.run_id,
            run_dir=self.run_dir,
            stages=list(self.stages),
            gates=list(self.gates),
            agent_results=list(self.agent_results),
        )
        if write:
            try:
                write_report(report, self.config)
            except OSError:
                # The verdict still stands; the caller prints it.  A blocked run
                # must not be masked by an unwritable report directory.
                pass
        return report

    def _write_json(self, path: Path, payload: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)


def _fingerprint(config: RunConfig) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(config.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for skill in (SKILL_MODEL_ADAPTATION, SKILL_PRECISION_ALIGNMENT):
        card = config.skills_root / skill / "SKILL.md"
        if card.is_file():
            digest.update(sha256_file(card).encode("ascii"))
    return digest.hexdigest()

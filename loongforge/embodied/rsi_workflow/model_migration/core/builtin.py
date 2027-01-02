# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Built-in skill executor driven by a port profile.

The RSI core is model-agnostic. Everything that names a model — BASE source
layout, generated module names, import rewrites, templates, parity-probe
dimensions — lives in a *port profile* plugin supplied at invocation time
through ``spec_path`` (see :mod:`.port`).

This module only:
1. builds a :class:`~.port.PortContext` from the skill payload,
2. loads ``generator.py`` / ``probe.py`` from the profile,
3. calls its ``generate(ctx)`` / ``probe(ctx)`` entry point,
4. adds model-agnostic compile checks, and
5. writes the artifact the scheduler gates on.

A profile is plain data plus two Python files; it is not part of the RSI
package, so the scheduler stays reusable for any model.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from .port import PortContext, compile_sources, load_plugin, load_spec, resolve_spec_path
from .runner import AgentResult, _log_path
from .skills import SkillPrompt

__all__ = ["BuiltinAgent"]


class BuiltinAgent:
    """In-process executor for one port profile."""

    def __init__(self) -> None:
        self.name = "builtin"

    # ------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------

    def run(self, prompt: SkillPrompt, cwd: Path, timeout_s: int) -> AgentResult:
        log_path = _log_path(prompt)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                log.write(f"[rsi-builtin] skill={prompt.skill}\n[rsi-builtin] cwd={cwd}\n\n")
                log.flush()
                ctx = self._context(prompt, log)
                if prompt.skill == "model-adaptation":
                    rc, detail = self._generate(ctx)
                elif prompt.skill == "precision-alignment":
                    rc, detail = self._probe(ctx)
                else:
                    rc, detail = 1, f"builtin does not handle skill '{prompt.skill}'"
                log.write(f"\n[rsi-builtin] done rc={rc} {detail}\n")
        except Exception as exc:  # noqa: BLE001 - reported through the artifact
            with open(log_path, "a", encoding="utf-8") as log:
                traceback.print_exc(file=log)
            self._write_failure_artifact(prompt, str(exc))
            return AgentResult(self.name, 1, log_path, time.monotonic() - started, str(exc))
        return AgentResult(
            self.name, rc, log_path, time.monotonic() - started, "" if rc == 0 else detail
        )

    def _write_failure_artifact(self, prompt: SkillPrompt, detail: str) -> None:
        """Record a profile/context error where the scheduler looks for it."""
        raw = prompt.payload.get("artifact_path")
        if not raw:
            return
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "skill": prompt.skill,
                    "model": prompt.payload.get("slug", ""),
                    "status": "fail",
                    "summary": detail,
                    "changed_files": [],
                    "open_issues": [detail],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # context
    # ------------------------------------------------------------------

    def _context(self, prompt: SkillPrompt, log) -> PortContext:
        payload = prompt.payload
        spec_path = resolve_spec_path(payload)
        spec = load_spec(spec_path)
        log.write(f"[rsi-builtin] port profile: {spec_path}\n")

        return PortContext(
            model=str(payload["model"]),
            slug=str(payload["slug"]),
            base_paths=tuple(Path(path) for path in payload.get("base_paths", [])),
            transplant=Path(payload["transplant_path"]),
            landing=Path(payload["landing_dir"]),
            dataset_dir=Path(payload["dataset_dir"]),
            run_dir=Path(payload["run_dir"]),
            base_log_dir=Path(payload["base_log_dir"]),
            transplant_log_dir=Path(payload["transplant_log_dir"]),
            spec_path=spec_path,
            spec=spec,
            log=log,
        )

    # ------------------------------------------------------------------
    # model-adaptation
    # ------------------------------------------------------------------

    def _generate(self, ctx: PortContext) -> tuple[int, str]:
        module = load_plugin(ctx, "generator")
        if module is None or not hasattr(module, "generate"):
            detail = "port profile has no generator plugin exposing generate(ctx)"
            ctx.log.write(f"[rsi-builtin] ERROR: {detail}\n")
            self._write_adaptation_artifact(
                ctx, "fail", detail, [], [detail], {}, {}
            )
            return 1, detail

        result = module.generate(ctx) or {}
        errors = [str(item) for item in result.get("errors") or []]

        compiled, compile_errors = compile_sources(ctx.slug, ctx.landing, ctx.dataset_dir)
        contract = dict(result.get("contract") or {})
        contract.update(compiled)
        errors.extend(compile_errors)

        status = "pass" if result.get("status") == "pass" and not errors else "fail"
        summary = str(result.get("summary") or "")
        registration = dict(result.get("registration") or {})
        changed = [str(path) for path in result.get("changed_files") or []]

        self._write_adaptation_artifact(
            ctx, status, summary, changed, errors, contract, registration
        )
        return (0 if status == "pass" else 1), summary

    def _write_adaptation_artifact(
        self,
        ctx: PortContext,
        status: str,
        summary: str,
        changed: list[str],
        errors: list[str],
        contract: dict,
        registration: dict,
    ) -> None:
        path = ctx.run_dir / "artifacts" / "model-adaptation.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "skill": "model-adaptation",
                    "model": ctx.slug,
                    "status": status,
                    "summary": summary,
                    "changed_files": changed,
                    "registration": registration,
                    "contract": contract,
                    "dataset_layout": {"flattened": True, "violations": []},
                    "open_issues": errors,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # precision-alignment
    # ------------------------------------------------------------------

    def _probe(self, ctx: PortContext) -> tuple[int, str]:
        module = load_plugin(ctx, "probe")
        artifact_path = ctx.run_dir / "artifacts" / "precision-alignment.json"

        if module is None or not hasattr(module, "probe"):
            detail = "port profile has no probe plugin exposing probe(ctx)"
            ctx.log.write(f"[rsi-builtin] ERROR: {detail}\n")
            self._write_alignment_artifact(
                ctx, artifact_path, "fail", detail, None, None, None, {}
            )
            return 1, detail

        ctx.log.write("[rsi-builtin] running step-1 proxy parity probe...\n")
        ctx.log.flush()
        try:
            result = module.probe(ctx) or {}
        except Exception as exc:  # noqa: BLE001 - recorded as a failed probe
            traceback.print_exc(file=ctx.log)
            detail = f"probe error: {exc}"
            self._write_alignment_artifact(
                ctx, artifact_path, "fail", detail, None, None, None, {}
            )
            return 1, detail

        status = "pass" if result.get("status") == "pass" else "fail"
        step1 = result.get("step1") or {}
        loss_rel = step1.get("loss_rel_diff")
        grad_rel = step1.get("max_grad_rel_diff")
        summary = (
            f"proxy step-1 parity status={status} loss_rel={loss_rel} "
            f"grad_rel={grad_rel} grads_compared={step1.get('grad_tensors_compared')}"
        )
        ctx.log.write(f"[rsi-builtin] {summary}\n")

        evidence_dir = ctx.run_dir / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "step1_result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self._write_alignment_artifact(
            ctx,
            artifact_path,
            status,
            summary,
            loss_rel,
            grad_rel,
            result.get("finite") or {},
            result,
        )
        return (0 if status == "pass" else 1), summary

    def _write_alignment_artifact(
        self,
        ctx: PortContext,
        path: Path,
        status: str,
        summary: str,
        loss_rel,
        grad_rel,
        finite: dict,
        result: dict,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        bitwise = loss_rel == 0.0 and grad_rel == 0.0
        path.write_text(
            json.dumps(
                {
                    "skill": "precision-alignment",
                    "model": ctx.slug,
                    "status": status,
                    "summary": summary,
                    "parity": "bitwise" if bitwise else "band",
                    "step1_loss_rel_diff": loss_rel if loss_rel is not None else -1.0,
                    "max_grad_rel_diff": grad_rel if grad_rel is not None else -1.0,
                    "band": {"runs_base": 1, "runs_transplant": 1},
                    "logs": {
                        "base": str(ctx.base_log_dir),
                        "transplant": str(ctx.transplant_log_dir),
                    },
                    "finite": finite,
                    "open_issues": [] if status == "pass" else [summary],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

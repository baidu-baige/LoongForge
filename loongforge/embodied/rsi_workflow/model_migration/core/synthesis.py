# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Runtime synthesis of a port profile.

A deterministic ``builtin`` run needs a profile (``generator.py`` / ``probe.py``)
but the RSI tree must stay model-agnostic.  When the invocation carries no
``spec_path``, the pipeline asks the configured synthesis backend to produce one
inside the run's temporary workspace.  The backend is an ordinary
:class:`~.runner.AgentBackend`, so ``claude``, ``codex`` or any command that
reads a prompt can do the work; the result is executed deterministically and
deleted with the workspace afterwards.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import RunConfig
from .runner import AgentBackend
from .skills import SkillPrompt

__all__ = ["build_synthesis_prompt", "synthesize_profile"]

SYNTHESIS_SKILL = "profile-synthesis"


def synthesize_profile(
    config: RunConfig,
    backend: AgentBackend,
    workspace: Path,
    log,
) -> Path:
    """Run ``backend`` to write a profile into ``workspace``; return spec path."""

    prompt = build_synthesis_prompt(config, workspace)
    result = backend.run(prompt, cwd=Path.cwd(), timeout_s=config.agent_timeout_s)
    log.write(
        f"[rsi] profile synthesis backend={backend.name} rc={result.returncode} "
        f"log={result.log_path}\n"
    )
    if not result.ok:
        raise RuntimeError(
            f"port-profile synthesis failed (backend={backend.name}, "
            f"rc={result.returncode}): {result.error or result.log_path}"
        )

    spec_path = workspace / "spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(
            f"profile synthesis produced no spec.json in {workspace}"
        )
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for key in ("generator", "probe"):
        relative = spec.get(key)
        if not relative:
            raise ValueError(f"profile synthesis: spec.json is missing {key!r}")
        plugin = (workspace / relative).resolve()
        if not plugin.is_file():
            raise FileNotFoundError(
                f"profile synthesis: {key} module declared but missing: {plugin}"
            )
        try:
            compile(plugin.read_text(encoding="utf-8"), str(plugin), "exec")
        except SyntaxError as exc:
            raise RuntimeError(
                f"profile synthesis: {plugin} does not compile: {exc.msg} (line {exc.lineno})"
            ) from exc
    return spec_path


def build_synthesis_prompt(config: RunConfig, workspace: Path) -> SkillPrompt:
    """Prompt asking an agent to author the port profile for this run."""

    skill_md = config.skills_root / "model-adaptation" / "SKILL.md"
    base_block = "\n".join(f"  - {path}" for path in config.base_paths) or "  (none)"

    text = f"""# RSI port-profile synthesis — {config.model}

You are writing the deterministic port profile for one model migration. The
RSI scheduler itself carries no model knowledge; everything that names this
model, locates its sources, or renders its code must end up in the files you
write below.

## Inputs (read-only)

- model: `{config.model}` (slug: `{config.slug}`)
- BASE roots:\n{base_block}
- skill card: `{skill_md}`
- transplant root (writable, but do NOT write the profile there): `{config.transplant_path}`
- landing dir: `{config.landing_dir}`

## Output directory (temporary)

`{workspace}`

Write exactly these three files there:

1. `spec.json`
   ```json
   {{"model": "{config.model}", "generator": "generator.py", "probe": "probe.py"}}
   ```
   Any extra keys are passed to the plugins as `ctx.spec`.

2. `generator.py` exposing `generate(ctx) -> dict` with keys:
   - `status`: `"pass" | "fail"`
   - `summary`: one paragraph
   - `changed_files`: list of paths written
   - `registration`: object of registry → bool
   - `contract`: object of check → bool
   - `errors`: list of strings

3. `probe.py` exposing `probe(ctx) -> dict` with keys:
   - `status`: `"pass" | "fail"`
   - `step1`: {{`loss_rel_diff`, `max_grad_rel_diff`, `grad_tensors_compared`}}
   - `finite`: object of check → bool

## PortContext API

`ctx` is `loongforge.embodied.rsi_workflow.model_migration.core.port.PortContext`
with: `model`, `slug`, `base_paths` (tuple[Path]), `transplant`, `landing`,
`dataset_dir`, `run_dir`, `base_log_dir`, `transplant_log_dir`, `spec_path`,
`spec` (the parsed spec.json), `log` (text stream).

## Hard rules

1. BASE is read-only: never write there.
2. Never write into `{config.skills_root}` or the RSI `core/` directory.
3. The profile is temporary — it is deleted when the run ends. Generated
   transplant code must not import it.
4. `generate(ctx)` must produce code that follows the framework conventions the
   skill card documents (flat dataset dir, registry patching, training contract).
"""

    workspace.mkdir(parents=True, exist_ok=True)
    md_path = workspace / "SYNTHESIS.md"
    json_path = workspace / "SYNTHESIS.json"
    md_path.write_text(text, encoding="utf-8")

    payload = {
        "skill": SYNTHESIS_SKILL,
        "model": config.model,
        "slug": config.slug,
        "scope": config.scope,
        "base_paths": [str(path) for path in config.base_paths],
        "transplant_path": str(config.transplant_path),
        "landing_dir": str(config.landing_dir),
        "dataset_dir": str(config.dataset_dir),
        "base_log_dir": str(config.base_log_dir),
        "transplant_log_dir": str(config.transplant_log_dir),
        "run_dir": str(config.run_dir),
        "workspace_dir": str(workspace),
        "artifact_path": str(config.run_dir / "artifacts" / "profile-synthesis.json"),
        "prompt_md": str(md_path),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return SkillPrompt(
        skill=SYNTHESIS_SKILL,
        text=text,
        md_path=md_path,
        json_path=json_path,
        payload=payload,
    )

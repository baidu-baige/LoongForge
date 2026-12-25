# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Skill discovery and prompt construction.

The scheduler never re-implements the skills: it resolves the skill card, states
the run's resolved parameters and the non-negotiable dataset/read-only rules,
and requires a machine-readable artifact when the agent is done.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import RunConfig
from .invocation import SKILL_MODEL_ADAPTATION, SKILL_PRECISION_ALIGNMENT

__all__ = [
    "SkillPrompt",
    "artifact_schema",
    "build_skill_prompt",
    "skill_dir",
    "skill_summary",
]

_SKILL_META = {
    SKILL_MODEL_ADAPTATION: {
        "title": "Model adaptation (BASE -> TRANSPLANT)",
        "action": "进行模型移植",
    },
    SKILL_PRECISION_ALIGNMENT: {
        "title": "Precision alignment (BASE ~= TRANSPLANT)",
        "action": "做精度对齐",
    },
}


def skill_dir(config: RunConfig, skill: str) -> Path:
    return config.skills_root / skill


def artifact_schema(skill: str) -> dict:
    if skill == SKILL_MODEL_ADAPTATION:
        return {
            "skill": "model-adaptation",
            "model": "<model>",
            "status": "pass | fail",
            "summary": "one paragraph",
            "changed_files": ["<path relative to transplant or absolute>"],
            "registration": {
                "model_package": True,
                "config_map": True,
                "dataset_builder": True,
                "yaml": True,
                "example": True,
            },
            "dataset_layout": {"flattened": True, "violations": []},
            "open_issues": [],
        }
    return {
        "skill": "precision-alignment",
        "model": "<model>",
        "status": "pass | fail",
        "summary": "one paragraph",
        "parity": "bitwise | band",
        "step1_loss_rel_diff": 0.0,
        "max_grad_rel_diff": 0.0,
        "band": {"runs_base": 3, "runs_transplant": 3},
        "logs": {
            "base": "<base_log_dir run>",
            "transplant": "<transplant_log_dir run>",
        },
        "open_issues": [],
    }


@dataclass(frozen=True)
class SkillPrompt:
    skill: str
    text: str
    md_path: Path
    json_path: Path
    payload: dict


def build_skill_prompt(config: RunConfig, skill: str) -> SkillPrompt:
    if skill not in _SKILL_META:
        raise ValueError(f"unknown skill '{skill}'")

    meta = _SKILL_META[skill]
    skill_root = skill_dir(config, skill)
    rules = sorted(path.name for path in (skill_root / "rules").glob("*.md")) if (skill_root / "rules").is_dir() else []
    artifact = config.artifact_path(skill)
    work_log = config.run_dir / "WORK_LOG.md"

    invocation_line = _invocation_line(config, skill)
    base_block = "\n".join(f"  - {path}" for path in config.base_paths)
    rules_block = "\n".join(f"  - {skill_root / 'rules' / name}" for name in rules) or "  (none)"

    text = f"""# RSI task: {meta['title']} — {config.model}

You are the executing agent for one LoongForge model-migration RSI run.
Follow the skill card exactly; this prompt fixes the run parameters and the
hand-off contract.

## Invocation

{invocation_line}

## Resolved parameters

- model: `{config.model}` (slug: `{config.slug}`)
- BASE roots (READ-ONLY, never edit):\n{base_block}
- TRANSPLANT root (writable): `{config.transplant_path}`
- landing dir: `{config.landing_dir}`
- dataset dir: `{config.dataset_dir}`
- scope: `{config.scope}`
- base log dir: `{config.base_log_dir}`
- transplant log dir: `{config.transplant_log_dir}`
- this run dir: `{config.run_dir}`

## Skill

- card: `{skill_root / 'SKILL.md'}`
- rules:\n{rules_block}

Read the card and the rules that match `scope` before touching code.

## Hard rules

1. BASE is read-only ground truth. Never write logs, checkpoints or probe
   output into it; redirect everything to `{config.base_log_dir}` or the run dir.
2. TRANSPLANT is the only writable code root. Keep all changes inside it, and
   land the model in the framework's existing registries instead of a parallel
   path.
3. Dataset rule: `{config.dataset_dir}` must stay flat. It may contain regular
   files and exactly one sub-directory named `transforms`; do not add any other
   sub-directory. The scheduler flattens and validates this directory before
   and after your run, so write dataset code that works from the flat layout.
4. Do not edit anything under `{config.skills_root}`.
5. `scope = all` means every rule in the skill card is in scope.

## Deliverables

Write `{artifact}` as strict JSON (no markdown fences) with this shape:

```json
{json.dumps(artifact_schema(skill), indent=2, ensure_ascii=False)}
```

Use `"status": "pass"` only when the skill's own completion criteria are met;
otherwise write `"status": "fail"`, fill `open_issues`, and exit non-zero.
Append one round of findings and evidence to `{work_log}`.

The scheduler validates the artifact and the framework registries right after
you exit, so do not report success for work you did not finish.
"""

    config.prompt_dir.mkdir(parents=True, exist_ok=True)
    md_path = config.prompt_dir / f"{skill}.md"
    json_path = config.prompt_dir / f"{skill}.json"
    payload = {
        "skill": skill,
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
        "skill_md": str(skill_root / "SKILL.md"),
        "artifact_path": str(artifact),
        "work_log": str(work_log),
        "prompt_md": str(md_path),
        "invocation": invocation_line,
        "spec_path": str(config.spec_path) if config.spec_path else None,
    }

    md_path.write_text(text, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return SkillPrompt(skill=skill, text=text, md_path=md_path, json_path=json_path, payload=payload)


def skill_summary(skill: str) -> str:
    return _SKILL_META[skill]["title"]


def _invocation_line(config: RunConfig, skill: str) -> str:
    action = _SKILL_META[skill]["action"]
    base = "、".join(str(path) for path in config.base_paths)
    return (
        f"使用skill:{skill}对{config.model}{action}，\n"
        f"base_path = {base}\n"
        f"transplant_path = {config.transplant_path}\n"
        f"landing_dir = {config.landing_dir.relative_to(config.transplant_path) if _inside(config.landing_dir, config.transplant_path) else config.landing_dir}\n"
        f"scope = {config.scope}\n"
        f"base_log_dir = {config.base_log_dir}\n"
        f"transplant_log_dir = {config.transplant_log_dir}"
    )


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True

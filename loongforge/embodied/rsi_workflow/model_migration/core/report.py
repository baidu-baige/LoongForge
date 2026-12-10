# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Human and machine readable run reports."""

from __future__ import annotations

import json
from pathlib import Path

from .config import RunConfig

__all__ = ["write_report"]


def write_report(report, config: RunConfig) -> tuple[Path, Path]:
    run_dir = config.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "RSI_REPORT.json"
    md_path = run_dir / "RSI_REPORT.md"

    payload = report.to_dict()
    payload["schema"] = "loongforge.rsi.model-migration/v1"
    payload["paths"] = config.to_dict()
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines: list[str] = [
        f"# RSI model migration — {config.model}",
        "",
        f"- status: **{report.status}**",
        f"- slug: `{config.slug}`",
        f"- run id: `{config.run_id}`",
        f"- run dir: `{config.run_dir}`",
        f"- scope: `{config.scope}`",
        f"- transplant: `{config.transplant_path}`",
        f"- landing dir: `{config.landing_dir}`",
        f"- dataset dir: `{config.dataset_dir}`",
        "",
        "## Stages",
        "",
        "| stage | status | detail |",
        "|---|---|---|",
    ]
    for stage in report.stages:
        lines.append(f"| {stage.name} | {stage.status} | {_cell(stage.detail)} |")

    lines += ["", "## Gates", "", "| gate | status | detail |", "|---|---|---|"]
    for gate in report.gates:
        lines.append(f"| {gate.name} | {gate.status} | {_cell(gate.detail)} |")

    lines += ["", "## Artifacts", ""]
    artifacts = sorted(config.artifact_dir.glob("*.json")) if config.artifact_dir.is_dir() else []
    if artifacts:
        lines += [f"- `{path}`" for path in artifacts]
    else:
        lines.append("- (none yet)")

    lines += ["", "## Next actions", ""]
    failures = [gate for gate in report.gates if gate.status == "fail"]
    if report.status == "PASS":
        lines.append("- Migration and precision evidence passed the structural gates.")
        lines.append("- Run the skill's own full parity procedure before publishing a number.")
    elif failures:
        lines += [f"- Fix `{gate.name}`: {gate.detail}" for gate in failures]
    else:
        lines.append("- Inspect the stage logs under `logs/` and rerun with `--resume`.")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")

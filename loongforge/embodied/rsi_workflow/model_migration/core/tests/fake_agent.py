# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic stand-in for a skill agent, used by the scheduler self-test.

It reads the structured prompt written by ``core.skills`` and performs the
minimal, observable landing a real agent would: package + registrations + YAML +
example + a deliberately nested dataset tree (the scheduler must flatten it) +
the required artifact JSON.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)


def main() -> int:
    payload = json.loads(Path(os.environ["RSI_PROMPT_JSON"]).read_text())
    skill = payload["skill"]
    landing = Path(payload["landing_dir"])
    transplant = Path(payload["transplant_path"])
    slug = payload["slug"]
    run_dir = Path(payload["run_dir"])
    artifact = Path(payload["artifact_path"])

    _write(run_dir / "WORK_LOG.md", f"# {slug}\n\n- skill: {skill}\n")

    if skill == "model-adaptation":
        model_dir = landing / "model" / slug
        _write(model_dir / "__init__.py", '"""fake migrated model package."""\n')
        _write(model_dir / "modeling.py", "class Model:\n    pass\n")

        _append(landing / "train" / "config_map.py", f'    "{slug}": None,\n')

        dataset_dir = Path(payload["dataset_dir"])
        # A package-shaped tree on purpose: the scheduler must flatten it.
        _write(dataset_dir / "__init__.py", "")
        _write(dataset_dir / "legacy" / "reader.py", "READER = True\n")
        _write(dataset_dir / "legacy" / "transforms" / "ops.py", "OPS = True\n")

        _append(
            landing / "data" / "datasets" / "dataset_builder.py",
            f'    "{slug}": None,\n',
        )

        _write(transplant / "configs" / "models" / "embodied" / f"{slug}.yaml", "model: {}\n")
        _write(transplant / "examples" / "embodied" / slug / "run.sh", "#!/bin/bash\n")

        base_log = Path(payload["base_log_dir"])
        transplant_log = Path(payload["transplant_log_dir"])
        _write(base_log / "baseline.log", "base ran\n")
        _write(transplant_log / "transplant.log", "transplant ran\n")

        _write(
            artifact,
            json.dumps(
                {
                    "skill": skill,
                    "model": payload["model"],
                    "status": "pass",
                    "summary": "fake migration for scheduler self-test",
                    "changed_files": [str(model_dir), str(dataset_dir)],
                    "registration": {
                        "model_package": True,
                        "config_map": True,
                        "dataset_builder": True,
                        "yaml": True,
                        "example": True,
                    },
                    "dataset_layout": {"flattened": True, "violations": []},
                    "open_issues": [],
                },
                indent=2,
            )
            + "\n",
        )
    else:
        _write(Path(payload["base_log_dir"]) / "parity.log", "base parity\n")
        _write(Path(payload["transplant_log_dir"]) / "parity.log", "transplant parity\n")
        _write(
            artifact,
            json.dumps(
                {
                    "skill": skill,
                    "model": payload["model"],
                    "status": "pass",
                    "summary": "fake bitwise parity for scheduler self-test",
                    "parity": "bitwise",
                    "step1_loss_rel_diff": 0.0,
                    "max_grad_rel_diff": 0.0,
                    "band": {"runs_base": 3, "runs_transplant": 3},
                    "logs": {
                        "base": str(Path(payload["base_log_dir"])),
                        "transplant": str(Path(payload["transplant_log_dir"])),
                    },
                    "open_issues": [],
                },
                indent=2,
            )
            + "\n",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

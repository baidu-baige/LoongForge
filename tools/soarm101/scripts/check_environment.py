# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Check fixed repositories and optionally import the existing lightweight transport."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tomllib

TOOL_ROOT = Path(__file__).resolve().parents[1]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
    ).stdout


def check_repositories() -> dict:
    baseline = json.loads(
        (TOOL_ROOT / "compatibility.json").read_text(encoding="utf-8")
    )
    for name, expected in baseline["repositories"].items():
        repo = (TOOL_ROOT / expected["path"]).resolve()
        if name == "lerobot" and not repo.is_dir():
            print("NOT RUN: optional LeRobot reference checkout is absent")
            continue
        actual_revision = git(repo, "rev-parse", "HEAD").strip()
        if actual_revision != expected["revision"] and (name != "loongforge" or
                git(repo, "merge-base", expected["revision"], "HEAD").strip() != expected["revision"]):
            raise ValueError(f"{name} revision differs from baseline: {actual_revision}")
        changes = [path for path in git(repo, "diff", "--name-only", "HEAD", "-z").split("\0") if path]
        changes += [path for path in git(repo, "ls-files", "--others", "--exclude-standard", "-z").split("\0") if path]
        prefix = expected.get("allowed_changes_prefix")
        forbidden = changes if prefix is None else [path for path in changes if not path.startswith(prefix)]
        if forbidden:
            raise ValueError(f"{name} has forbidden changes: {forbidden}")
        if git(repo, "diff", "--name-only", "--diff-filter=U").strip():
            raise ValueError(f"{name} has unresolved merge conflicts")
        print(f"PASS: {name} revision and allowed change scope")
    project = tomllib.loads((TOOL_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    source = project["tool"]["uv"]["sources"]["lerobot"]
    if source["rev"] != baseline["repositories"]["lerobot"]["revision"]:
        raise ValueError("LeRobot dependency revision differs from baseline")
    return baseline


def check_transport(baseline: dict) -> None:
    expected = baseline["repositories"]["loongforge"]
    if importlib.metadata.version("LoongForge") != expected["version"]:
        raise ValueError("installed LoongForge version differs from baseline")
    client = importlib.import_module("loongforge.evaluation.embodied.transport.client").PolicyClient
    repo = (TOOL_ROOT / expected["path"]).resolve()
    source = Path(inspect.getfile(client)).resolve()
    if source != repo / "loongforge/evaluation/embodied/transport/client.py":
        raise ValueError("PolicyClient was not imported from the fixed LoongForge checkout")
    if "timeout" not in inspect.signature(client.request).parameters:
        raise ValueError("PolicyClient.request has no timeout parameter")
    forbidden = ("torch", "megatron", "transformer_engine", "loongforge.evaluation.embodied.factories")
    if any(name == prefix or name.startswith(prefix + ".") for name in sys.modules for prefix in forbidden):
        raise ValueError("transport imported model or GPU dependencies")
    for package in ("numpy", "msgpack", "websockets"):
        print(f"PASS: transport dependency {package}={importlib.metadata.version(package)}")
    print("PASS: existing PolicyClient imported without model/GPU dependencies; no connection opened")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-transport", action="store_true")
    args = parser.parse_args()
    try:
        if not (3, 12) <= sys.version_info[:2] < (3, 14):
            raise ValueError("Python must be >=3.12,<3.14")
        if not sys.dont_write_bytecode:
            raise ValueError("use python -B or PYTHONDONTWRITEBYTECODE=1 to protect upstream sources")
        print(f"PASS: Python {sys.version.split()[0]}, bytecode writes disabled")
        baseline = check_repositories()
        if args.check_transport:
            check_transport(baseline)
        else:
            print("NOT RUN: transport import (use --check-transport in the tool environment)")
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

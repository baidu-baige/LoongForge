# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Validate the configuration without importing LeRobot or opening devices."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = TOOL_ROOT / "tests/fixtures/loongforge_policy/config.json"
# Load only the standard-library contract module: importing the package would
# register the LeRobot config when control dependencies are available.
_spec = importlib.util.spec_from_file_location(
    "soarm_contract_check", TOOL_ROOT / "src/lerobot_policy_loongforge/contract.py",
)
assert _spec is not None and _spec.loader is not None
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
ACTION_NAMES = _contract.ACTION_NAMES
validate_config = _contract.validate_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--require-deployment-ready", action="store_true")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        validate_config(config, deployment_ready=args.require_deployment_ready)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1
    print("PASS: configuration structure")
    if not args.require_deployment_ready:
        print("NOT VERIFIED: checkpoint semantics and complete hardware limits; no deployment approval")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Public open-source entry for VPP2 RoboDojo EE16 evaluation.
# Fill /absolute/path/to/... in the YAML first.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
CONFIG=${CONFIG:-${SCRIPT_DIR}/configs/robodojo/robodojo_all_tasks_parallel.yaml}
if [[ "${CONFIG}" != /* ]]; then
  CONFIG=${REPO_ROOT}/${CONFIG}
fi

export PYTHONPATH=${REPO_ROOT}:${REPO_ROOT}/loongforge/evaluation/embodied:${PYTHONPATH:-}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Keep Isaac Sim Kits on the container's default threading environment (official baseline parity);
# robodojo_runner.start_policy_server caps OpenMP/BLAS threads to 1 on the CPU bridge processes.

ORCHESTRATOR_PYTHON=${ORCHESTRATOR_PYTHON:-python3}
"${ORCHESTRATOR_PYTHON}" -m loongforge.evaluation.embodied.orchestrator.run --config "${CONFIG}"

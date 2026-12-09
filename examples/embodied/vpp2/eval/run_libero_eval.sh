#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
# Serial standard baseline: same task-isolated coordinator, N=1.
# CONFIG overrides the YAML; --loongforge-root / --output-dir are forwarded.
set -euo pipefail

SCRIPT_DIR=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
export REPO_ROOT=${REPO_ROOT:-$(realpath "${SCRIPT_DIR}/../../../..")}
export CONFIG=${CONFIG:-${SCRIPT_DIR}/configs/libero/libero_standard.yaml}
# Share strict launch/audit logic, not a second scheduling implementation.
exec bash "${SCRIPT_DIR}/run_libero_eval_parallel.sh" "$@"

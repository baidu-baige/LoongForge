#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
CONFIG_PATH="${1:-${SCRIPT_DIR}/configs/vlabench/smoke.yaml}"
# PYTHON_BIN must point to the VLABench simulator Python (coordinator spawns
# sim workers with sys.executable; server.python in YAML launches policy servers).
PYTHON_BIN="${PYTHON_BIN:-python3}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
SIM_THREADS="${VLABENCH_SIM_CPU_THREADS:-1}"
export OMP_NUM_THREADS="$SIM_THREADS"
export MKL_NUM_THREADS="$SIM_THREADS"
export OPENBLAS_NUM_THREADS="$SIM_THREADS"
export NUMEXPR_MAX_THREADS="$SIM_THREADS"
export VECLIB_MAXIMUM_THREADS="$SIM_THREADS"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

exec "${PYTHON_BIN}" -m loongforge.evaluation.embodied.orchestrator.run \
  --config "${CONFIG_PATH}"

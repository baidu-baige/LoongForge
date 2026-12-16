#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Launch GR00T-N1.6 evaluation on RoboCasa365 (MuJoCo EGL).
# Replace /path/to/... placeholders in CONFIG first, then run:
#   BENCHMARK_PYTHON=/path/to/envs/robocasa365_sim/bin/python \
#   CONFIG=examples/gr00t_n1_6/eval/configs/robocasa365/robocasa365_target50.yaml \
#     bash examples/gr00t_n1_6/eval/run_robocasa365_eval.sh

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/path/to/LoongForge}
EXAMPLE_EVAL_ROOT=${EXAMPLE_EVAL_ROOT:-${REPO_ROOT}/examples/gr00t_n1_6/eval}
CONFIG=${CONFIG:-${EXAMPLE_EVAL_ROOT}/configs/robocasa365/robocasa365_target50.yaml}
if [[ "${CONFIG}" != /* ]]; then
  CONFIG=${REPO_ROOT}/${CONFIG}
fi

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_MAX_THREADS=${NUMEXPR_MAX_THREADS:-1}
export PYTHONHASHSEED=${PYTHONHASHSEED:-42}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

BENCHMARK_PYTHON=${BENCHMARK_PYTHON:-/path/to/envs/robocasa365_sim/bin/python}

set +e
"${BENCHMARK_PYTHON}" -m loongforge.evaluation.embodied.orchestrator.run --config "${CONFIG}"
status=$?
set -e

OUTPUT_DIR=$(sed -n 's/^  output_dir: *//p' "${CONFIG}" | head -n 1)
if [[ -n "${OUTPUT_DIR}" && -d "${OUTPUT_DIR}" ]]; then
  echo
  "${BENCHMARK_PYTHON}" -m loongforge.evaluation.embodied.metrics.robocasa365_report \
    --output-dir "${OUTPUT_DIR}" \
    --reference groot_n1_6_multitask || true
fi
exit "${status}"

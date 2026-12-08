#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Parallel LIBERO entry for FastWAM: one inference service per GPU, N sim
# workers per GPU. Fill /path/to/... in
# configs/libero/libero_fastwam_parallel.yaml first.
# Override the config with CONFIG=/path/to/your.yaml.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/path/to/LoongForge-VLA}
EXAMPLE_EVAL_ROOT=${EXAMPLE_EVAL_ROOT:-${REPO_ROOT}/examples/embodied/fastwam/eval}
CONFIG=${CONFIG:-${EXAMPLE_EVAL_ROOT}/configs/libero/libero_fastwam_parallel.yaml}
if [[ "${CONFIG}" != /* ]]; then
  CONFIG=${REPO_ROOT}/${CONFIG}
fi

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
# Do NOT pin CUDA_VISIBLE_DEVICES here: the coordinator starts one inference
# service per GPU listed under `servers[].gpus` and pins each sim worker.
# Leave it unset (or list every GPU) when more than one card is used.
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/path/to/nvidia_lib:/usr/lib64}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
# Offline Wan release lookup (the model server inherits this env). Point at
# the dir that CONTAINS Wan-AI/Wan2.2-TI2V-5B, i.e. ${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.2-TI2V-5B
# resolves to the release dir with T5/VAE + google/umt5-xxl inside.
export DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH:-/path/to/models_root}

BENCHMARK_PYTHON=${BENCHMARK_PYTHON:-/path/to/libero/bin/python}
"${BENCHMARK_PYTHON}" -m loongforge.embodied.eval.orchestrator.run --config "${CONFIG}"

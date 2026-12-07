#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# MolmoSpaces (MuJoCo) evaluation of pi05 (pi05_droid_jointpos) with the LoongForge policy server.
#
# Defaults to CONFIG=configs/molmospaces/pick.yaml (MS-Bench v1 Pick, official horizon).
# Replace the /path/to placeholders there first. The official MolmoSpaces evaluator runs
# inside the benchmark python, so BENCHMARK_PYTHON must be the MolmoSpaces virtualenv
# (molmo-spaces v0.2.9 + mujoco 3.5), not the LoongForge training env. The policy server
# uses server.python from the YAML.

set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/path/to/LoongForge}
EXAMPLE_EVAL_ROOT=${EXAMPLE_EVAL_ROOT:-${REPO_ROOT}/examples/embodied/pi05/eval}
CONFIG=${CONFIG:-${EXAMPLE_EVAL_ROOT}/configs/molmospaces/pick.yaml}
if [[ "${CONFIG}" != /* ]]; then
  CONFIG=${REPO_ROOT}/${CONFIG}
fi

export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}

# Headless MuJoCo rendering and pre-downloaded MolmoSpaces assets. Override any of them
# from the shell before calling this script. Coordinated runs pin MUJOCO_EGL_DEVICE_ID
# to each server's GPU.
export MUJOCO_GL=${MUJOCO_GL:-egl}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
export MLSPACES_ASSETS_DIR=${MLSPACES_ASSETS_DIR:-/path/to/molmospaces/assets}
# Install all benchmark assets once beforehand (python -m molmo_spaces.molmo_spaces_constants):
# parallel workers must not race on the first download. The resource manager still fetches
# small version manifests at import, so keep a working proxy; localhost must bypass it.
#   export http_proxy=http://<proxy>:<port> https_proxy=http://<proxy>:<port>
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
# NLTK wordnet is downloaded on first Open/Close run; point it at a prepared corpus to
# avoid every worker fetching the index: export NLTK_DATA=<path>/nltk_data
# If the shell's LD_LIBRARY_PATH points at another python's torch, the benchmark venv's
# torch fails to import; reset it here and give the server its libs via env.ld_library_path.
#   export LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64
# Only needed when the host libGL lacks _glapi_tls_Current (EGL init fails otherwise).
#   export LD_PRELOAD=<path>/libglapi_tls_stub.so

BENCHMARK_PYTHON=${BENCHMARK_PYTHON:-/path/to/molmospaces/.venv/bin/python}
cd "${REPO_ROOT}"
exec "${BENCHMARK_PYTHON}" -m loongforge.embodied.eval.orchestrator.run --config "${CONFIG}"

#!/bin/bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
# Embodied regression centralized path configuration: the only file that needs to be modified per environment.
# Sourced by config/prepare.sh / run.sh;
# all variables are of the form ${VAR:-default}, and can be overridden via environment
# variables before running the entry-point scripts.

_EMBODIED_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# tests/embodied/config -> tests/embodied (this suite's self-contained root)
_EMBODIED_SUITE_ROOT=$(cd "${_EMBODIED_ENV_DIR}/.." && pwd)

# ── Unified root directory ────────────────────────────────────
# The data and ckpt / logs required for regression are collected under this directory:
#   ${EMBODIED_CI_ROOT}/
#   ├── vla_artifacts/        # data/ckpt (LOCAL_VLA_ARTIFACTS_ROOT)
#   ├── logs/                 # regression logs (EMBODIED_LOG_ROOT)
#   └── tools/                # optional artifact preparation tools
export EMBODIED_CI_ROOT=${EMBODIED_CI_ROOT:-"/workspace/loongforge_embodied_ci"}

# ── Data and artifacts root directory ─────────────────────────
# Training reads LOCAL_VLA_ARTIFACTS_ROOT following the <family>/{models,datasets,tokenizers} structure,
# and the default ckpt/data paths of the examples training scripts are also derived from it.
export LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"${EMBODIED_CI_ROOT}/vla_artifacts"}

# ── Regression log/result root directory (read by cli.py) ──
export EMBODIED_LOG_ROOT=${EMBODIED_LOG_ROOT:-"${EMBODIED_CI_ROOT}/logs"}

# ── baseline root directory (baseline/<chip>/<model>.json) ──
# Defaults in-repo under tests/embodied/baseline, keeping this suite self-contained
# (the llm_vlm suite owns tests/llm_vlm/baseline/{default,optional} separately).
# Override with EMBODIED_BASELINE_ROOT to point at a shared out-of-repo collection
# (e.g. when running the same checkout from multiple machines).
export EMBODIED_BASELINE_ROOT=${EMBODIED_BASELINE_ROOT:-"${_EMBODIED_SUITE_ROOT}/baseline"}

# Per-target overrides injected into the training script by execution/executor.py
# (EMBODIED_<MODEL NAME UPPERCASE>_<VAR> -> <VAR>). The DreamZero 14B full run compiles
# whole attention blocks; without deterministic mode its per-iteration loss and grad_norm
# differ by more than the 2% gate between otherwise identical runs, which the regression
# cannot distinguish from a real regression.
export EMBODIED_DREAMZERO_WAN21_14B_FULL_FSDP_DETERMINISTIC_MODE=${EMBODIED_DREAMZERO_WAN21_14B_FULL_FSDP_DETERMINISTIC_MODE:-true}

# Exercise VAP end to end on deterministic synthetic windows without an external dataset.
export EMBODIED_WALL_WM_2_0_VAP_FSDP_DATA_BACKEND="${EMBODIED_WALL_WM_2_0_VAP_FSDP_DATA_BACKEND:-synthetic_wall_wm_2_0_vap}"
export EMBODIED_WALL_WM_2_0_VAP_FSDP_TRAIN_ITERS="${EMBODIED_WALL_WM_2_0_VAP_FSDP_TRAIN_ITERS:-5}"
export EMBODIED_WALL_WM_2_0_VAP_FSDP_PER_DEVICE_BATCH_SIZE="${EMBODIED_WALL_WM_2_0_VAP_FSDP_PER_DEVICE_BATCH_SIZE:-1}"
export EMBODIED_WALL_WM_2_0_VAP_FSDP_NUM_WORKERS="${EMBODIED_WALL_WM_2_0_VAP_FSDP_NUM_WORKERS:-0}"
export EMBODIED_WALL_WM_2_0_VAP_FSDP_COMPILE_BLOCKS="${EMBODIED_WALL_WM_2_0_VAP_FSDP_COMPILE_BLOCKS:-false}"
export EMBODIED_WALL_WM_2_0_VAP_FSDP_PRETRAINED_CHECKPOINT=\
"${EMBODIED_WALL_WM_2_0_VAP_FSDP_PRETRAINED_CHECKPOINT:-${LOCAL_VLA_ARTIFACTS_ROOT}/wall_wm_2_0_vap/models/vap}"

# ── Artifact source and optional preparation tool ─────────────
export BOS_VLA_ARTIFACTS_ROOT=${BOS_VLA_ARTIFACTS_ROOT:-"bos:/path/to/vla_artifacts/"}
export BCECMD_DIR=${BCECMD_DIR:-"${EMBODIED_CI_ROOT}/tools"}
export BCECMD=${BCECMD:-"${BCECMD_DIR}/bcecmd"}

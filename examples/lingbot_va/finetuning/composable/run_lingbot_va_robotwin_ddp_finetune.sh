#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Select the RoboTwin recipe and reuse the composable LingBot-VA DDP launcher.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../../.." && pwd)"}
LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"/path/to/vla_artifacts"}

export MODEL_NAME=${MODEL_NAME:-lingbot_va_robotwin}
export CONFIG_FILE=${CONFIG_FILE:-"$LOONGFORGE_PATH/configs/models/lingbot_va/composable/lingbot_va_robotwin.yaml"}
export DATA_PATH=${DATA_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/lingbot_va/datasets/robotwin-clean-and-aug-lerobot"}
export OUTPUT_DIR=${OUTPUT_DIR:-"$LOONGFORGE_PATH/outputs/lingbot_va_composable_robotwin"}
export TRAIN_ITERS=${TRAIN_ITERS:-50000}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-8}

exec bash "$SCRIPT_DIR/run_lingbot_va_libero_ddp_finetune.sh" "$@"

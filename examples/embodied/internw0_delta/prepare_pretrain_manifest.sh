#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../.." && pwd)"}
export LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"$LOONGFORGE_PATH/artifacts/vla_artifacts"}
INPUT_MANIFEST=${INPUT_MANIFEST:-"$LOCAL_VLA_ARTIFACTS_ROOT/internw0_delta/datasets/pretrain/native/manifest.yaml"}
OUTPUT_MANIFEST=${OUTPUT_MANIFEST:-"$LOCAL_VLA_ARTIFACTS_ROOT/internw0_delta/datasets/pretrain/native/local_manifest.yaml"}

PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}" python \
    "$LOONGFORGE_PATH/tools/internw0_delta_data_preprocess/prepare_manifest.py" \
    --input-manifest "$INPUT_MANIFEST" --output-manifest "$OUTPUT_MANIFEST" "$@"

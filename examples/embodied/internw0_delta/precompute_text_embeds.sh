#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../.." && pwd)"}
export LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"$LOONGFORGE_PATH/artifacts/vla_artifacts"}
RECIPE=${RECIPE:-pretrain}
if [[ "$RECIPE" == pretrain ]]; then
    DATASET_PATH=${DATASET_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/internw0_delta/datasets/pretrain/native/manifest.yaml"}
    SOURCE_ARGS=(--manifest "$DATASET_PATH")
else
    DATASET_PATH=${DATASET_PATH:?Set DATASET_PATH to the posttraining LeRobot root(s)}
    TEXT_EMBEDDING_CACHE_DIR=${TEXT_EMBEDDING_CACHE_DIR:?Set TEXT_EMBEDDING_CACHE_DIR}
    IFS=',' read -r -a roots <<< "$DATASET_PATH"
    SOURCE_ARGS=(--output-dir "$TEXT_EMBEDDING_CACHE_DIR")
    for root in "${roots[@]}"; do SOURCE_ARGS+=(--dataset-root "$root"); done
fi

PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}" python \
    "$LOONGFORGE_PATH/tools/internw0_delta_data_preprocess/precompute_text_embeds.py" \
    "${SOURCE_ARGS[@]}" --context-len "${CONTEXT_LEN:-128}" --batch-size "${BATCH_SIZE:-8}" \
    --device "${DEVICE:-cuda}" --dtype "${DTYPE:-bfloat16}" "$@"

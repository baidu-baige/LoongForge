#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Precompute FastWAM Text Embeddings
#
# This script pre-encodes text instructions for FastWAM (Fast World Action Model)
# datasets (e.g. LIBERO, RoboTwin) into cached embedding files, so the text
# encoder does not run at every training step.
#
# Usage:
#   # Single GPU (default)
#   bash precompute_text_embeds.sh
#
#   # Multi-GPU on a single node (uses torchrun --standalone)
#   GPUS_PER_NODE=8 BATCH_SIZE=128 bash precompute_text_embeds.sh
#
#   # Auto-detect all visible GPUs
#   GPUS_PER_NODE=auto BATCH_SIZE=128 bash precompute_text_embeds.sh
#
# LOONGFORGE_PATH and LOCAL_VLA_ARTIFACTS_ROOT are set below and may be
# overridden from the environment; every variable below can also be
# overridden from the environment.
#
# Key environment variables (all optional, defaults shown resolve against
# $LOCAL_VLA_ARTIFACTS_ROOT):
#   DATASET_PATH             Root directory of the source dataset
#                            (default: $LOCAL_VLA_ARTIFACTS_ROOT/fastwam/datasets/LIBERO-fastwam/libero_10_no_noops_lerobot)
#   TEXT_EMBEDDING_CACHE_DIR Where to write the embedding cache files
#                            (default: $LOCAL_VLA_ARTIFACTS_ROOT/fastwam/datasets/text_embeds)
#   MODEL_ID                 HuggingFace model ID for the text encoder
#                            (default: Wan-AI/Wan2.2-TI2V-5B)
#   TOKENIZER_MODEL_ID       HuggingFace model ID for the tokenizer
#                            (default: Wan-AI/Wan2.1-T2V-1.3B)
#   CONTEXT_LEN              Maximum token context length  (default: 128)
#   BATCH_SIZE               Encoding batch size per GPU   (default: 8)
#   DEVICE                   Compute device (cuda / cpu)   (default: cuda)
#   DTYPE                    Model dtype (bfloat16 / float16 / float32)
#                            (default: bfloat16)
#   SAVE_DTYPE               Saved context dtype (default: same as DTYPE)
#   SAVE_WORKERS             Async save threads per process (default: 4)
#   GPUS_PER_NODE            GPUs per node (integer or "auto", default: 1)
#   NNODES                   Number of nodes (default: 1)
#                            When NNODES > 1, GPUS_PER_NODE must resolve to the same value on every node.
#   NODE_RANK                Node rank when NNODES > 1 (default: 0)
#   MASTER_ADDR              Rendezvous host when NNODES > 1 (default: localhost)
#   MASTER_PORT              Rendezvous port when NNODES > 1 (default: 29520)
#
# Example (override dataset path and cache dir on 8 GPUs):
#   GPUS_PER_NODE=8 BATCH_SIZE=128 \
#   DATASET_PATH=/data/libero \
#   TEXT_EMBEDDING_CACHE_DIR=/data/cache/fastwam_embeds \
#   bash precompute_text_embeds.sh
#
# Any extra arguments are forwarded directly to the Python script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Environment ───────────────────────────────────────────────
export LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../.." && pwd)"}
export LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"/ssd2/loongforge_embodied_ci/vla_artifacts"}

# Point DiffSynth/Wan model loader at the shared local weights directory so
# text encoder + tokenizer are resolved from disk instead of Hugging Face Hub.
export DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/fastwam/models/"}

_USER_SET_DATASET_PATH=${DATASET_PATH+1}
_USER_SET_CACHE_DIR=${TEXT_EMBEDDING_CACHE_DIR+1}

DATASET_PATH=${DATASET_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/fastwam/datasets/LIBERO-fastwam/libero_10_no_noops_lerobot"}
TEXT_EMBEDDING_CACHE_DIR=${TEXT_EMBEDDING_CACHE_DIR:-"$LOCAL_VLA_ARTIFACTS_ROOT/fastwam/datasets/text_embeds"}
MODEL_ID=${MODEL_ID:-"Wan-AI/Wan2.2-TI2V-5B"}
TOKENIZER_MODEL_ID=${TOKENIZER_MODEL_ID:-"Wan-AI/Wan2.1-T2V-1.3B"}
CONTEXT_LEN=${CONTEXT_LEN:-128}
BATCH_SIZE=${BATCH_SIZE:-8}
DEVICE=${DEVICE:-cuda}
DTYPE=${DTYPE:-bfloat16}
SAVE_DTYPE=${SAVE_DTYPE:-""}
SAVE_WORKERS=${SAVE_WORKERS:-4}

GPUS_PER_NODE=${GPUS_PER_NODE:-1}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"29520"}

if [[ "$GPUS_PER_NODE" == "auto" ]]; then
  if [[ "$DEVICE" == "cuda" ]]; then
    GPUS_PER_NODE=$(python -c "import torch; print(max(torch.cuda.device_count(), 1))" 2>/dev/null || echo 1)
  else
    GPUS_PER_NODE=1
  fi
fi

_HAS_INPUT_ARG=0
_HAS_OUTPUT_ARG=0
for _arg in "$@"; do
  case "$_arg" in
    --dataset-root|--dataset-root=*|--prompt-file|--prompt-file=*|--prompt|--prompt=*)
      _HAS_INPUT_ARG=1
      ;;
    --output-dir|--output-dir=*)
      _HAS_OUTPUT_ARG=1
      ;;
  esac
done

PY_ARGS=(
  --model-id "$MODEL_ID"
  --tokenizer-model-id "$TOKENIZER_MODEL_ID"
  --context-len "$CONTEXT_LEN"
  --batch-size "$BATCH_SIZE"
  --device "$DEVICE"
  --dtype "$DTYPE"
  --save-workers "$SAVE_WORKERS"
)

_DISPLAY_DATASET="$DATASET_PATH"
_DISPLAY_CACHE="$TEXT_EMBEDDING_CACHE_DIR"

if [[ -n "$_USER_SET_DATASET_PATH" || "$_HAS_INPUT_ARG" -eq 0 ]]; then
  PY_ARGS+=(--dataset-root "$DATASET_PATH")
else
  _DISPLAY_DATASET="(overridden via CLI args)"
fi

if [[ -n "$_USER_SET_CACHE_DIR" || "$_HAS_OUTPUT_ARG" -eq 0 ]]; then
  mkdir -p "$TEXT_EMBEDDING_CACHE_DIR"
  PY_ARGS+=(--output-dir "$TEXT_EMBEDDING_CACHE_DIR")
else
  _DISPLAY_CACHE="(overridden via CLI args)"
fi

if [[ -n "$SAVE_DTYPE" ]]; then
  PY_ARGS+=(--save-dtype "$SAVE_DTYPE")
fi

PRECOMPUTE_SCRIPT="$LOONGFORGE_PATH/loongforge/embodied/data/datasets/fastwam/transforms/precompute_text_embeds.py"

echo "════════════════════════════════════════════════════════════"
echo "  FastWAM Precompute Text Embeddings"
echo "  GPUs:       $GPUS_PER_NODE x $NNODES node(s)"
echo "  Dataset:    $_DISPLAY_DATASET"
echo "  Cache:      $_DISPLAY_CACHE"
echo "  Model:      $MODEL_ID"
echo "  Tokenizer:  $TOKENIZER_MODEL_ID"
echo "  Dtype:      compute=$DTYPE save=${SAVE_DTYPE:-$DTYPE}"
echo "════════════════════════════════════════════════════════════"

if (( NNODES > 1 )); then
  PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}" \
    torchrun \
      --nproc_per_node "$GPUS_PER_NODE" \
      --nnodes "$NNODES" \
      --node_rank "$NODE_RANK" \
      --master_addr "$MASTER_ADDR" \
      --master_port "$MASTER_PORT" \
      "$PRECOMPUTE_SCRIPT" \
      "${PY_ARGS[@]}" \
      "$@"
elif (( GPUS_PER_NODE > 1 )); then
  PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}" \
    torchrun \
      --standalone \
      --nproc_per_node "$GPUS_PER_NODE" \
      "$PRECOMPUTE_SCRIPT" \
      "${PY_ARGS[@]}" \
      "$@"
else
  PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}" \
    python \
      "$PRECOMPUTE_SCRIPT" \
      "${PY_ARGS[@]}" \
      "$@"
fi

echo "FastWAM text embedding cache: $_DISPLAY_CACHE"

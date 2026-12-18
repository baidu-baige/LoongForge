#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# ═══════════════════════════════════════════════════════════════
# run_arch_lingbot_va_robotwin_ddp_finetune.sh - LingBot-VA RoboTwin post-training
# on the arch stack (--model-name arch_lingbot_va_robotwin) with the standard
# embodied trainer and DDP + ZeRO-1. The legacy entry is
# run_lingbot_va_robotwin_fsdp_finetune.sh.
#
# Set all data and checkpoint paths to existing local files; this script runs offline.
#
# Usage:
#   bash run_arch_lingbot_va_robotwin_ddp_finetune.sh
#   TRAIN_ITERS=50 bash run_arch_lingbot_va_robotwin_ddp_finetune.sh
#   ATTENTION_BACKEND=dense bash run_arch_lingbot_va_robotwin_ddp_finetune.sh
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Environment ───────────────────────────────────────────────
export LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../.." && pwd)"}
export LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"/path/to/vla_artifacts"}

# ── Distributed ───────────────────────────────────────────────
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"29500"}
NNODES=${NNODES:-${WORLD_SIZE:-1}}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
DISTRIBUTED_ARGS=(--nproc_per_node "$GPUS_PER_NODE" --nnodes "$NNODES" --node_rank "$NODE_RANK"
                  --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")

# ── Paths ─────────────────────────────────────────────────────
CHECKPOINT_PATH=${CHECKPOINT_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/lingbot_va/models/lingbot-va-base"}
DATA_PATH=${DATA_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/lingbot_va/datasets/robotwin-clean-and-aug-lerobot"}
EMPTY_EMB_PATH=${EMPTY_EMB_PATH:-"$DATA_PATH/empty_emb.pt"}
OUTPUT_DIR=${OUTPUT_DIR:-"$LOONGFORGE_PATH/outputs/arch_lingbot_va_robotwin"}

export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=${WANDB_MODE:-disabled}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# Balance variable-length episodes across ranks (shared with the legacy entry).
export LINGBOT_BALANCED_SAMPLER=${LINGBOT_BALANCED_SAMPLER:-1}

# ── Model / data ──────────────────────────────────────────────
MODEL_CONFIG_ARGS=(--model-name "${MODEL_NAME:-arch_lingbot_va_robotwin}")
NUM_WORKERS=${NUM_WORKERS:-16}
DATA_ARGS=(--dataset-format lerobot_datasets --dataset-strategy lingbot_va --no-batch-drop-last
           --dataloader-seed-workers --dataloader-multiprocessing-context fork
           --num-workers "$NUM_WORKERS")

# ── Training ──────────────────────────────────────────────────
TRAINING_ARGS=(
    --train-iters "${TRAIN_ITERS:-5000}"
    --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-1}"
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-8}"
    --seed "${SEED:-42}" --set-seed-by-rank
    --output-dir "$OUTPUT_DIR"
    --lr-base 1e-5 --min-lr 0.0 --lr-warmup-iters 10 --lr-decay-style constant_with_warmup
    --optimizer TorchFusedAdamW --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 2.0
    --manual-gc --manual-gc-interval 50
    --save-interval "${SAVE_INTERVAL:-0}"
    --pretrained-checkpoint "$CHECKPOINT_PATH"
)
DISTRIBUTED_TRAINING_ARGS=(--distributed-strategy ddp --zero-optimizer --zero-master-param-dtype fp32
                          --ddp-gradient-as-bucket-view --zero-parameters-as-bucket-view --dtype bfloat16)
LOGGING_ARGS=(--log-interval "${LOG_INTERVAL:-1}" --loss-log-rank=-1)

# ── Model/data dotlist overrides ──────────────────────────────
OVERRIDES=(
    "data.dataset_path=$DATA_PATH"
    "data.empty_emb_path=$EMPTY_EMB_PATH"
    "model.checkpoint_layers=${CHECKPOINT_LAYERS:-true}"
)
if [[ -n "${ATTENTION_BACKEND:-}" ]]; then
    OVERRIDES+=("model.attention_backend=$ATTENTION_BACKEND")
fi

echo "════════════════════════════════════════════════════════════"
echo "  LoongForge arch LingBot-VA RoboTwin post-training (DDP + ZeRO-1)"
echo "  GPUs:       $GPUS_PER_NODE x $NNODES node(s)"
echo "  Checkpoint: $CHECKPOINT_PATH"
echo "  Data:       $DATA_PATH"
echo "  Output:     $OUTPUT_DIR"
echo "════════════════════════════════════════════════════════════"

PYTHONPATH=$LOONGFORGE_PATH:${PYTHONPATH:-} \
    torchrun "${DISTRIBUTED_ARGS[@]}" \
    "$LOONGFORGE_PATH/loongforge/embodied/train.py" \
    "${MODEL_CONFIG_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${TRAINING_ARGS[@]}" \
    "${DISTRIBUTED_TRAINING_ARGS[@]}" \
    "${LOGGING_ARGS[@]}" \
    "${OVERRIDES[@]}" \
    "$@"

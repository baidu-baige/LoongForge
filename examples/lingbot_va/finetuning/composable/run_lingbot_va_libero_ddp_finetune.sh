#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Composable LingBot-VA finetuning with BF16 DDP and ZeRO-1.
# The ``--config-file`` under ``composable/`` selects the composable model; the
# same ``--model-name`` without it selects the legacy FSDP model.
# Set LOCAL_VLA_ARTIFACTS_ROOT or pass CHECKPOINT_PATH, DATA_PATH and EMPTY_EMB_PATH.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../../.." && pwd)"}
LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"/path/to/vla_artifacts"}

MODEL_NAME=${MODEL_NAME:-lingbot_va_libero}
CONFIG_FILE=${CONFIG_FILE:-"$LOONGFORGE_PATH/configs/models/lingbot_va/composable/lingbot_va_libero.yaml"}
NUM_WORKERS=${NUM_WORKERS:-16}
CHECKPOINT_PATH=${CHECKPOINT_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/lingbot_va/models/lingbot-va-base"}
DATA_PATH=${DATA_PATH:-"$LOCAL_VLA_ARTIFACTS_ROOT/lingbot_va/datasets/libero-long-lerobot"}
EMPTY_EMB_PATH=${EMPTY_EMB_PATH:-"$DATA_PATH/empty_emb.pt"}
OUTPUT_DIR=${OUTPUT_DIR:-"$LOONGFORGE_PATH/outputs/lingbot_va_composable_libero"}

export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=${WANDB_MODE:-disabled}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export LINGBOT_BALANCED_SAMPLER=${LINGBOT_BALANCED_SAMPLER:-1}

TORCHRUN_ARGS=(
    --nproc_per_node "${GPUS_PER_NODE:-8}"
    --nnodes "${NNODES:-${WORLD_SIZE:-1}}"
    --node_rank "${NODE_RANK:-${RANK:-0}}"
    --master_addr "${MASTER_ADDR:-localhost}"
    --master_port "${MASTER_PORT:-29500}"
)
DATA_ARGS=(
    --dataset-format lerobot_datasets
    --dataset-strategy lingbot_va
    --no-batch-drop-last
    --dataloader-seed-workers
    --num-workers "$NUM_WORKERS"
)
if (( NUM_WORKERS > 0 )); then
    DATA_ARGS+=(--dataloader-multiprocessing-context fork)
fi
TRAIN_ARGS=(
    --model-name "$MODEL_NAME"
    --config-file "$CONFIG_FILE"
    --train-iters "${TRAIN_ITERS:-5000}"
    # The packed video path assumes no padding between samples in a microbatch.
    --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-1}"
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-10}"
    --seed "${SEED:-42}"
    --set-seed-by-rank
    --output-dir "$OUTPUT_DIR"
    --lr-base 1e-5 --min-lr 0.0 --lr-warmup-iters 10 --lr-decay-style constant_with_warmup
    --optimizer TorchFusedAdamW --adam-beta1 0.9 --adam-beta2 0.95 --weight-decay 0.1 --clip-grad 2.0
    --manual-gc --manual-gc-interval 50
    --save-interval "${SAVE_INTERVAL:-0}" --save-format dcp --no-async-save
    --pretrained-checkpoint "$CHECKPOINT_PATH"
    --log-interval "${LOG_INTERVAL:-1}" --loss-log-rank=-1
)
DDP_ARGS=(
    --distributed-strategy ddp
    --dtype bfloat16
    --zero-optimizer --zero-master-param-dtype fp32
    --ddp-gradient-as-bucket-view --zero-parameters-as-bucket-view
)

export PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}"
exec torchrun "${TORCHRUN_ARGS[@]}" "$LOONGFORGE_PATH/loongforge/train.py" \
    "${DATA_ARGS[@]}" "${TRAIN_ARGS[@]}" "${DDP_ARGS[@]}" \
    "data.dataset_path=$DATA_PATH" "data.empty_emb_path=$EMPTY_EMB_PATH" "$@"

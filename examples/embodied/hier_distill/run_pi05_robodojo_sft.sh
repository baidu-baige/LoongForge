#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$script_dir/../../.." && pwd)
: "${DATA_PATH:?Set DATA_PATH to the replay manifest JSON}"
: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to a Torch pi05 base checkpoint}"
: "${TOKENIZER_PATH:?Set TOKENIZER_PATH to the PaliGemma tokenizer}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the training output directory}"

checkpoint_args=()
if [[ ${SAVE_INTERVAL:-1000} != 0 ]]; then
    checkpoint_args+=(--save-training-state)
fi

export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec torchrun \
    --nproc_per_node "${GPUS_PER_NODE:-1}" \
    --nnodes "${NNODES:-1}" --node_rank "${NODE_RANK:-0}" \
    --master_addr "${MASTER_ADDR:-127.0.0.1}" --master_port "${MASTER_PORT:-29500}" \
    "$repo/loongforge/embodied/train.py" \
    --model-name pi05 --trainer-type FinetuneTrainer --distributed-strategy ddp \
    --dataset-format lerobot_datasets --dataset-strategy robodojo_replay \
    --dataset-path "$DATA_PATH" --split train --tokenizer-path "$TOKENIZER_PATH" \
    --pretrained-checkpoint "$CHECKPOINT_PATH" --output-dir "$OUTPUT_DIR" \
    --train-iters "${TRAIN_ITERS:-1000}" --num-workers "${NUM_WORKERS:-2}" \
    --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-2}" \
    --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
    --optimizer TorchFusedAdamW --dtype bfloat16 --clip-grad 1.0 \
    --lr-base "${LR_BASE:-2.5e-5}" --lr-warmup-iters "${LR_WARMUP_ITERS:-0}" \
    --lr-decay-style cosine_with_min_lr --min-lr "${MIN_LR:-5e-6}" \
    --log-interval "${LOG_INTERVAL:-10}" --save-interval "${SAVE_INTERVAL:-1000}" \
    --tensorboard-dir "${TENSORBOARD_DIR:-$OUTPUT_DIR/tensorboard}" \
    "${checkpoint_args[@]}" "$@" \
    model.action_horizon=10 model.state_dim=14 model.action_dim=14 model.max_action_dim=32 \
    model.train_expert_only=true model.compile_model=false \
    data.num_images=3 data.normalization_mode=q99 data.image_normalize_mode=identity \
    data.use_aloha_pi_delta_actions=false

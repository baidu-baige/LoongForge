#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
# ═══════════════════════════════════════════════════════════════
# run_giga_brain07_deepspeed_zero2_finetune.sh — GigaBrain-0.7 DeepSpeed ZeRO-2
#   - Uses the same activation checkpoint module selection as the FSDP2 launcher.
#   - env knobs: GB0_DTYPE, GB0_BATCH_SIZE, GB0_NUM_WORKERS, GB0_MAX_STEPS,
#     GB0_EXTRA_ARGS, DEEPSPEED_CONFIG, OUTPUT_DIR
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOONGFORGE_PATH="${LOONGFORGE_PATH:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
export PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}"

export GB0_PRETRAINED="${GB0_PRETRAINED:-/workspace/ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base}"
export GB0_TOKENIZER="${GB0_TOKENIZER:-/workspace/ckpt/paligemma-3b-pt-224}"
export GB0_FAST_TOKENIZER="${GB0_FAST_TOKENIZER:-/workspace/ckpt/physical-intelligence/fast}"
export GB0_DATA_PATH_V30="${GB0_DATA_PATH_V30:-/workspace/data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327}"
export GB0_NORM_STATS="${GB0_NORM_STATS:-/workspace/data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json}"

OUTPUT_DIR="${OUTPUT_DIR:-$LOONGFORGE_PATH/outputs/giga_brain07_deepspeed_zero2}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-$SCRIPT_DIR/deepspeed_zero2.json}"
GB0_BATCH_SIZE="${GB0_BATCH_SIZE:-80}"
GB0_COMPILE="${GB0_COMPILE-decoder,vision}"
GB0_KV_SLICE="${GB0_KV_SLICE-1}"
GB0_MAX_STEPS="${GB0_MAX_STEPS:-100}"
GB0_NUM_WORKERS="${GB0_NUM_WORKERS:-8}"
GB0_ENABLE_IMAGE_AUG="${GB0_ENABLE_IMAGE_AUG:-false}"
GB0_DTYPE="${GB0_DTYPE:-float32}"
GB0_AC_PATTERNS="${GB0_AC_PATTERNS:-paligemma_with_expert.layers.0,paligemma_with_expert.layers.1,paligemma_with_expert.layers.2,paligemma_with_expert.layers.3,paligemma_with_expert.layers.4,paligemma_with_expert.layers.5,paligemma_with_expert.layers.6,paligemma_with_expert.layers.7,paligemma_with_expert.layers.8,paligemma_with_expert.layers.9,paligemma_with_expert.layers.10,paligemma_with_expert.layers.11,paligemma_with_expert.layers.12,paligemma_with_expert.layers.13,paligemma_with_expert.layers.14,paligemma_with_expert.layers.15,paligemma_with_expert.layers.16,paligemma_with_expert.layers.17,paligemma_with_expert.layers.18,paligemma_with_expert.layers.19,paligemma_with_expert.layers.20,paligemma_with_expert.layers.21,paligemma_with_expert.layers.22,paligemma_with_expert.layers.23,paligemma_with_expert.layers.24,paligemma_with_expert.layers.25,paligemma_with_expert.vision_tower.encoder.layers.*}"
GB0_AC_SKIP="${GB0_AC_SKIP:-}"
GB0_COMPILE_MODE="${GB0_COMPILE_MODE:-default}"
GB0_COMPILE_DYNAMIC="${GB0_COMPILE_DYNAMIC:-false}"
GB0_COMPILE_FULLGRAPH="${GB0_COMPILE_FULLGRAPH:-false}"
# Keep Inductor's fused kernels rounding like eager at bf16 down/up-casts.
GB0_COMPILE_EMULATE_CASTS="${GB0_COMPILE_EMULATE_CASTS:-1}"
GB0_COMPILE_ARGS=()
if [ -n "$GB0_KV_SLICE" ] && [ "$GB0_KV_SLICE" != 0 ]; then
    GB0_COMPILE_ARGS+=(model.decoder_kv_slice=true)
fi
if [ -n "$GB0_COMPILE" ]; then
    export TORCHINDUCTOR_EMULATE_PRECISION_CASTS="$GB0_COMPILE_EMULATE_CASTS"
    GB0_COMPILE_ARGS+=(
        model.compile_model=true
        "model.compile_scope=$GB0_COMPILE"
        "model.compile_mode=$GB0_COMPILE_MODE"
        "model.compile_dynamic=$GB0_COMPILE_DYNAMIC"
        "model.compile_fullgraph=$GB0_COMPILE_FULLGRAPH"
    )
fi
GB0_EXTRA_ARGS="${GB0_EXTRA_ARGS:-}"
read -r -a EXTRA_TRAINING_ARGS <<< "$GB0_EXTRA_ARGS"
USER_TRAINING_ARGS=()
USER_CONFIG_ARGS=()
for argument in "$@"; do
    case "$argument" in
        model.*=*|data.*=*) USER_CONFIG_ARGS+=("$argument") ;;
        *) USER_TRAINING_ARGS+=("$argument") ;;
    esac
done

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZER_PATH="$GB0_TOKENIZER"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-29533}"
NNODES="${NNODES:-${WORLD_SIZE:-1}}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"

DISTRIBUTED_ARGS=(
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes "$NNODES"
    --node_rank "$NODE_RANK"
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

mkdir -p "$OUTPUT_DIR"
echo "════════════════════════════════════════════════════════════"
echo "  GigaBrain-0.7 (DeepSpeed ZeRO-2)"
echo "  gpus=$GPUS_PER_NODE dtype=$GB0_DTYPE bs/gpu=$GB0_BATCH_SIZE steps=$GB0_MAX_STEPS workers=$GB0_NUM_WORKERS"
echo "  ac_skip='$GB0_AC_SKIP'"
echo "  compile='$GB0_COMPILE' kv_slice='$GB0_KV_SLICE' mode=$GB0_COMPILE_MODE dynamic=$GB0_COMPILE_DYNAMIC fullgraph=$GB0_COMPILE_FULLGRAPH emulate_casts=${TORCHINDUCTOR_EMULATE_PRECISION_CASTS:-unset}"
echo "  extra='$GB0_EXTRA_ARGS'"
echo "  output=$OUTPUT_DIR"
echo "════════════════════════════════════════════════════════════"

PYTHONPATH="$PYTHONPATH" torchrun "${DISTRIBUTED_ARGS[@]}" \
    "$LOONGFORGE_PATH/loongforge/embodied/train.py" \
    --model-name giga_brain07 \
    --trainer-type FinetuneTrainer \
    --dataset-format lerobot_datasets \
    --dataset-strategy giga_brain07 \
    --train-iters "$GB0_MAX_STEPS" \
    --per-device-batch-size "$GB0_BATCH_SIZE" \
    --gradient-accumulation-steps 1 \
    --seed 6666 \
    --output-dir "$OUTPUT_DIR" \
    --distributed-strategy deepspeed \
    --deepspeed-config "$DEEPSPEED_CONFIG" \
    --no-init-on-meta \
    --no-zero-optimizer \
    --no-async-save \
    --no-check-for-nan-in-loss-and-grad \
    --deepspeed-export-format none \
    --activation-checkpoint-module-patterns "$GB0_AC_PATTERNS" \
    ${GB0_AC_SKIP:+--activation-checkpoint-skip-modules "$GB0_AC_SKIP"} \
    --dtype "$GB0_DTYPE" \
    --optimizer AdamW \
    --lr-base 2.5e-5 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --adam-eps 1e-8 \
    --weight-decay 1e-10 \
    --lr-decay-style giga_warmup_cosine \
    --lr-warmup-iters 10 \
    --lr-decay-iters 300 \
    --min-lr 2.5e-6 \
    --clip-grad 0 \
    --loss-spike-threshold 1000 \
    --save-interval 0 \
    --log-interval 1 \
    --num-workers "$GB0_NUM_WORKERS" \
    --dataloader-prefetch-factor 4 \
    --wandb-mode disabled \
    --dataset-path "$GB0_DATA_PATH_V30" \
    --tokenizer-path "$GB0_TOKENIZER" \
    "${EXTRA_TRAINING_ARGS[@]}" \
    "${USER_TRAINING_ARGS[@]}" \
    model.pretrained="$GB0_PRETRAINED" \
    data.data_path="$GB0_DATA_PATH_V30" \
    data.norm_stats_path="$GB0_NORM_STATS" \
    data.tokenizer_model_path="$GB0_TOKENIZER" \
    data.fast_tokenizer_path="$GB0_FAST_TOKENIZER" \
    data.num_workers="$GB0_NUM_WORKERS" \
    data.enable_image_aug="$GB0_ENABLE_IMAGE_AUG" \
    data.batch_size_per_gpu="$GB0_BATCH_SIZE" \
    "${GB0_COMPILE_ARGS[@]}" \
    "${USER_CONFIG_ARGS[@]}"

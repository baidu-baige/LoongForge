#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# Native InternW0 pretraining and posttraining via the standard embodied trainer.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../.." && pwd)"}
export LOCAL_VLA_ARTIFACTS_ROOT=${LOCAL_VLA_ARTIFACTS_ROOT:-"$LOONGFORGE_PATH/artifacts/vla_artifacts"}
ARTIFACT_ROOT="$LOCAL_VLA_ARTIFACTS_ROOT/internw0_delta"

# Distributed setup follows the other embodied torchrun examples.
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-${WORLD_SIZE:-1}}
NODE_RANK=${NODE_RANK:-${RANK:-0}}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29527}
DISTRIBUTED_ARGS=(--nproc_per_node "$GPUS_PER_NODE" --nnodes "$NNODES" --node_rank "$NODE_RANK"
                  --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT")

RECIPE=${RECIPE:-pretrain}
PRETRAINED_CHECKPOINT=${PRETRAINED_CHECKPOINT:-"$ARTIFACT_ROOT/checkpoints/InternW0-Delta-Base/pretrain.pt"}
VLM_MODEL_PATH=${VLM_MODEL_PATH:-"$ARTIFACT_ROOT/checkpoints/RynnBrain1.1-2B"}
VAE_WEIGHT_PATH=${VAE_WEIGHT_PATH:?Set VAE_WEIGHT_PATH to the Wan2.2 VAE weights}
OUTPUT_DIR=${OUTPUT_DIR:-"$LOONGFORGE_PATH/outputs/internw0_delta/$RECIPE"}
MODEL_CONFIG_ARGS=(--model-name internw0_delta)
OVERRIDES=("model.vae_weight_path=$VAE_WEIGHT_PATH" "model.action_vlm_encoder.model_path=$VLM_MODEL_PATH"
           model.action_vlm_encoder.precompute_metadata=false data.require_vlm_cache=false)
if [[ -n "${VLM_SOURCE_ROOT:-}" ]]; then
    OVERRIDES+=("model.action_vlm_encoder.source_root=$VLM_SOURCE_ROOT")
fi

case "$RECIPE" in
    pretrain)
        DATASET_PATH=${DATASET_PATH:-"$ARTIFACT_ROOT/datasets/pretrain/native/manifest.yaml"}
        DEFAULT_BATCH=8
        DEFAULT_ACCUM=2
        OVERRIDES+=(data.native_pretrain=true 'data.action_loss_pool_families=[ego,ego2robot]')
        ;;
    libero)
        DATASET_PATH=${DATASET_PATH:?Set DATASET_PATH to the LIBERO LeRobot root(s)}
        DEFAULT_BATCH=16
        DEFAULT_ACCUM=1
        OVERRIDES+=(data.native_posttrain_recipe=libero)
        if [[ -n "${NORM_STATS_PATH:-}" ]]; then OVERRIDES+=("data.norm_stats_path=$NORM_STATS_PATH"); fi
        ;;
    robotwin|robodojo|ebench|ebench_joint_ee)
        DATASET_PATH=${DATASET_PATH:?Set DATASET_PATH to the posttraining LeRobot root(s)}
        NORM_STATS_PATH=${NORM_STATS_PATH:?Set NORM_STATS_PATH to the normalization statistics for this recipe}
        OVERRIDES+=("data.native_posttrain_recipe=$RECIPE" "data.norm_stats_path=$NORM_STATS_PATH")
        case "$RECIPE" in
            robotwin) DEFAULT_BATCH=16; DEFAULT_ACCUM=2 ;;
            robodojo) DEFAULT_BATCH=8; DEFAULT_ACCUM=4 ;;
            ebench) DEFAULT_BATCH=8; DEFAULT_ACCUM=16 ;;
            ebench_joint_ee) DEFAULT_BATCH=8; DEFAULT_ACCUM=2 ;;
        esac
        if [[ "$RECIPE" == robotwin && "${ROBOTWIN_CLEAN_EPISODES:-1}" == 0 ]]; then
            OVERRIDES+=(data.robotwin_clean_episodes=false)
        fi
        ;;
    *) echo "Unsupported InternW0 recipe: $RECIPE" >&2; exit 2 ;;
esac

case "$RECIPE" in
    pretrain|libero|robotwin|robodojo) DEFAULT_CHECKPOINT_MIXED_ATTN=1 ;;
    *) DEFAULT_CHECKPOINT_MIXED_ATTN=0 ;;
esac
if [[ "${CHECKPOINT_MIXED_ATTN:-$DEFAULT_CHECKPOINT_MIXED_ATTN}" == 1 ]]; then
    OVERRIDES+=(model.mot_checkpoint_mixed_attn=true)
fi

if [[ "$RECIPE" != pretrain ]]; then
    TEXT_EMBEDDING_CACHE_DIR=${TEXT_EMBEDDING_CACHE_DIR:?Set TEXT_EMBEDDING_CACHE_DIR for posttraining}
    OVERRIDES+=("data.text_embedding_cache_dir=$TEXT_EMBEDDING_CACHE_DIR" data.text_embedding_cache_tag=wan22ti2v5b)
fi

TRAIN_ITERS=${TRAIN_ITERS:-100}
LR_DECAY_ITERS=${LR_DECAY_ITERS:-$TRAIN_ITERS}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-$((LR_DECAY_ITERS / 20))}
LR_BASE=${LR_BASE:-5e-5}
if [[ "$RECIPE" == pretrain ]]; then
    MIN_LR=${MIN_LR:-1e-6}
else
    MIN_LR=${MIN_LR:-$(python -c 'import sys; print(float(sys.argv[1])*0.01)' "$LR_BASE")}
fi
TRAINING_ARGS=(--train-iters "$TRAIN_ITERS" --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-$DEFAULT_BATCH}"
               --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-$DEFAULT_ACCUM}"
               --lr-base "$LR_BASE" --min-lr "$MIN_LR" --lr-decay-iters "$LR_DECAY_ITERS"
               --lr-warmup-iters "$LR_WARMUP_ITERS" --lr-decay-style linear_warmup_cosine_annealing
               --weight-decay 0.01 --clip-grad 1 --seed "${SEED:-42}"
               --pretrained-checkpoint "$PRETRAINED_CHECKPOINT" --output-dir "$OUTPUT_DIR"
               --save-interval "${SAVE_INTERVAL:-0}" --log-interval "${LOG_INTERVAL:-1}")
if [[ "${SET_SEED_BY_RANK:-1}" == 1 ]]; then TRAINING_ARGS+=(--set-seed-by-rank); fi
if [[ "$RECIPE" == pretrain && "$LR_WARMUP_ITERS" -gt 0 ]]; then
    LR_WARMUP_START_FACTOR=${LR_WARMUP_START_FACTOR:-$(python -c 'import sys; print(float(sys.argv[1])/float(sys.argv[2]))' "$MIN_LR" "$LR_BASE")}
    TRAINING_ARGS+=(--lr-warmup-start-factor "$LR_WARMUP_START_FACTOR")
fi
if [[ "${DETERMINISTIC_MODE:-1}" == 1 ]]; then
    export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
    TRAINING_ARGS+=(--deterministic-mode --disable-tf32)
fi

DATA_ARGS=(--dataset-format lerobot_datasets --dataset-strategy internw0_delta --dataset-path "$DATASET_PATH"
           --lerobotdataset-version "${LEROBOTDATASET_VERSION:-v2.1}" --video-backend pyav
           --num-workers "${NUM_WORKERS:-2}")
if [[ -n "${TOKENIZER_PATH:-}" ]]; then DATA_ARGS+=(--tokenizer-path "$TOKENIZER_PATH"); fi
DISTRIBUTED_TRAINING_ARGS=(--distributed-strategy ddp --zero-optimizer --zero-master-param-dtype fp32
                          --ddp-find-unused-parameters --ddp-gradient-as-bucket-view
                          --zero-parameters-as-bucket-view --dtype bfloat16 --wandb-mode disabled)
if [[ -n "${EXTRA_MODEL_OVERRIDES:-}" ]]; then
    read -r -a extra <<< "$EXTRA_MODEL_OVERRIDES"; OVERRIDES+=("${extra[@]}")
fi
if [[ -n "${EXTRA_DATA_OVERRIDES:-}" ]]; then
    read -r -a extra <<< "$EXTRA_DATA_OVERRIDES"; OVERRIDES+=("${extra[@]}")
fi

cd "$LOONGFORGE_PATH"
export PYTHONPATH="$LOONGFORGE_PATH:${PYTHONPATH:-}"
ARGS=("${MODEL_CONFIG_ARGS[@]}" "${DATA_ARGS[@]}" "${TRAINING_ARGS[@]}"
      "${DISTRIBUTED_TRAINING_ARGS[@]}" "${OVERRIDES[@]}")
if [[ "${1:-}" == --preflight ]]; then
    shift
    CUDA_VISIBLE_DEVICES='' python -c 'from loongforge.embodied.train.parser import parse_train_args; a,m,d=parse_train_args(); print(a.model_name, d.native_pretrain, d.native_posttrain_recipe, a.train_iters)' "${ARGS[@]}" "$@"
    exit 0
fi

echo "LoongForge InternW0-Delta $RECIPE: $GPUS_PER_NODE GPUs x $NNODES node(s)"
echo "Dataset: $DATASET_PATH"
echo "Output: $OUTPUT_DIR"
torchrun "${DISTRIBUTED_ARGS[@]}" "$LOONGFORGE_PATH/loongforge/embodied/train.py" "${ARGS[@]}" "$@"

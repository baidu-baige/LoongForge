#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# ═══════════════════════════════════════════════════════════════
# run_vpp2_sft_ddp_finetune.sh - VPP2 Action-Stage SFT (DDP)
#
# Usage:
#   bash run_vpp2_sft_ddp_finetune.sh
#   # Optional: load a projection init checkpoint for numerical alignment (hash optional).
#   VPP2_PROJECTION_INIT_CHECKPOINT=/path/to/vpp2_projection_init_seed42.pt bash run_vpp2_sft_ddp_finetune.sh
#   TRAIN_ITERS=50 OUTPUT_DIR=/path/to/new/output bash run_vpp2_sft_ddp_finetune.sh
#
# Use environment variables for overrides; no positional arguments.
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Environment ───────────────────────────────────────────────
LOONGFORGE_PATH=${LOONGFORGE_PATH:-"$(cd "$SCRIPT_DIR/../../.." && pwd)"}
export PYTHONPATH="$LOONGFORGE_PATH${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${LOONGFORGE_PYTHON_BIN:-python3}
export PYTHONNOUSERSITE=1

if (($#)); then
    printf '%s\n' 'Use environment variables for overrides; extra argv is unsupported.' >&2
    exit 2
fi

# ── Distributed ───────────────────────────────────────────────
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29529}
DISTRIBUTED_ARGS=(
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes 1
    --node_rank 0
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

# ── Paths ─────────────────────────────────────────────────────
VPP2_ASSETS_ROOT="/ssd2/loongforge_embodied_ci/vla_artifacts/vpp2"
MODEL_ID=${VPP2_MODEL_ID:-"$VPP2_ASSETS_ROOT/Wan2.1-I2V-14B-480P"}
VIDEO_CHECKPOINT=${VPP2_VIDEO_CHECKPOINT:-"$VPP2_ASSETS_ROOT/libero/video_step010000.pt"}
ACTION_CHECKPOINT=${ACTION_DIT_PRETRAINED_PATH:-"$VPP2_ASSETS_ROOT/libero/action_init.pt"}
PROJECTION_INIT_CHECKPOINT=${VPP2_PROJECTION_INIT_CHECKPOINT:-}
DATASET_ROOT=${VPP2_DATASET_ROOT:-"$VPP2_ASSETS_ROOT/libero_subset"}
DATASET_PATH=${DATASET_PATH:-"$DATASET_ROOT/libero_spatial_no_noops_lerobot,$DATASET_ROOT/libero_object_no_noops_lerobot,$DATASET_ROOT/libero_goal_no_noops_lerobot,$DATASET_ROOT/libero_10_no_noops_lerobot"}
OUTPUT_DIR=${OUTPUT_DIR:-"$LOONGFORGE_PATH/outputs/vpp2_sft_$(date +%Y%m%d_%H%M%S)_$$"}
TENSORBOARD_DIR="$OUTPUT_DIR/tensorboard"

# ── Model config ──────────────────────────────────────────────
MODEL_CONFIG_ARGS=(
    --model-name vpp2
    --config-file "$LOONGFORGE_PATH/configs/models/embodied/arch/vpp2.yaml"
)

# ── Data params ───────────────────────────────────────────────
DATA_ARGS=(
    --dataset-format lerobot_datasets
    --dataset-strategy vpp2
    --dataset-path "$DATASET_PATH"
    --video-backend pyav
)

# ── Training params ───────────────────────────────────────────
TRAIN_ITERS=${TRAIN_ITERS:-100}
TRAINING_ARGS=(
    --trainer-type FinetuneTrainer
    --train-iters "$TRAIN_ITERS"
    --per-device-batch-size 1
    --gradient-accumulation-steps 1
    --seed 42
    --output-dir "$OUTPUT_DIR"
    # Learning rate
    --lr-base 1.0e-4
    --lr-decay-style linear_warmup_cosine_annealing
    --lr-warmup-iters 500
    --min-lr 1.0e-6
    # Optimizer
    --optimizer AdamW
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.95
    --clip-grad 0.0
    # Action-stage training
    --save-interval 0
    --no-check-for-nan-in-loss-and-grad
    --freeze-modules core.blocks.video,core.heads.video_flow
)

DISTRIBUTED_TRAINING_ARGS=(
    --distributed-strategy ddp
    --dtype bfloat16
    --no-ddp-find-unused-parameters
)
case "${DETERMINISTIC_MODE:-0}" in
    0) ;;
    1) DISTRIBUTED_TRAINING_ARGS+=(--deterministic-mode) ;;
    *) printf '%s\n' 'DETERMINISTIC_MODE must be 0 or 1.' >&2; exit 2 ;;
esac

# ── Logging params ────────────────────────────────────────────
LOGGING_ARGS=(
    --tensorboard-dir "$TENSORBOARD_DIR"
    --wandb-mode disabled
    --log-interval 1
)

# ── YAML overrides ────────────────────────────────────────────
CONFIG_OVERRIDES=(
    "model.model_id=$MODEL_ID"
    "model.video_checkpoint_path=$VIDEO_CHECKPOINT"
    "model.action_dit_pretrained_path=$ACTION_CHECKPOINT"
    "data.text_embedding_cache_dir=$VPP2_ASSETS_ROOT/text_cache_real"
    "data.norm_stats_path=$VPP2_ASSETS_ROOT/libero/dataset_stats.json"
)
if [[ -n "$PROJECTION_INIT_CHECKPOINT" ]]; then
    CONFIG_OVERRIDES+=("model.projection_init_checkpoint=$PROJECTION_INIT_CHECKPOINT")
fi

# ── Launch ────────────────────────────────────────────────────
if [[ -e "$OUTPUT_DIR" ]]; then
    printf 'Refusing existing output directory: %s\n' "$OUTPUT_DIR" >&2
    exit 2
fi
if [[ -n "$PROJECTION_INIT_CHECKPOINT" ]]; then
    [[ -f "$PROJECTION_INIT_CHECKPOINT" ]] || { printf 'Missing projection init checkpoint: %s\n' "$PROJECTION_INIT_CHECKPOINT" >&2; exit 2; }
    if [[ -n "${VPP2_PROJECTION_INIT_SHA256:-}" ]]; then
        "$PYTHON_BIN" -c 'import hashlib,os,sys; from pathlib import Path; expected=os.environ["VPP2_PROJECTION_INIT_SHA256"]; actual=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(); assert actual==expected, ("projection init hash mismatch",actual,expected)' "$PROJECTION_INIT_CHECKPOINT"
    fi
    # Validate the envelope and production projection shapes on CPU/meta.
    PYTHONPATH="$LOONGFORGE_PATH${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -c '
import sys, torch
from omegaconf import OmegaConf
from loongforge.embodied.model.arch.factory.vpp2.config import Vpp2Config
from loongforge.embodied.model.arch.factory.vpp2.modeling import Vpp2ArchModel
from loongforge.embodied.model.arch.factory.vpp2.transfer import VPP2_SPLIT_CHECKPOINT
from loongforge.embodied.model.arch.factory.vpp2.initialization import _load_projection_init
cfg = OmegaConf.to_object(OmegaConf.merge(
    OmegaConf.structured(Vpp2Config), OmegaConf.load(sys.argv[2]).model))
spec = cfg.build_spec()
with torch.device("meta"):
    core = Vpp2ArchModel.core_cls(spec, engine=Vpp2ArchModel.build_engine(spec),
                                layout=spec.build_layout())
_load_projection_init(core, VPP2_SPLIT_CHECKPOINT, sys.argv[1])
' "$PROJECTION_INIT_CHECKPOINT" "$LOONGFORGE_PATH/configs/models/embodied/arch/vpp2.yaml"
fi
for path in "$MODEL_ID" "$VIDEO_CHECKPOINT" "$ACTION_CHECKPOINT"; do
    [[ -e "$path" ]] || { printf 'Missing local asset: %s\n' "$path" >&2; exit 2; }
done

# Keep stdout available for the validation tool's JSON command capture.
{
    echo "════════════════════════════════════════════════════════════"
    echo "  LoongForge VPP2 Action-Stage Training (DDP)"
    echo "  GPUs:       $GPUS_PER_NODE x 1 node"
    echo "  Iterations: $TRAIN_ITERS"
    echo "  Video:      $VIDEO_CHECKPOINT"
    echo "  Action:     $ACTION_CHECKPOINT"
    echo "  Data:       $DATASET_PATH"
    echo "  Output:     $OUTPUT_DIR"
    echo "════════════════════════════════════════════════════════════"
} >&2

exec "$PYTHON_BIN" -m torch.distributed.run \
    "${DISTRIBUTED_ARGS[@]}" \
    "$LOONGFORGE_PATH/loongforge/embodied/train.py" \
    "${MODEL_CONFIG_ARGS[@]}" \
    "${DATA_ARGS[@]}" \
    "${TRAINING_ARGS[@]}" \
    "${DISTRIBUTED_TRAINING_ARGS[@]}" \
    "${LOGGING_ARGS[@]}" \
    "${CONFIG_OVERRIDES[@]}"

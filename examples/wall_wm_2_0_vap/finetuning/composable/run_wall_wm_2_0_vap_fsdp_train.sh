#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

# WALL-WM VAP paired training. Pass --preflight to resolve the complete recipe without loading weights.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

MODEL=wall_wm_2_0_vap
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/outputs/$MODEL}
LR=1e-5
TOTAL=300000
DEFAULT_SAVE=5000
FOREACH=--dmuon-adamw-foreach
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-1}
WORLD=$((GPUS_PER_NODE * NNODES))
BACKEND=${DATA_BACKEND:-x2robot_v2}
# Resolve the backend before checking assets or choosing batch and save defaults.
PREFLIGHT=false
DROP_LAST=
USER_ARGS=()
USER_OVERRIDES=()
for arg in "$@"; do
    case "$arg" in
        --preflight) PREFLIGHT=true ;;
        --dmuon-adamw-foreach|--no-dmuon-adamw-foreach) FOREACH="$arg" ;;
        --batch-drop-last|--no-batch-drop-last) DROP_LAST="$arg" ;;
        data.backend=*) BACKEND=${arg#*=} ;;
        model.*=*|data.*=*) USER_OVERRIDES+=("$arg") ;;
        *) USER_ARGS+=("$arg") ;;
    esac
done
case "$BACKEND" in
    x2robot_v2) DROP_LAST=${DROP_LAST:---batch-drop-last} ;;
    synthetic_wall_wm_2_0_vap) DEFAULT_SAVE=0 ;;
    *) echo "Unsupported VAP data backend: $BACKEND" >&2; exit 2 ;;
esac
ARGS=(--model-name "$MODEL" --training-phase sft --distributed-strategy fsdp --optimizer dmuon
      --dtype bfloat16 --fsdp-original-param-dtype fp32 --fsdp-unshard-param-dtype bf16
      --fsdp-reduce-dtype bf16 --no-fsdp-cast-forward-inputs --fsdp-reshard-default false
      --lr-base "$LR" --lr-decay-style cosine_with_min_lr --custom-lr-lambda
      --lr-warmup-iters 1000 --lr-decay-iters "$TOTAL" --lr-decay-start-iters 0 --min-lr 1e-6
      --dmuon-muon-lr "$LR" --dmuon-adamw-lr "$LR" --dmuon-muon-weight-decay 0 --dmuon-momentum 0.95
      --dmuon-nesterov --dmuon-ns-steps 5 --dmuon-ns-backend gram --dmuon-ns-coefficients default
      --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --weight-decay 0.01
      --seed 10233 --no-set-seed-by-rank --clip-grad 1
      --per-device-batch-size "${PER_DEVICE_BATCH_SIZE:-8}" --gradient-accumulation-steps 1
      --dataset-format lerobot_datasets --dataset-strategy wall_wm_2_0_vap --video-backend pyav
      --num-workers "${NUM_WORKERS:-2}" --train-iters "${TRAIN_ITERS:-$TOTAL}" --wandb-mode disabled
      --output-dir "$OUTPUT_DIR" --tensorboard-dir "${TENSORBOARD_DIR:-$OUTPUT_DIR/tensorboard}"
      --save-format safetensors
      --save-interval "${SAVE_INTERVAL:-$DEFAULT_SAVE}" --log-interval "${LOG_INTERVAL:-1}")
if (( WORLD > 1 )); then
    ARGS+=(--hsdp-shard-size "${HSDP_SHARD_SIZE:-$GPUS_PER_NODE}")
fi
if [[ -n "${PRETRAINED_CHECKPOINT:-}" ]]; then
    ARGS+=(--pretrained-checkpoint "$PRETRAINED_CHECKPOINT")
fi

OVERRIDES=("data.backend=$BACKEND" "model.mot_checkpoint_mixed_attn=${CHECKPOINT_MIXED_ATTN:-true}"
           "model.compile_blocks=${COMPILE_BLOCKS:-true}")
if [[ "$BACKEND" == x2robot_v2 ]]; then
    ARGS+=(--dataset-path "${DATASET_PATH:?Set DATASET_PATH to the x2robot manifest or training YAML}")
    if [[ -n "${NORM_STATS_PATH:-}" ]]; then OVERRIDES+=("data.norm_stats_path=$NORM_STATS_PATH"); fi
    if [[ -n "${QWEN35_MODEL_PATH:-}" ]]; then
        OVERRIDES+=(model.text_encoder_backend=qwen35_online "model.qwen35_model_path=$QWEN35_MODEL_PATH")
    else
        OVERRIDES+=("model.text_feature_cache_path=${TEXT_FEATURE_CACHE_PATH:?Set a Qwen cache or QWEN35_MODEL_PATH}")
        if [[ -n "${TEXT_FEATURE_CACHE_ID:-}" ]]; then
            OVERRIDES+=("model.text_feature_cache_id=$TEXT_FEATURE_CACHE_ID")
        fi
    fi
fi
if [[ -n "$DROP_LAST" ]]; then ARGS+=("$DROP_LAST"); fi
ARGS+=("${USER_ARGS[@]}" "$FOREACH")
OVERRIDES+=("${USER_OVERRIDES[@]}")
if [[ "$PREFLIGHT" == true ]]; then
    WORLD_SIZE="$WORLD" python - "${ARGS[@]}" -- "${OVERRIDES[@]}" <<'PYTHON'
import os
import time
from pathlib import Path

from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.preprocess import validate_vap_spec
from loongforge.training.torch_args import parse_train_args

a, m, d = parse_train_args()
spec = m.build_spec()
validate_vap_spec(spec)
if a.hsdp_shard_size and int(os.environ["WORLD_SIZE"]) % a.hsdp_shard_size:
    raise ValueError("HSDP shard size must divide the training world size")
if d.backend == "x2robot_v2":
    from loongforge.data.embodied.wall_wm_2_0_vap.dataset import build_vap_dataset

    dataset = build_vap_dataset(m, d, a)
    check_prompt = None
    if m.text_encoder_backend == "qwen35_cache":
        from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.preprocess import QwenTextCache

        cache = Path(m.text_feature_cache_path).expanduser()
        start = time.monotonic()
        check_prompt = QwenTextCache(str(cache), m).prompt_length
        print(f"Checked {cache.stat().st_size} bytes of Qwen features in {time.monotonic() - start:.2f}s")
    else:
        from loongforge.models.embodied.composable.streams.blocks import QwenTextEncoder

        QwenTextEncoder.load_metadata(Path(m.qwen35_model_path).expanduser(), m.qwen35_model_id,
                                      spec.condition("text").width)
    dataset.validate_sources(check_prompt=check_prompt)
    if check_prompt is not None:
        print("Checked static VG captions. Dynamic prompts are checked on lookup.")
print(f"model={a.model_name} backend={d.backend} hsdp_shard_size={a.hsdp_shard_size} "
      f"batch={a.per_device_batch_size} drop_last={a.batch_drop_last} workers={a.num_workers} "
      f"steps={a.train_iters} lr={a.lr_base} warmup={a.lr_warmup_iters} decay_iters={a.lr_decay_iters} "
      f"save_interval={a.save_interval} attention={spec.attention_backend} block_size={spec.attention_block_size} "
      f"compile_blocks={m.compile_blocks} checkpoint_mixed_attn={m.mot_checkpoint_mixed_attn} "
      f"foreach={a.dmuon_adamw_foreach} prefix_warmup={m.ptf_config.action_prefix_noise_warmup_steps}")
PYTHON
    exit 0
fi
torchrun --nproc-per-node "$GPUS_PER_NODE" --nnodes "$NNODES" --node-rank "${NODE_RANK:-0}" \
    --master-addr "${MASTER_ADDR:-localhost}" --master-port "${MASTER_PORT:-29536}" \
    "$ROOT/loongforge/train.py" "${ARGS[@]}" -- "${OVERRIDES[@]}"

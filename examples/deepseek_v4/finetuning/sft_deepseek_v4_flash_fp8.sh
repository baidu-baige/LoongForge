#!/bin/bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
# SFT FP8 training for DeepSeek-V4-Flash-Base
# hidden_size=4096, 43 layers, 256 experts, hc_mult=4
# Acceptance: script runs without checkpoint load (--no-load-optim --no-load-rng, CHECKPOINT_PATH="")
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

MEGATRON_PATH=${MEGATRON_PATH:-"/workspace/Loong-Megatron"}
export LOONGFORGE_PATH=${LOONGFORGE_PATH:-"/workspace/LoongForge"}

DATA_PATH=${DATA_PATH:-"/mnt/cluster/LoongForge/deepseek_v4/sft_data"}

TOKENIZER_PATH=${TOKENIZER_PATH:-"/mnt/cluster/huggingface.co/deepseek-ai/DeepSeek-V4"}

CHECKPOINT_PATH=${CHECKPOINT_PATH-"/mnt/cluster/LoongForge/deepseek_v4/DeepSeek-V4-bf16-tp8pp8ep32etp1"}
CHECKPOINT_PATH_SAVE=${CHECKPOINT_PATH_SAVE:-"/mnt/cluster/LoongForge/deepseek_v4/save/DeepSeek-V4-tp8pp8ep32etp1"}

TENSORBOARD_PATH=${TENSORBOARD_PATH:-"/mnt/cluster/LoongForge/tensorboard-log/deepseek-v4-sft"}

# FP8 epsilon
export FP8_QUANT_FWD_INP_AMAX_EPS=1e-12
export FP8_QUANT_FWD_WEIGHT_AMAX_EPS=1e-12
export FP8_QUANT_BWD_GRAD_AMAX_EPS=1e-12

GPUS_PER_NODE=8

export NVTE_FWD_LAYERNORM_SM_MARGIN=8
export NVTE_BWD_LAYERNORM_SM_MARGIN=24
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1

export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"6000"}
NNODES=${WORLD_SIZE:-"1"}
NODE_RANK=${RANK:-"0"}
GLOBAL_BATCH_SIZE=128
# WORLD_SIZE is the node count here. TP1, PP4, EP8 and one sample per microbatch.
if [[ ! $NNODES =~ ^[1-9][0-9]*$ ]] || (( NNODES * GPUS_PER_NODE % 32 != 0 )); then
  echo "DeepSeek-V4 requires a multiple of 32 ranks. Set WORLD_SIZE to a multiple of 4 nodes." >&2
  exit 2
fi
if (( GLOBAL_BATCH_SIZE % (NNODES * GPUS_PER_NODE / 4) != 0 )); then
  echo "Global batch size must be divisible by the data parallel size." >&2
  exit 2
fi

DISTRIBUTED_ARGS=(
  --nproc_per_node $GPUS_PER_NODE
  --nnodes $NNODES
  --node_rank $NODE_RANK
  --master_addr $MASTER_ADDR
  --master_port $MASTER_PORT
)

MODEL_ARGS=(
  --model-name deepseek-v4-flash
  --multi-latent-attention
  --rotary-base 10000
  --original-max-position-embeddings 65536
  --norm-epsilon 1e-6
  --rotary-scaling-factor 16
  --enable-fa-within-mla
  --qk-layernorm
)

DATA_ARGS=(
  --tokenizer-type HFTokenizer
  --hf-tokenizer-path $TOKENIZER_PATH
  --data-path $DATA_PATH
  --split 90,8,2
  --no-create-attention-mask-in-dataloader
)

SFT_ARGS=(
  --chat-template deepseek4
  --sft-num-preprocess-workers 16
  --no-check-for-nan-in-loss-and-grad
  --packing-sft-data
  --sft-dataset sharegpt
)

TRAINING_ARGS=(
  --training-phase sft
  --seq-length 32768
  --max-position-embeddings 1048576
  --init-method-std 0.02
  --no-masked-softmax-fusion
  --micro-batch-size 1
  --global-batch-size "$GLOBAL_BATCH_SIZE"
  --lr 1e-06
  --train-iters 100
  --lr-decay-iters 5000
  --lr-decay-style cosine
  --min-lr 1.0e-7
  --weight-decay 0.1
  --lr-warmup-fraction 0.002
  --clip-grad 1.0
  --bf16
  ${CHECKPOINT_PATH:+--load "$CHECKPOINT_PATH"}
  --save "$CHECKPOINT_PATH_SAVE"
  --save-interval 100
  --eval-interval 30     # eval 执行频率，可调整
  --eval-iters 10        # eval 执行步长，可调整
  --no-load-optim
  --no-load-rng
  --recompute-granularity selective
  --custom-pipeline-layers 11,11,11,10
  --fp8-format e4m3
  --fp8-recipe blockwise
  --fp8-param-gather
  --fp8_force_no_requant
  --force_pow_2_scales
  --distributed-timeout-minutes 60
  #--optimizer-cpu-offload
  #--optimizer-offload-fraction 1.0
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl linear
  --enable-experimental
  --use-fp32-dtype-for-param-pattern expert_bias mlp_hyper_connection attn_hc ffn_hc \
    sinks hc_head position_bias q_a_norm \
    kv_norm post_attention_layernorm norm
  #--freeze-parameters-regex '^(?:decoder\..*|(?:.*\.)?(?:embedding|output_layer).*)$'
)

MOE_ARGS=(
  --moe-router-load-balancing-type seq_aux_loss
  --moe-router-topk 6
  --moe-aux-loss-coeff 1e-3
  --moe-grouped-gemm
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.001
  --moe-router-topk-scaling-factor 1.5
  --moe-router-score-function sqrtsoftplus
  --moe-router-dtype fp32
  --empty-unused-memory-level 2
)

MODEL_PARALLEL_ARGS=(
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 4
  --expert-model-parallel-size 8
  --expert-tensor-parallel-size 1
  --moe-token-dispatcher-type flex
  --moe-enable-deepep
  --use-precision-aware-optimizer
  --exp-avg-dtype bf16
  --exp-avg-sq-dtype bf16
  --use-distributed-optimizer
  --moe-permute-fusion
  --overlap-grad-reduce
)

MTP_ARGS=(
  --mtp-num-layers 1
  --mtp-loss-scaling-factor 0.1
)

LOGGING_ARGS=(
  --log-interval 1
  --tensorboard-dir ${TENSORBOARD_PATH}
  --log-timers-to-tensorboard
  --log-memory-to-tensorboard
  --log-validation-ppl-to-tensorboard
  --check-weight-hash-across-dp-replicas-interval 30
)

PYTHONPATH=$MEGATRON_PATH:$LOONGFORGE_PATH:$PYTHONPATH \
  torchrun ${DISTRIBUTED_ARGS[@]} \
  $LOONGFORGE_PATH/loongforge/train.py \
  ${MODEL_ARGS[@]} \
  ${DATA_ARGS[@]} \
  "${TRAINING_ARGS[@]}" \
  ${SFT_ARGS[@]} \
  ${MOE_ARGS[@]} \
  ${MODEL_PARALLEL_ARGS[@]} \
  ${LOGGING_ARGS[@]} \
  ${MTP_ARGS[@]}

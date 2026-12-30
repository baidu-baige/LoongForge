#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -lt 1 || ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    cat <<'EOF'
Run python tools/setup_rlinf.py first or set RLINF_ROOT to an existing checkout.

Usage:
  BACKBONE_MODEL_PATH=/path/to/Cosmos-Reason2-2B \
    run_libero_gr00t_n1_7_grpo.sh /path/to/checkpoint [Hydra overrides...]

Requires the gr00t_n1_7_op CUDA package. Set PROCESSOR_CONFIG_PATH or
STATISTICS_PATH to override checkpoint files. Defaults to BF16 parameter
storage and 64 training environments with 8 trajectories per group.
Override algorithm.group_size to change both environment and advantage grouping.
Set LOONGFORGE_LIBERO_FAST=1 for parallel resets. For batched simulator
commands also pass ++env.train.skip_intermediate_renders=true.
EOF
    [[ $# -lt 1 ]] && exit 2
    exit 0
fi

checkpoint=$(realpath -e -- "$1")
shift
loongforge_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
rlinf_root=$(python3 "$loongforge_root/tools/setup_rlinf.py" --print-root)
backbone=$(realpath -e -- "${BACKBONE_MODEL_PATH:?Set BACKBONE_MODEL_PATH to the Cosmos-Reason2-2B backbone}")

export PYTHONPATH="$loongforge_root:$rlinf_root${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=loongforge.rl.embodied
if [[ ${LOONGFORGE_LIBERO_FAST:-0} == 1 ]]; then
    export RLINF_EXT_MODULE=loongforge.rl.embodied.libero
fi

# RLinf's N1.7 recipe defines the algorithm inline, so override its PPO defaults here.
overrides=(
    'runner.logger.experiment_name=libero_spatial_grpo_gr00t_n1d7'
    'algorithm.adv_type=grpo'
    'algorithm.loss_type=actor'
    'algorithm.group_size=8'
    'algorithm.kl_beta=0.0'
    'algorithm.clip_ratio_c=null'
    'algorithm.filter_rewards=true'
    'env.train.total_num_envs=64'
    'env.train.group_size=${algorithm.group_size}'
    'env.train.auto_reset=false'
    'env.train.ignore_terminations=false'
    'actor.model.add_value_head=false'
    '+actor.model.implementation=loongforge'
    '+actor.model.loongforge.parameter_dtype=bf16'
    "actor.model.model_path=$checkpoint"
    '+weight_syncer=bucket_syncer'
    'actor.fsdp_config.gradient_checkpointing=False'
    'actor.fsdp_config.use_orig_params=True'
    'actor.fsdp_config.mixed_precision.param_dtype=null'
    'actor.fsdp_config.mixed_precision.reduce_dtype=null'
    'actor.fsdp_config.mixed_precision.buffer_dtype=null'
    "actor.model.backbone_model_path=$backbone"
    "rollout.model.backbone_model_path=$backbone"
)
if [[ -n ${PROCESSOR_CONFIG_PATH:-} ]]; then
    processor=$(realpath -e -- "$PROCESSOR_CONFIG_PATH")
    overrides+=("+actor.model.loongforge.processor_config_path=$processor")
fi
if [[ -n ${STATISTICS_PATH:-} ]]; then
    statistics=$(realpath -e -- "$STATISTICS_PATH")
    overrides+=("+actor.model.loongforge.statistics_path=$statistics")
fi

exec bash -o pipefail "$rlinf_root/examples/embodiment/run_embodiment.sh" \
    libero_spatial_ppo_gr00t_n1d7 LIBERO "${overrides[@]}" "$@"

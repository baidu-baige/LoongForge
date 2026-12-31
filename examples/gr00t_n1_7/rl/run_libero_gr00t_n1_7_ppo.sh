#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -lt 1 || ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    cat <<'EOF'
Run python tools/setup_rlinf.py first or set RLINF_ROOT to an existing checkout.

Usage:
  BACKBONE_MODEL_PATH=/path/to/Cosmos-Reason2-2B \
    run_libero_gr00t_n1_7_ppo.sh /path/to/checkpoint [Hydra overrides...]

Requires the gr00t_n1_7_op CUDA package. Set PROCESSOR_CONFIG_PATH or
STATISTICS_PATH to override the checkpoint files. For BF16 parameter
storage in both actor and rollout pass +actor.model.loongforge.parameter_dtype=bf16.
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

# Bucket sync accepts GR00T's channels-last weights.
overrides=(
    '+actor.model.implementation=loongforge'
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

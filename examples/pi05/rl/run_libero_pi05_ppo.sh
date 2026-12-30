#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -lt 1 || ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    cat <<'EOF'
Run python tools/setup_rlinf.py first or set RLINF_ROOT to an existing checkout.

Usage:
  TOKENIZER_PATH=/path/to/tokenizer \
    run_libero_pi05_ppo.sh /path/to/loongforge-checkpoint [Hydra overrides...]

Use +actor.model.loongforge.image_resize_backend=pil for OpenPI-style
uint8 camera resizing. The default is torch.
Use ++algorithm.recompute_logprobs=true to score old actions on the actor
before updating. Leave loongforge.compile_mode unset for eager execution.
Set STATISTICS_PATH to override checkpoint statistics. On supported GPUs,
pass +actor.model.loongforge.fp8=true for TorchAO FP8 Linear compute.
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
tokenizer=$(realpath -e -- "${TOKENIZER_PATH:?Set TOKENIZER_PATH to the LoongForge checkpoint tokenizer}")

export PYTHONPATH="$loongforge_root:$rlinf_root${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=loongforge.rl.embodied
if [[ ${LOONGFORGE_LIBERO_FAST:-0} == 1 ]]; then
    export RLINF_EXT_MODULE=loongforge.rl.embodied.libero
fi

overrides=(
    '+actor.model.implementation=loongforge'
    "actor.model.model_path=$checkpoint"
    '+weight_syncer=bucket_syncer'
    'actor.fsdp_config.gradient_checkpointing=False'
    'actor.fsdp_config.use_orig_params=True'
    'actor.fsdp_config.mixed_precision.param_dtype=null'
    'actor.fsdp_config.mixed_precision.reduce_dtype=null'
    'actor.fsdp_config.mixed_precision.buffer_dtype=null'
    'actor.model.precision=bf16'
    'actor.enable_offload=True'
    'rollout.enable_offload=True'
    "+actor.model.loongforge.tokenizer_path=$tokenizer"
)
if [[ -n ${STATISTICS_PATH:-} ]]; then
    statistics=$(realpath -e -- "$STATISTICS_PATH")
    overrides+=("+actor.model.loongforge.statistics_path=$statistics")
fi

exec bash -o pipefail "$rlinf_root/examples/embodiment/run_embodiment.sh" \
    libero_spatial_ppo_openpi_pi05 LIBERO "${overrides[@]}" "$@"

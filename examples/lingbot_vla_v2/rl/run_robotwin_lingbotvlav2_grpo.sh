#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
    cat <<'EOF'
Run python tools/setup_rlinf.py first or set RLINF_ROOT to an existing checkout.

Usage:
  MODEL_PATH=/path/to/checkpoint \
  TOKENIZER_PATH=/path/to/tokenizer \
  TRAINING_CONFIG_PATH=/path/to/training_config \
  ROBOT_CONFIG_PATH=/path/to/robot_config \
  STATS_PATH=/path/to/stats \
  ROBOTWIN_PATH=/path/to/RoboTwin \
    run_robotwin_lingbotvlav2_grpo.sh [native|loongforge|loongforge-env] [Hydra overrides...]

The default loongforge-env enables parallel resets and terminal frame reuse.
Set ROBOTWIN_ASSETS_PATH if assets are stored outside ROBOTWIN_PATH.
EOF
    exit 0
fi

loongforge_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
rlinf_root=$(python3 "$loongforge_root/tools/setup_rlinf.py" --print-root)
export PYTHONPATH="$loongforge_root:$rlinf_root${PYTHONPATH:+:$PYTHONPATH}"

variant=loongforge-env
case "${1:-}" in
    native|loongforge|loongforge-env)
        variant=$1
        shift
        ;;
esac

export ROBOTWIN_PATH ROBOTWIN_ASSETS_PATH
ROBOTWIN_PATH=$(realpath -e -- "${ROBOTWIN_PATH:?Set ROBOTWIN_PATH to the RLinf-compatible RoboTwin checkout}")
ROBOTWIN_ASSETS_PATH=$(realpath -e -- "${ROBOTWIN_ASSETS_PATH:-$ROBOTWIN_PATH}")
checkpoint=$(realpath -e -- "${MODEL_PATH:?Set MODEL_PATH to the V2 RoboTwin checkpoint}")
tokenizer=$(realpath -e -- "${TOKENIZER_PATH:?Set TOKENIZER_PATH to the Qwen3-VL tokenizer}")
training_config=$(realpath -e -- "${TRAINING_CONFIG_PATH:?Set TRAINING_CONFIG_PATH}")
robot_config=$(realpath -e -- "${ROBOT_CONFIG_PATH:?Set ROBOT_CONFIG_PATH}")
stats=$(realpath -e -- "${STATS_PATH:?Set STATS_PATH}")

overrides=(
    "actor.model.model_path=$checkpoint"
    "actor.model.tokenizer_path=$tokenizer"
    "actor.model.lingbotvlav2.training_config_path=$training_config"
    "actor.model.lingbotvlav2.robot_config_path=$robot_config"
    "actor.model.lingbotvlav2.stats_path=$stats"
)
if [[ $variant == native ]]; then
    unset RLINF_EXT_MODULE
else
    export RLINF_EXT_MODULE=loongforge.rl.embodied
    overrides+=(+actor.model.implementation=loongforge)
fi
if [[ $variant == loongforge-env ]]; then
    export RLINF_EXT_MODULE=loongforge.rl.embodied.robotwin
    overrides+=(
        env.train.video_cfg.save_video=false env.train.enable_offload=false
        ++runner.overlap_env_bootstrap=true
        +env.train.loongforge.parallel_reset=true +env.train.loongforge.reuse_terminal_obs=true
    )
fi

exec bash -o pipefail "$rlinf_root/examples/embodiment/run_embodiment.sh" \
    robotwin_click_bell_ppo_lingbotvlav2 ALOHA "${overrides[@]}" \
    algorithm.adv_type=grpo \
    algorithm.loss_type=actor \
    algorithm.group_size=8 \
    actor.model.add_value_head=false \
    "$@"

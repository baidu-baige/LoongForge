# Pi0.5 Finetuning and Evaluation on RoboTwin-2.0

End-to-end guide for finetuning Pi0.5 on the RoboTwin-2.0 benchmark (`demo_clean`, 50 tasks) and running closed-loop evaluation.

## Table of Contents

- [1. Training Setup](#1-training-setup)
- [2. Finetuning](#2-finetuning)
- [3. Evaluation Setup](#3-evaluation-setup)
- [4. Evaluation](#4-evaluation)

---

## 1. Training Setup

### 1.1 Environment

Follow the [LoongForge installation guide](../../../README.md) to set up the training environment.

### 1.2 Pretrained Weights & Tokenizer

Download the Pi0.5 base checkpoint and the PaliGemma tokenizer from HuggingFace:

- Base model: `lerobot/pi05_base`
- Tokenizer: `google/paligemma-3b-pt-224`

### 1.3 Training Data & Pi-Space Stats View

Prepare the 50-task RoboTwin-2.0 `demo_clean` LeRobot dataset (`robotwin_unified`).

When `data.use_aloha_pi_delta_actions=true` is enabled, `AlohaPiDeltaActionTransform` converts raw environment-space 14D joint actions into pi-space relative actions (arm joints relative to the chunk-anchor proprioception, grippers absolute in angular space) and rewrites `observation.state` into pi-space proprioception before normalization and state discretization. Therefore, the dataset's `meta/stats.json` must hold pi-space statistics for both `action` and `observation.state`.

Use [`examples/pi05/build_pidelta_stats.py`](../build_pidelta_stats.py) to create a lightweight symlink view of `robotwin_unified` whose `meta/stats.json` uses the pi-space statistics (`examples/pi05/eval/assets/pi05_robotwin2_dataset_stats.json`):

```bash
python examples/pi05/build_pidelta_stats.py \
    --src /path/to/robotwin_unified \
    --dst /path/to/robotwin_unified_pidelta
```

---

## 2. Finetuning

The launch script is [`run_pi05_robotwin_ddp_finetune.sh`](../finetuning/run_pi05_robotwin_ddp_finetune.sh). It finetunes on all 50 RoboTwin-2.0 tasks jointly using 8 GPUs (DDP) for 200,000 steps (`per_device_batch_size=8`, `gradient_accumulation_steps=2`, global batch size 128, `action_horizon=30`, `action_dim=14`, `state_dim=14`, `num_images=3`, `normalization_mode=q99`, `use_aloha_pi_delta_actions=true`).

```bash
# Override default paths via environment variables:
export CHECKPOINT_PATH=/path/to/pi05_base
export TOKENIZER_PATH=/path/to/paligemma-3b-pt-224
export DATA_PATH=/path/to/robotwin_unified_pidelta
export OUTPUT_DIR=/path/to/outputs/pi05_robotwin

bash examples/pi05/finetuning/run_pi05_robotwin_ddp_finetune.sh
```

To resume from the latest saved checkpoint in `$OUTPUT_DIR`:

```bash
bash examples/pi05/finetuning/run_pi05_robotwin_ddp_finetune.sh --resume
```

Checkpoints are saved under `$OUTPUT_DIR/checkpoints/steps_<N>`. For evaluation, copy `examples/pi05/eval/assets/pi05_robotwin2_dataset_stats.json` into the checkpoint directory as `dataset_statistics.json` (or point `server.dataset_statistics_path` to that file).

Training checkpoints store each aliased weight once and can be used directly for
evaluation; no checkpoint conversion is needed. The shared Pi05 loader also
accepts historical checkpoints containing both `model.*` and `pi05.*` keys.

### 2.1 Loss Curve

![robotwin_loss_curve](../../../docs/assets/images/pi05/loss_robotwin.png)

---

## 3. Evaluation Setup

Pi05 defaults to `q99` normalization. When statistics for `observation.state`
or `action` are absent, the corresponding normalization or denormalization is
skipped, preserving compatibility with existing stat-free smoke configurations.
For benchmark evaluation, set `server.dataset_statistics_path` to the statistics
used for training.

RoboTwin-2.0 evaluation runs in a client-server architecture:

- **Policy Server** — runs in the LoongForge training environment (`server.python`) and serves `PI05Policy`.
- **Benchmark Client** — runs in the RoboTwin simulator environment (`env.robotwin_python`) with SAPIEN and CuRobo installed.

Follow the [RoboTwin-2.0 installation documentation](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) to set up the simulator environment and assets under `ROBOTWIN_ROOT`, and install the client communication dependencies (`msgpack`, `pyyaml`, `tyro`).

---

## 4. Evaluation

The finetuned checkpoint is released at [LoongForge/Loongforge-pi05-RoboTwin](https://huggingface.co/LoongForge/Loongforge-pi05-RoboTwin):

```bash
hf download LoongForge/Loongforge-pi05-RoboTwin --local-dir /path/to/pi05_robotwin_finetuned
```

### 4.1 Evaluation Protocol

Results are reported under RoboTwin's official protocol: each task uses its own step limit from `task_config/_eval_step_limit.yml` (400–1,700 steps). Enable it with `benchmark.use_official_step_limits: true`; `benchmark.max_steps` is then ignored. Easy and Hard are selected with `benchmark.task_config`: `demo_clean` for Easy, `demo_randomized` for Hard.

### 4.2 Launch

Edit [`examples/pi05/eval/configs/robotwin/robotwin_pi05.yaml`](../eval/configs/robotwin/robotwin_pi05.yaml) and fill in the `/path/to/...` placeholders:

- `benchmark.task_name`: any of the 50 RoboTwin-2.0 tasks (e.g., `adjust_bottle`)
- `benchmark.task_config`: `demo_clean` (Easy) or `demo_randomized` (Hard)
- `benchmark.episodes_per_task`: `100` (full benchmark) or `10` (quick check)
- `benchmark.use_official_step_limits`: `true` (template default; `max_steps` is ignored while it is on)
- `server.python`: Python binary of the LoongForge environment
- `server.ckpt_path`: path to the finetuned checkpoint directory (your own `$OUTPUT_DIR/checkpoints/steps_<N>`, or the downloaded release checkpoint)
- `server.dataset_statistics_path`: path to `pi05_robotwin2_dataset_stats.json` (or the `dataset_statistics.json` shipped with the release checkpoint)
- `server.loongforge_root`: path to the LoongForge repository root
- `server.tokenizer_path`: path to `paligemma-3b-pt-224`
- `env.robotwin_root`: path to the RoboTwin-2.0 repository root
- `env.robotwin_python`: Python binary of the RoboTwin simulator environment

Then launch evaluation via [`examples/pi05/eval/run_robotwin_eval.sh`](../eval/run_robotwin_eval.sh). This runs one task per launch.

```bash
export REPO_ROOT=/path/to/LoongForge
export BENCHMARK_PYTHON=/path/to/conda/envs/robotwin/bin/python
export CONFIG=examples/pi05/eval/configs/robotwin/robotwin_pi05.yaml

bash examples/pi05/eval/run_robotwin_eval.sh
```

To sweep all 50 tasks in one run, use the parallel template [`robotwin_pi05_parallel.yaml`](../eval/configs/robotwin/robotwin_pi05_parallel.yaml) (`tasks: all`, one policy server per GPU). It already sets `use_official_step_limits: true`.

```bash
export CONFIG=examples/pi05/eval/configs/robotwin/robotwin_pi05_parallel.yaml
bash examples/pi05/eval/run_robotwin_eval_parallel.sh
```

The parallel template returns one action chunk per request and skips camera rendering inside a chunk, so its per-episode results are not bit-identical to the serial run. On the Easy sweep it measures 86.6% against 86.26% for the serial run; see the comment at the top of the config.

Results (`results.jsonl` and `summary.csv`) are written to `run.output_dir`.

### 4.3 Results

#### Overall Summary

Official step limits, 50 tasks × 100 episodes = 5,000 episodes per setting, `start_seed=100000`:

| Setting | Tasks | Successful Episodes | Mean Success Rate | Baseline<sup>1</sup> |
| --- | :---: | :---: | :---: | :---: |
| Easy (`demo_clean`) | 50 | 4,313 / 5,000 | **86.26%** | 81.46% |
| Hard (`demo_randomized`) | 50 | 4,274 / 5,000 | **85.48%** | 84.02% |

<sup>1</sup> π0.5 results reported by [FluxVLA](https://arxiv.org/pdf/2609.17210), to the best of our knowledge the best open-source π0.5 results on RoboTwin 2.0. FluxVLA trains one policy on all 50 tasks with 50 clean and 500 randomized demonstrations per task, and evaluates with the official RoboTwin scripts (100 episodes per task, `unseen` instructions).

#### Per-Task Breakdown

Each cell is the number of successful episodes out of 100, which is also the success rate in percent.

| Task | Step limit | Easy | Hard |
| --- | :---: | :---: | :---: |
| `adjust_bottle` | 400 | 98 | 100 |
| `beat_block_hammer` | 400 | 96 | 89 |
| `blocks_ranking_rgb` | 1200 | 98 | 97 |
| `blocks_ranking_size` | 1200 | 83 | 82 |
| `click_alarmclock` | 400 | 84 | 90 |
| `click_bell` | 400 | 92 | 89 |
| `dump_bin_bigbin` | 600 | 92 | 88 |
| `grab_roller` | 400 | 100 | 100 |
| `handover_block` | 800 | 62 | 60 |
| `handover_mic` | 600 | 91 | 89 |
| `hanging_mug` | 900 | 43 | 49 |
| `lift_pot` | 400 | 98 | 99 |
| `move_can_pot` | 400 | 86 | 92 |
| `move_pillbottle_pad` | 400 | 84 | 82 |
| `move_playingcard_away` | 400 | 100 | 98 |
| `move_stapler_pad` | 400 | 56 | 58 |
| `open_laptop` | 700 | 80 | 94 |
| `open_microwave` | 1500 | 57 | 50 |
| `pick_diverse_bottles` | 400 | 88 | 85 |
| `pick_dual_bottles` | 400 | 92 | 88 |
| `place_a2b_left` | 400 | 98 | 94 |
| `place_a2b_right` | 400 | 98 | 92 |
| `place_bread_basket` | 700 | 93 | 88 |
| `place_bread_skillet` | 500 | 88 | 88 |
| `place_burger_fries` | 500 | 96 | 96 |
| `place_can_basket` | 700 | 61 | 57 |
| `place_cans_plasticbox` | 800 | 95 | 78 |
| `place_container_plate` | 400 | 99 | 98 |
| `place_dual_shoes` | 600 | 93 | 89 |
| `place_empty_cup` | 500 | 100 | 99 |
| `place_fan` | 400 | 81 | 81 |
| `place_mouse_pad` | 400 | 81 | 78 |
| `place_object_basket` | 700 | 81 | 84 |
| `place_object_scale` | 400 | 85 | 87 |
| `place_object_stand` | 400 | 99 | 96 |
| `place_phone_stand` | 400 | 93 | 98 |
| `place_shoe` | 500 | 95 | 98 |
| `press_stapler` | 400 | 90 | 90 |
| `put_bottles_dustbin` | 1700 | 70 | 60 |
| `put_object_cabinet` | 700 | 78 | 83 |
| `rotate_qrcode` | 400 | 88 | 87 |
| `scan_object` | 500 | 88 | 94 |
| `shake_bottle` | 700 | 100 | 99 |
| `shake_bottle_horizontally` | 700 | 100 | 99 |
| `stack_blocks_three` | 1200 | 95 | 91 |
| `stack_blocks_two` | 800 | 99 | 98 |
| `stack_bowls_three` | 1200 | 61 | 65 |
| `stack_bowls_two` | 900 | 91 | 94 |
| `stamp_seal` | 400 | 67 | 72 |
| `turn_switch` | 400 | 70 | 62 |
| **Average (50 Tasks)** | | **86.26%** | **85.48%** |

#### Earlier Results (LeRobot Protocol)

Earlier versions of this guide reported results under the evaluation protocol of LeRobot 0.5.2 (unreleased development version, the `main` branch between v0.5.1 and v0.6.0, which added RoboTwin in [huggingface/lerobot#3315](https://github.com/huggingface/lerobot/pull/3315)). That protocol caps every task at 300 steps, so tasks with an official limit of 1,200 steps or more rarely succeed. To reproduce it, set `use_official_step_limits: false` and keep `max_steps: 300` in `robotwin_pi05.yaml`.

| Setting | Successful Episodes | LoongForge | Baseline |
| --- | :---: | :---: | :---: |
| Easy (`demo_clean`), 300 steps | 3,878 / 5,000 | 77.56% | 67.91% |

### 4.4 Rollout Examples

| `adjust_bottle` | `grab_roller` |
| :---: | :---: |
| ![adjust_bottle](../../../docs/assets/images/pi05/replay_robotwin_adjust_bottle.gif) | ![grab_roller](../../../docs/assets/images/pi05/replay_robotwin_grab_roller.gif) |
| *adjust bottle* | *grab roller* |
| **`place_burger_fries`** | **`stack_blocks_two`** |
| ![place_burger_fries](../../../docs/assets/images/pi05/replay_robotwin_place_burger_fries.gif) | ![stack_blocks_two](../../../docs/assets/images/pi05/replay_robotwin_stack_blocks_two.gif) |
| *place burger fries* | *stack blocks two* |

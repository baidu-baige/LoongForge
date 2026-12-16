# RoboCasa365 Evaluation

[RoboCasa365](https://robocasa.ai/) (`v1.0.1`, built on `robosuite v1.5.2` and MuJoCo EGL) is a large-scale mobile-manipulation kitchen benchmark on the **Panda-Omron 12-DoF** embodiment. The official multi-task protocol (`target50`, `split="pretrain"`) evaluates **50 tasks × 50 episodes = 2,500 episodes** across three splits:

- `atomic_seen` (18 tasks)
- `composite_seen` (16 tasks)
- `composite_unseen` (16 tasks)

The official Overall score is the task-mean across all 50 tasks: `(18 × Atomic-Seen + 16 × Composite-Seen + 16 × Composite-Unseen) / 50`.

> **Important (`v1.0.1` horizons)**: `robocasa.utils.dataset_registry_utils.get_task_horizon(task)` in `robocasa v1.0.1` already incorporates the 1.5× horizon extension (e.g., `OpenDrawer=750`, `SearingMeat=4350`, `ArrangeBreadBasket=4350`). LoongForge uses these exact `v1.0.1` horizons directly when `benchmark.max_steps: 0` — do **not** multiply by `1.5` again.

## Step 0: Kitchen Assets & Model Contracts

### 0.1 Kitchen Assets

RoboCasa365 requires six official kitchen asset archives extracted under `robocasa/models/assets`:

- `textures.zip`, `generative_textures.zip`, `objaverse.zip`, `aigen_objs.zip`
- `fixtures_lightwheel.zip`, `objects_lightwheel.zip`

Download them using the official RoboCasa asset setup script (or equivalent local mirrors) and verify that `robocasa/macros_private.py` has been generated via `python robocasa/scripts/setup_macros.py`.

### 0.2 Model Contracts (`GR00T-N1.6` vs `pi0.5`)

Although both models act in the same 12-D Panda-Omron action space (`action_encoding: panda_omron_12d` → `IdentityDecoder` → `robocasa.utils.env_utils.convert_action`), their official checkpoints use **different camera orders, 16-D state layouts, and execution schedules**:

| Item | GR00T-N1.6 (`Abhi03/grootn16_robocasa365_multitask_learning`) | π0.5 (`robocasa/robocasa365_checkpoints`, `pi05_pretrain_human300/multitask_learning/75000`) |
|---|---|---|
| Camera order | `[wrist, left, right]` (`view_layout: robocasa365_wrist_first`) | `[left, wrist, right]` (`view_layout: robocasa365`) |
| Image preprocessing | 256×256 native (`shortest_image_edge=256`, `crop_fraction=0.95`) | 224×224 (`openpi_image_size: 224`, `eval_image_normalize_mode: siglip`, `empty_cameras: 0`) |
| 16-D state order | `[eef_pos(3), eef_rot(4), gripper_qpos(2), base_pos(3), base_rot(4)]` (`robocasa365_groot16d`) | `[eef_pos(3), eef_rot(4), base_pos(3), base_rot(4), gripper_qpos(2)]` (`robocasa365_16d`) |
| Normalization | Checkpoint `statistics.json` (`embodiment_tag: robocasa365_panda_omron`, projector id `10` aliased to `new_embodiment`) | `eval_normalization_mode: mean_std` (`dataset_statistics.json` from `norm_stats.json`) |
| Open-loop replan | `server.chunk_execute_steps: 8` | `server.chunk_execute_steps: 5` |
| Termination | `benchmark.terminate_on_success: true` | `benchmark.terminate_on_success: true` |

## Step 1: Simulator Environment

Install `robosuite v1.5.2` and `robocasa v1.0.1` in an isolated benchmark virtualenv (Python 3.11 recommended) together with `mujoco`, `gymnasium`, `websockets`, `msgpack`, and `pyyaml`. The LoongForge policy server runs in its own Python environment and communicates with the simulator over WebSocket.

For long headless Linux EGL evaluations, LoongForge's runner automatically applies idempotent in-process EGL cleanup guards (`loongforge/evaluation/embodied/orchestrator/runners/robocasa365/runtime_patches.py`) so garbage-collecting an old environment does not invalidate another environment's current EGL thread context. Set `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, and `PYTHONHASHSEED=42` when launching multi-GPU parallel runs.

## Step 2: Run Evaluation

### 2.1 Single-GPU Smoke Test

Copy the smoke config and replace `/path/to/...` placeholders:

```bash
# GR00T-N1.6 smoke (OpenDrawer, 5 episodes)
BENCHMARK_PYTHON=/path/to/envs/robocasa365_sim/bin/python \
CONFIG=examples/gr00t_n1_6/eval/configs/robocasa365/smoke.yaml \
  bash examples/gr00t_n1_6/eval/run_robocasa365_eval.sh

# pi0.5 smoke (OpenDrawer, 5 episodes)
BENCHMARK_PYTHON=/path/to/envs/robocasa365_sim/bin/python \
CONFIG=examples/pi05/eval/configs/robocasa365/smoke.yaml \
  bash examples/pi05/eval/run_robocasa365_eval.sh
```

### 2.2 Parallel Full `target50` (50 tasks × 50 episodes = 2,500 episodes)

RoboCasa365 plugs into LoongForge's full [Parallel evaluation](../parallel_eval.md) stack (`servers`, `pools.gpu_sim.n_sims_per_server`, `scene_snapshots` + `episode_offset` episode-level sharding, `plan_order: lpt_long` with `long_task_steps` / `long_task_episodes_per_chunk`, `skip_intra_chunk_obs`, `sim_cpu_threads`, `server.batching`, and `orchestrator/calibration/calibrate.py`).

Because official `per_task` evaluation creates one environment per task and calls `env.reset()` sequentially 50 times, pre-generate bit-exact scene RNG snapshots once per seed before splitting tasks into episode shards:

```bash
# Generate 50-task scene RNG snapshots once per seed (parallel across GPUs)
/path/to/envs/robocasa365_sim/bin/python -m loongforge.evaluation.embodied.orchestrator.scene_snapshots \
  --benchmark robocasa365 --tasks target50 --split pretrain --seed 7 \
  --episodes 50 --jobs 48 --gpus 0,1,2,3,4,5,6,7 \
  --out /path/to/robocasa365_snapshots/seed7
```

Then run the coordinated parallel evaluation (`lpt_long` front-loads 2-episode shards of the ≥2,400-step composite tasks, `skip_intra_chunk_obs: true` skips unread intra-chunk camera renders while keeping every policy observation exact, `sim_cpu_threads: 1` avoids thread oversubscription, and `server.batching` batches concurrent policy requests):

```bash
# GR00T-N1.6 full target50 (parallel accelerated)
BENCHMARK_PYTHON=/path/to/envs/robocasa365_sim/bin/python \
CONFIG=examples/gr00t_n1_6/eval/configs/robocasa365/robocasa365_target50.yaml \
  bash examples/gr00t_n1_6/eval/run_robocasa365_eval.sh

# pi0.5 full target50 (parallel accelerated)
BENCHMARK_PYTHON=/path/to/envs/robocasa365_sim/bin/python \
CONFIG=examples/pi05/eval/configs/robocasa365/robocasa365_target50.yaml \
  bash examples/pi05/eval/run_robocasa365_eval.sh
```

Generate the official split breakdown and leaderboard comparison at any time:

```bash
python -m loongforge.evaluation.embodied.metrics.robocasa365_report \
  --output-dir /path/to/output/robocasa365_groot_n1_6 \
  --reference groot_n1_6_multitask
```

## Verification

### Offline Single-Step Parity

- **GR00T-N1.6** (`Abhi03/grootn16_robocasa365_multitask_learning`, `checkpoint-120000`): 16-D state normalization matches reference `max_abs_diff = 0.00000000`; deterministic action chunk parity (`[16×12]`) achieves `cos_sim = 0.999991` (`mean_abs_diff = 0.001623`, `max_abs_diff = 0.009149`); variable-length instruction `B=2` dynamic batching matches `B=1` with `cos_sim >= 0.999974`.
- **π0.5** (`robocasa/robocasa365_checkpoints`, `pi05_pretrain_human300/multitask_learning/75000`, Orbax converted to PyTorch `strict=True`, `use_bf16: false` to keep fp32 vision/time towers intact): exact prompt match against reference JAX openpi client; deterministic `[50×12]` action chunk parity achieves `cos_sim = 0.999705` (`mean_abs_diff = 0.005093`; executed `[5×12]` prefix `cos_sim = 0.999125`).

### Full `target50` End-to-End Validation (`8 GPUs`)

End-to-end full `target50` validation (`50` tasks × `50` episodes = `2,500` episodes, `robocasa v1.0.1` / `robosuite v1.5.2`) was executed on `8 GPUs` using LoongForge's parallel evaluation stack (`n_sims_per_server: 12` = `96` concurrent workers, `scene_snapshots` + `episode_offset` sharding, `plan_order: lpt_long` with `755` shards, `skip_intra_chunk_obs: true`, `sim_cpu_threads: 1`, and `server.batching: {max_batch_size: 16, max_wait_ms: 5}`). Both runs passed strict coverage validation (`2,500/2,500` episodes, `0` missing, `0` duplicates, `0` infra failures, `0` repair rounds, `0` server restarts):

| Model | Checkpoint | Seed | Atomic-Seen (18 tasks) | Composite-Seen (16 tasks) | Composite-Unseen (16 tasks) | Overall (50 tasks, 95% Wilson CI) | Official Overall | Wall-Clock (`8 GPUs`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **GR00T-N1.6** | `Abhi03/grootn16_robocasa365_multitask_learning` (`checkpoint-120000`) | 42 | 54.78% (493/900) | 7.00% (56/800) | 1.75% (14/800) | **22.52%** (563/2500, `[20.93%, 24.20%]`) | 21.9% | **7,947.3 s** (2.21 h) |
| **π0.5** | `robocasa/robocasa365_checkpoints` (`pi05_pretrain_human300/multitask_learning/75000`) | 7 | 39.33% (354/900) | 6.63% (53/800) | 1.25% (10/800) | **16.68%** (417/2500, `[15.27%, 18.19%]`) | 16.9% | **10,861.3 s** (3.02 h) |

- **Leaderboard alignment**: Both Overall success rates fall cleanly inside the 95% Wilson confidence interval of the official RoboCasa365 multitask leaderboard:
  - `GR00T-N1.6`: Overall `+0.62 pp` vs official `21.9%` (`51.1% / 9.4% / 1.7%`); 50-task paired difference vs official per-task `stats.json` (which evaluated `30` episodes/task, mean `21.93%`) is **`+0.59 ± 1.85 pp`** (95% CI).
  - `π0.5`: Overall `-0.22 pp` vs official `16.9%` (`39.6% / 7.1% / 1.2%`; per-split deltas `-0.27 pp` / `-0.48 pp` / `+0.05 pp`).
- **Parallel acceleration**: On the same `8 GPUs` host, single-sim-per-GPU `GR00T-N1.6` evaluation (`n_sims_per_server: 1`, no episode sharding / intra-chunk render skipping / server batching) completed `2,500/2,500` episodes at `21.76%` (`544/2,500`, 50-task paired diff `-0.17 ± 2.56 pp`) in `46,895.1 s` (`13.03 h`). Enabling the parallel evaluation stack reduced wall-clock time to `7,947.3 s` (`2.21 h`, **`5.90×`** speedup) with statistically aligned accuracy.

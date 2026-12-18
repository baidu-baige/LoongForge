# VLABench

VLABench is a MuJoCo / `dm_control` language-conditioned manipulation benchmark featuring 10 primitive tabletop tasks evaluated across deterministic evaluation tracks (`track_1_in_distribution`, `track_2_cross_category`, `track_3_common_sense`, `track_4_semantic_instruction`, and `track_6_unseen_texture`).

## Environment Setup

Install `OpenMOSS/VLABench` in a dedicated Python 3.10 simulator environment (isolated from the LoongForge policy-server environment):

```bash
git clone https://github.com/OpenMOSS/VLABench.git /path/to/VLABench
git clone https://github.com/motion-planning/rrt-algorithms.git /path/to/rrt-algorithms
uv venv --python 3.10 /path/to/vlabench_sim
uv pip install --python /path/to/vlabench_sim/bin/python \
  "numpy==1.25.0" "scipy==1.14.0" "mujoco==3.2.2" "dm_control==1.0.22" \
  "open3d==0.18.0" "gym==0.26.2" "gymnasium==0.29.1" "mediapy==1.2.0" \
  "h5py==3.11.0" opencv-python-headless pillow pyyaml omegaconf \
  websockets msgpack einops tqdm colorlog colorama requests \
  rtree openai pynput torch
uv pip install --python /path/to/vlabench_sim/bin/python --no-deps -e /path/to/rrt-algorithms
uv pip install --python /path/to/vlabench_sim/bin/python --no-deps -e /path/to/VLABench
```

`torch` is used on CPU by `Pi05PayloadBuilder` for exact `resize_with_pad` preprocessing when `openpi_image_size` is set. Download and extract VLABench 3D assets (`obj.zip` and `scene.zip`) into `/path/to/VLABench/VLABench/assets/`.

## Supported Model Contracts

| Model | Public Checkpoint | Tracks | Camera Layout | Action Mode & Horizon | Substeps |
| :--- | :--- | :--- | :--- | :--- | ---: |
| **X-VLA** | `2toINF/X-VLA-VLABench` | `track_1` .. `track_4` (1,960 eps) | `[right, front, wrist]` (`domain_id=8`) | `xvla_ee6d`, full 30-step chunk (`chunk_execute_steps: -1`), `use_bf16: false`, slow PIL `CLIPImageProcessor` | `10` |
| **Pi0.5** | `VLABench/pi05-primitive-10task` | `track_1` .. `track_4`, `track_6` (2,460 eps) | `[front, right, wrist]` (`openpi_image_size: 224`) | `openpi_delta_ee`, `action_horizon: 10`, `chunk_execute_steps: 5`, `prompt_format: openpi`, `eval_image_normalize_mode: siglip`, `q99` norm, fresh noise per call | `1` |

Protocol notes:
- **Per-task episode horizon (`benchmark.max_steps: 0`)**: Matches upstream `VLABench/evaluation/evaluator/base.py`, resolving `max_episode_length` per task from `configs/task_config.json` (`add_condiment`: 300, `select_painting` / `select_poker`: 100, remaining 7 primitive tasks: 200).
- **`track_2_cross_category` episode clamping**: Upstream `track_2_cross_category.json` contains 460 total episodes across 10 tasks (certain tasks define fewer than 50 episode configs). LoongForge's VLABench planner automatically clamps each task's episode count to `len(track_json[task])`.

## Parallel Acceleration

- **Deterministic Episode-Slice Sharding**: Because each episode in `configs/evaluation/tracks/<track>.json` loads deterministically from its pre-generated config dict, VLABench shards cleanly across concurrent workers via `episode_offset` without requiring RNG snapshots (`benchmark.plan_order: lpt_long`, scheduling 300-step `add_condiment` shards first).
- **Intra-Chunk & Selective RGB Rendering**: Official `dm_env.get_observation(require_pcd=False)` performs 12 EGL render passes per step (4 cameras × RGB/depth/segmentation). With `skip_intra_chunk_obs: true` and `selective_rgb_only: true`, LoongForge renders only the 3 active RGB cameras `(0, 2, 3)` at replan boundaries, cutting offscreen EGL rendering work by 20×–40× while preserving bit-exact RGB frames and identical physics trajectories.
- **Multi-GPU Pool & Batching**: Configure `servers`, `pools.gpu_sim.n_sims_per_server`, `benchmark.sim_cpu_threads: 1`, and (for Pi0.5) `server.batching.max_batch_size`. Each worker pins `MUJOCO_EGL_DEVICE_ID` from its coordinator-assigned `run.cuda_visible_devices` so offscreen EGL contexts distribute evenly across GPUs.

## Running Evaluation

Set `PYTHON_BIN` to the VLABench simulator Python (used by the coordinator to spawn simulator workers), while `server.python` in the YAML config points to the LoongForge policy-server Python:

```bash
# X-VLA smoke / full 4-track parallel run
PYTHON_BIN=/path/to/vlabench_sim/bin/python \
  bash examples/xvla/eval/run_vlabench_eval.sh examples/xvla/eval/configs/vlabench/smoke.yaml
PYTHON_BIN=/path/to/vlabench_sim/bin/python \
  bash examples/xvla/eval/run_vlabench_eval.sh examples/xvla/eval/configs/vlabench/vlabench_4tracks.yaml

# Pi0.5 smoke / full 5-track parallel run
PYTHON_BIN=/path/to/vlabench_sim/bin/python \
  bash examples/pi05/eval/run_vlabench_eval.sh examples/pi05/eval/configs/vlabench/smoke.yaml
PYTHON_BIN=/path/to/vlabench_sim/bin/python \
  bash examples/pi05/eval/run_vlabench_eval.sh examples/pi05/eval/configs/vlabench/vlabench_5tracks.yaml

# Aggregate macro/micro track scores (both strict all-ep and Evaluator valid-ep denominators)
python -m loongforge.evaluation.embodied.metrics.vlabench_report \
  --output-dir /path/to/outputs/pi05_vlabench_5tracks \
  --reference pi05_primitive_10task

# Optional first-10-episode slice (matching upstream X-VLA --n-episode 10)
python -m loongforge.evaluation.embodied.metrics.vlabench_report \
  --output-dir /path/to/outputs/xvla_vlabench_4tracks \
  --first-k-episodes 10
```

## Verification

Same-machine full verification on an 8-GPU node comparing unmodified official baselines (8 policy servers with 1 worker per `(track, task)`) against aligned LoongForge parallel evaluation (2 independent full rounds averaged; `n_sims_per_server: 10`, total concurrency `80`, `benchmark.max_steps: 0`, `benchmark.plan_order: lpt_long`, `skip_intra_chunk_obs: true`, `selective_rgb_only: true`, `sim_cpu_threads: 1`, `0` missing / `0` duplicate episodes, `0` infra failures).

Fixed-noise numerical parity on real VLABench observations:
- **Pi0.5**: Tokenization diff `0`, antialiased resize diff `<= 1` uint8 LSB, decoded 5-step world-position max abs diff `0.72 mm`, gripper diff `0.0`.
- **X-VLA**: Tokenization diff `0`, `proprio` diff `0.0`, `image_input` diff `0.0` (`server.eval_image_processor_use_fast: false` for slow PIL `CLIPImageProcessor`), 30×20 fp32 flow-matching action max abs diff `2.38e-7`.

### Summary Comparison (8-GPU Wall-Clock & Accuracy)

| Model | Scope | Primary Metric | Same-Machine Official | LoongForge (2-Round Mean ± Half-Range) | Delta vs Official | Official 8-GPU Wall | LoongForge 8-GPU Wall (Mean) | Speedup vs Official 8-GPU |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pi0.5** | 5 tracks / 2,460 eps | Valid Macro SR | 23.63% | **24.29% ± 0.23 pp** (R1 24.52%, R2 24.06%) | +0.66 pp | 4,985.4 s | **3,656.4 ± 28.1 s** | **1.36×** |
| **X-VLA** | 4 tracks / 1,960 eps | Valid Progress Score | 35.57% | **35.46% ± 0.09 pp** (R1 35.55%, R2 35.36%) | -0.11 pp | 7,535.2 s | **3,866.0 ± 4.2 s** | **1.95×** |

### Pi0.5 Per-Track Breakdown (`VLABench/pi05-primitive-10task`, 5 tracks / 2,460 episodes)

| Track | Episodes | Official Valid SR | LoongForge Valid SR (2-Round Mean) | LoongForge All-Ep SR (Mean) | LoongForge Intention (Valid) | LoongForge Progress (Valid) | Published Ref SR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `track_1_in_distribution` | 500 | 38.18% | 36.97% ± 0.14 pp | 36.50% | 72.58% | 52.99% | 40.60% |
| `track_2_cross_category` | 460 | 21.75% | 22.67% ± 2.28 pp | 22.40% | 53.35% | 36.25% | 22.60% |
| `track_3_common_sense` | 500 | 15.06% | 18.00% ± 1.97 pp | 17.70% | 50.12% | 34.77% | 18.00% |
| `track_4_semantic_instruction` | 500 | 16.83% | 18.12% ± 1.49 pp | 17.50% | 60.33% | 36.44% | 16.10% |
| `track_6_unseen_texture` | 500 | 26.32% | 25.68% ± 0.79 pp | 25.20% | 65.76% | 43.08% | 25.60% |
| **5-Track Overall** | **2,460** | **23.63%** | **24.29% ± 0.23 pp** | **23.86%** | **60.43%** | **40.71%** | **24.58%** |

Note on `Valid SR`: upstream `VLABench/evaluation/evaluator/base.py` catches occasional MuJoCo `PhysicsError` (`mjWARN_BADQACC`, 47/2,460 in Official; 43 and 48 in LoongForge R1/R2) and omits those crashed episodes from `task_infos`, whereas `All-Ep SR` counts all 2,460 episodes in the denominator (Official All-Ep SR: `23.12%`; LoongForge 2-round mean: `23.86%`).

### X-VLA Per-Track Breakdown (`2toINF/X-VLA-VLABench`, 4 tracks / 1,960 episodes)

| Track | Episodes | Official Valid Progress | LoongForge Valid Progress (2-Round Mean) | Official Valid SR | LoongForge Valid SR (Mean) | Official Valid Intention | LoongForge Valid Intention (Mean) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `track_1_in_distribution` | 500 | 45.10% | 44.09% ± 0.35 pp | 14.20% | 13.93% ± 0.29 pp | 82.60% | 84.28% ± 0.29 pp |
| `track_2_cross_category` | 460 | 22.37% | 22.33% ± 0.28 pp | 5.04% | 5.31% ± 0.33 pp | 48.68% | 48.64% ± 0.84 pp |
| `track_3_common_sense` | 500 | 33.60% | 33.96% ± 0.39 pp | 5.03% | 5.72% ± 0.71 pp | 73.40% | 73.68% ± 0.22 pp |
| `track_4_semantic_instruction` | 500 | 41.21% | 41.45% ± 0.05 pp | 11.96% | 13.10% ± 0.10 pp | 80.00% | 80.50% ± 0.50 pp |
| **4-Track Overall** | **1,960** | **35.57%** | **35.46% ± 0.09 pp** | **9.06%** | **9.52% ± 0.36 pp** | **71.17%** | **71.77% ± 0.35 pp** |

First-10-episode macro Progress Score (matching the default `--n-episode 10` flag in upstream `vlabench_client.py`): Official `34.21%` vs LoongForge 2-round mean `33.33% ± 0.50 pp`. Upstream `mjWARN_BADQACC` crashes: 4/1,960 in Official and 4/1,960 in LoongForge R1 (8 in R2).

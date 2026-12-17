# LIBERO Evaluation

LIBERO is a tabletop robot manipulation benchmark with 4 task suites (Spatial, Object, Goal, Long Horizon), totaling 40 tasks, evaluated on a Franka arm. This page is a step-by-step reproduction guide for running LIBERO evaluation through the LoongForge eval module.

Five models are verified on LIBERO: **pi05**, **xvla**, **GR00T-N1.6** (public weights), **LingBot-VA** (weights trained with LoongForge from `lingbot-va-base`), and **FastWAM** (weights trained with LoongForge).

## Step 0: Download weights

| Model | Weights |
|---|---|
| pi05 | [lerobot/pi05_libero_finetuned_v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) (`model.safetensors` + `dataset_statistics.json`) |
| xvla | [2toINF/X-VLA-LIBERO](https://huggingface.co/2toINF/X-VLA-LIBERO) |
| GR00T-N1.6 | [0xAnkitSingh/GR00T-N1.6-LIBERO](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO) (weight dir + Eagle3 processor + `libero_panda` stats) |
| LingBot-VA | [robbyant/lingbot-va-posttrain-libero-long](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long) (one root with `transformer/` + `vae/` + `text_encoder/` + `tokenizer/`; libero_10 only) |
| FastWAM | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM#inference-with-released-checkpoints) checkpoint + [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (T5/VAE + `google/umt5-xxl` tokenizer) |

## Step 1: Environment setup

### Standard environment

Install the base LIBERO environment following the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) instructions, then install the additional dependencies the eval client needs:

```bash
pip install websockets msgpack pyyaml
pip install numpy==1.24.4   # downgrade numpy for simulator compatibility
```

⚠️ Common issues:

- LIBERO historically defaults to Python 3.8; the syntax differences up to 3.10 are substantial. Python 3.10 avoids many issues.
- `numpy==1.24.4` is pinned for compatibility with the simulation environment — do not upgrade.
- The LIBERO runner uses MuJoCo with offscreen GL. Keep `MUJOCO_GL=osmesa` / `PYOPENGL_PLATFORM=osmesa` (set by the shipped run scripts).

The benchmark dataset is downloaded following the official LIBERO data instructions; the eval module does not repackage it.

## Step 2: Run evaluation

Run from inside the **benchmark** environment. The run scripts and eval YAMLs ship with `/path/to/...` placeholders — fill them in before running:

```bash
cd /path/to/LoongForge

# pi05
examples/pi05/eval/run_libero_eval.sh

# xvla
examples/xvla/eval/run_libero_eval.sh

# GR00T-N1.6
examples/gr00t_n1_6/eval/run_libero_eval.sh

# LingBot-VA (default config: libero_10_full.yaml, 10 tasks x 50 episodes)
examples/lingbot_va/eval/run_libero_eval.sh

# FastWAM (default config: libero_spatial.yaml; set CONFIG for another suite)
examples/fastwam/eval/run_libero_eval.sh
```

Environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `CONFIG` | eval YAML config path | `<model>/eval/configs/libero/object_smoke.yaml` (xvla: `libero_weight_object_smoke.yaml`) |
| `REPO_ROOT` | LoongForge repo root | `/path/to/LoongForge` |
| `BENCHMARK_PYTHON` | LIBERO env interpreter | `/path/to/libero/bin/python` |
| `CUDA_VISIBLE_DEVICES` | GPU id for the policy server | `0` |
| `MUJOCO_GL` / `PYOPENGL_PLATFORM` | MuJoCo offscreen GL backend | `osmesa` |
| `LD_LIBRARY_PATH` | NVIDIA libs (xvla script) | `/path/to/nvidia_lib:/usr/lib64` |

> **Rendering backend.** `osmesa` is the simplest headless default (no NVIDIA EGL libs required). For maximum throughput on a GPU-visible host, prefer `egl`: on 8×A800 it measures ~14% faster per step than OSMesa (2.8 vs 3.1 ms/step).

Key config fields (see `examples/<model>/eval/configs/libero/*.yaml`):

- `benchmark.suite` — `libero_object` | `libero_spatial` | `libero_goal` | `libero_10`
- `benchmark.max_tasks` / `benchmark.episodes_per_task` — raise for full-suite / multi-episode eval (e.g. `max_tasks: 0`, `episodes_per_task: 10`)
- `benchmark.continuous_gripper` — `true` for pi05 continuous gripper
- `benchmark.control_mode` — LIBERO OSC: `auto` | `absolute` | `delta`; xvla uses `absolute`
- pi05: `model.action_dim: 7`, `model.action_horizon: 50`, plus a matching `server.dataset_statistics_path`
- xvla: `model.domain_id: 3` (or omit to auto-resolve), `server.chunk_execute_steps: 10`, recommended `benchmark.max_steps: 800`
- LingBot-VA: use `libero_10_full.yaml` as shipped (official LIBERO client protocol: seed 7, `max_steps: 800`, `num_steps_wait: 5`, native 128 rendering); see [LingBot-VA quick start](../../quick_start_lingbot_va.md)
- GR00T-N1.6: `model.model_type: Gr00tN1d6`, `benchmark.control_mode: delta`, `server.embodiment_tag: libero_panda`, plus `model.base_model_path` / `model.model_name` (Eagle3 processor)
- FastWAM: one YAML per suite; `model.variant: uncond` for LoongForge-trained checkpoints, `benchmark.episodes_per_task: 50`, `benchmark.controller_force_update: false`; set `DIFFSYNTH_MODEL_BASE_PATH` to the directory containing `Wan-AI/Wan2.2-TI2V-5B`

## Verification

Task-success status:

| Model | LIBERO status | Notes |
|---|---|---|
| pi05 | ✅ task success | no full-suite regression run; verified via single-episode smoke only |
| xvla | ✅ task success | libero_object 94/100 (10 tasks × 10 eps); per-task spread 8/10 … 10/10 |
| GR00T-N1.6 | ✅ task success | 10 tasks × 10 eps per suite: object 100/100, spatial 95/100, goal 95/100, libero_10 89/100 |
| LingBot-VA | ✅ task success | libero_10, 10 tasks × 50 eps: 423/500 (84.6%) with LoongForge-trained 5000-step weights |
| FastWAM | ✅ task success | 4 suites × 500 eps with LoongForge-trained 20k weights: spatial 97.00%, object 99.60%, goal 97.20%, libero_10 94.20% (total 1940/2000 = 97.00%) |

Report rates as successes/episodes over a full suite; single-episode smoke runs are
not success rates and are not listed here.

Caveat on the GR00T-N1.6 LIBERO numbers: the shipped configs do not set
`server.chunk_execute_steps`, so the whole 16-step chunk is executed open-loop,
whereas the official GR00T LIBERO client uses `--n_action_steps 8`. The numbers
above are therefore not strictly the official protocol.

## VPP2 LIBERO: released Video-10k + Action-30k

VPP2 is wired into the standard payload/factory/RPC path and the existing parallel
coordinator. This integration targets the upstream `original2000` protocol; it is
not a claim of a completed full-suite success-rate reproduction.

Provision the paired `checkpoints/libero/video_step010000.pt` and
`action_step030000.pt` from [Haodong082399/VPP2](https://huggingface.co/Haodong082399/VPP2),
the matching `dataset_stats.json`, and Wan2.1-I2V-14B-480P's config, VAE,
CLIP, UMT5 and `google/umt5-xxl` tokenizer. The generic Video Stage1/Stage2 or
RoboDojo checkpoints cannot replace this pair. Pretrained DiT shards and an
Action training initializer are not needed: evaluation loads the exported pair
directly. All runtime paths must point to provisioned local files.

Use LIBERO revision `8f1084e3132a39270c3a13ebe37270a43ece2a01` with upstream VPP2's
standard dependencies (`robosuite==1.4.0`, `mujoco==3.3.2`, NumPy 1.26.x).
These model-specific pins differ from the older environment notes above; use
an isolated environment. On PyTorch 2.6+, the trusted packaged NumPy initial
states require compatibility with the old `torch.load` default: both VPP2
launchers export `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (serial entry delegates to
the parallel one). Model loaders explicitly use `weights_only=True`, which the
variable does not override.

Fill the paths and GPU list in
`examples/vpp2/eval/configs/libero/libero_standard_parallel.yaml`, then:

```bash
BENCHMARK_PYTHON=/path/to/vpp2/bin/python \
  bash examples/vpp2/eval/run_libero_eval_parallel.sh --dry-run

BENCHMARK_PYTHON=/path/to/vpp2/bin/python \
  bash examples/vpp2/eval/run_libero_eval_parallel.sh
```

The `libero_standard.yaml` / `run_libero_eval.sh` variant uses N=1 with the
same coordinator and protocol. N=2 is only an initial concurrency setting,
not a measured optimum. Each selected GPU owns one policy server; the existing
global FIFO dynamically assigns full task units to its simulation slots.
Model batching is unsupported and must remain disabled.

Protocol details:

- Four suites, 10 tasks each, 50 packaged initial states indexed 0–49 per task.
  One seed42 environment per task, sequential resets, 30 settle steps,
  effective horizons 400/400/400/700 and native 256-square camera renders.
- `prefer_controller_ee=false`, `controller_force_update=false`. The payload
  converts the native xyzw quaternion to axis-angle before casting state8 to
  float32; existing models retain the previous float32 quaternion field.
- Two already-rotated views undergo `training_exact` antialiased tensor resize
  to 224×224 and horizontal concatenation. No second rotation or uint8
  requantization. Tokenizer length128, bf16, CPU action/video seeds42/43,
  action horizon32, 10 Euler steps and shift5.
- The wrapper returns the first10 predicted actions. `return_action_chunk=true`
  and `skip_intra_chunk_obs=true` reuse the standard client-owned chunk path;
  `continuous_gripper=true` passes through the wrapper's already binarized,
  sign-inverted gripper without a second conversion.
- Both launchers require `model.backend: loongforge` (mock is rejected), reject
  `disable_action_cache`, and before launching verify in the benchmark
  interpreter that `libero`, `robosuite==1.4.0` and `mujoco==3.3.2` resolve from
  the audited checkout (runtime package bound on worker `PYTHONPATH`).
- Keep `episodes_per_chunk=50`: independent episode shards, partial-unit
  resume/retries or repair alter sequential reset RNG. The strict launcher
  disables those paths locally and rejects incomplete or repaired runs as
  protocol scores. Rerun an affected full task from its first initial state,
  rather than treating an infrastructure failure as an ordinary failed episode.

CPU tests are under `loongforge/evaluation/embodied/unit_tests/test_vpp2_eval_*.py`.
They check preprocessing against isolated upstream helpers, checkpoint schemas,
typed configuration, actual chunk consumption and task-level planning. They
do not substitute for real-weight inference parity or full-suite evaluation.

## Parallel evaluation

The parallel entry point runs one inference service per GPU plus `N` sim workers per GPU
behind a global queue. Add `servers` and `pools` to the YAML; the LIBERO client is
unchanged. Background and the shared configuration reference:
[Parallel evaluation](../parallel_eval.md).

```bash
examples/pi05/eval/run_libero_eval_parallel.sh
```

Start from `configs/libero/libero_pi05_parallel.yaml`. LIBERO-specific notes:

- LIBERO is a **CPU-sim family**, so its worker pool is `pools.cpu_sim.n_sims_per_server`
  (a `pools.gpu_sim` block is ignored and `N` falls back to 1 — the coordinator warns).
- `benchmark.return_action_chunk` defaults to `true` on this branch: the client owns the
  action chunk, which needs one request per chunk instead of one per environment step.
  It was validated against the legacy server-cache path over 80 episodes (no success
  flips, 79/80 identical step counts, ~9.8× fewer requests). Set
  `benchmark.return_action_chunk: false` in the YAML to restore the per-step path: the
  `--no-return-action-chunk` flag only exists on the single-process runner, and the
  parallel entry point accepts `--config` only.
- `benchmark.env_seed_mode: per_task` binds a scene to "seed + reset count in this
  process", so a task must stay in one worker. Episode-level sharding under `per_task`
  requires scene snapshots (`benchmark.scene_snapshot_dir`); otherwise keep the default
  `per_episode`.
- `server.chunk_execute_steps` selects how many actions of a chunk are executed before
  re-planning (the reference runs use 10).

## Scene snapshots

Under `per_task` seeding the scene an episode sees depends on how many resets already ran
in that process, so one task cannot be split across workers. A scene snapshot is the RNG
state captured just before each reset; replaying it lets any episode run in any worker
again. Generate them once per `(suite, seed, episodes_per_task)` and point
`benchmark.scene_snapshot_dir` at the directory.

```bash
# one task
python -m loongforge.evaluation.embodied.orchestrator.scene_snapshots \
    --suite libero_10 --task 3 --seed 7 --episodes 50 --out /path/to/snapshots

# every task of one suite, 10 at a time
python -m loongforge.evaluation.embodied.orchestrator.scene_snapshots \
    --suite libero_10 --seed 7 --episodes 50 --out /path/to/snapshots --jobs 10

# every suite in one directory (each task is an independent process)
python -m loongforge.evaluation.embodied.orchestrator.scene_snapshots \
    --suites libero_10,libero_object,libero_goal,libero_spatial \
    --seed 7 --episodes 50 --out /path/to/snapshots --jobs 40
```

Cost and constraints:

- ~90–105 s per task (create the env + `episodes` resets + write ~300 KB). One suite of
  10 tasks is ~15 min serially; 40 tasks is ~1 h serially and **~4 min at `--jobs 40`** on a
  128-core machine (measured: 40 tasks x 50 snapshots in 245 s). The work is pure CPU and the tasks are independent.
- **All suites share one directory**: file names carry the suite
  (`{suite}__task{k}__seed{seed}.pkl`), so a four-suite parallel run can point
  `scene_snapshot_dir` at the parent directory.
- `--seed` must equal the run's `run.seed` (the template uses `7`): under `per_task`
  seeding every episode of a task reuses that one seed, and the snapshots are looked up
  by file name, so a mismatch is a missing file (the runner now says so).
- `--episodes` must be **>= `benchmark.episodes_per_task`**, otherwise the runner raises
  `scene snapshot ... has N states but episode_idx=...`. Generation reads every file back
  and exits non-zero on a length mismatch, so the failure surfaces before the run.
- Files carry `SNAPSHOT_VERSION`; a mismatch is rejected at load time. Regenerate after
  upgrading if the format changes, and after changing the benchmark assets or reset logic
  (snapshots are tied to the version that produced them).

The generator prints one `[i/N]` line per task plus a final `written / failed` summary; a
failed task does not stop the others and makes the exit code non-zero.

## Calibration results

Reference environment: 8×A800-80GB, one inference service per GPU, FastWAM epilogue
(`chunk_execute_steps=10`), 512 concurrent clients at `N=64`. These numbers come from
`calibrate.py` (steady-state throughput on a fixed episode mix), not from a full run:

| N (sims per service) | 16 | 24 | 48 | 80 |
|---|---|---|---|---|
| steady capacity (eps/min) | 70.7 | 77.8 | 81.8 | 81.9 |

The curve plateaus around `N≈48` on this machine: beyond that, extra sims mostly add
memory and CPU contention. Capacity is a property of the model, the benchmark and the
machine — re-measure with `calibrate.py`, and note that the server-side batcher changes
the request cadence and therefore the knee. Steady-state capacity is not directly
comparable with the wall-clock figures below, which also include ramp-up and drain.

## Measured speedup

Full-suite comparison against the official evaluation script (2000 episodes, 8 GPUs,
`per_task` + scene snapshots, `chunk_execute_steps=10`, `episodes_per_chunk=4`,
`skip_intra_chunk_obs=true`, batching on, `N=24` → 192 slots). Same-backend pairing:
FastWAM uses OSMesa or EGL and π0.5 uses EGL. Each run uses the same backend as its baseline.

| Model (backend) | Official baseline | Parallel (worker) | Parallel (end-to-end) | Speedup (E2E / worker) |
|---|---|---|---|---|
| FastWAM (OSMesa) | 173.7 min | 16.80 min (1008 s) | **20.32 min** (1219 s) | **8.5× / 10.3×** |
| FastWAM (EGL) | 73.9 min | 14.57 min (874 s) | **18.02 min** (1081 s) | **4.1× / 5.1×** |
| π0.5 (EGL) | 80.24 min | 12.55 min (753 s) | **16.28 min** (977 s) | **4.9× / 6.4×** |

Both ratios divide the official baseline time by the parallel time shown for the corresponding phase. Only the parallel worker time excludes service startup.

End-to-end is the number to quote: 1219 s (FastWAM OSMesa) / 1081 s (FastWAM EGL) /
977 s (π0.5 EGL) from coordinator start to the last record, of which 1008 s / 874 s /
753 s are the worker phase and the rest is loading the eight services and waiting for
health (~3.5 / 3.5 / 3.7 min). Fixed start-up cost
matters in proportion to the run: the same ~190 s is 19% of a 16–20 min LIBERO run but
~6% of a 1.8 h RoboTwin run, so short runs are visibly depressed by I/O, model loading
and process start-up while full-scale runs are barely affected. Compare configurations
at the same scale and the same backend, and prefer end-to-end when comparing across
benchmarks.

The render skip is the largest lever in that pair of runs, but note the comparison is not
controlled: turning it off also changed `N` from 24 to 48, so the two effects are not
separated here. Re-measure at fixed `N` before quoting the split.

`episodes_per_chunk` matters too, but not monotonically — with the render skip on,
`episodes_per_chunk=8` takes 14.6 min (877 s) versus 13.2 min at `4`; without the skip,
`episodes_per_chunk=1` takes 43.6 min. Numbers are for this checkpoint and protocol; the
aggregate success rate is aligned within binomial noise (96.80% vs 97.00% reference,
1,936/2,000 vs 1,940/2,000).


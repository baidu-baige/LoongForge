# RoboTwin Evaluation

RoboTwin is a dual-arm tabletop manipulation benchmark. The LoongForge eval module reuses RoboTwin's official evaluator, which calls the policy through a plugin (the `action_bridge` protocol). Four model × bridge combinations reach task success.

## Step 0: Download weights

| Model | Weights |
|---|---|
| pi05 | [motus-robotics/pi0.5_robotwin2](https://huggingface.co/motus-robotics/pi0.5_robotwin2) (openpi `norm_stats`, see §2 Run evaluation below) |
| xvla | [2toINF/X-VLA-RoboTwin2](https://huggingface.co/2toINF/X-VLA-RoboTwin2) |
| LingBot-VA | [robbyant/lingbot-va-posttrain-robotwin](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) (one root with `transformer/` + `vae/` + `text_encoder/` + `tokenizer/`) |
| LingBot-VLA v2 | [robbyant/lingbot-vla-v2-6b-robotwin](https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin) (`checkpoints/global_step_<n>/hf_ckpt` + `lingbotvla_cli.yaml` three levels up) plus [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) for the tokenizer/processor config |

## Step 1: Environment setup

### Standard environment

Install RoboTwin following the official repository instructions (SAPIEN-based), then install the additional dependencies:

```bash
pip install websockets msgpack msgpack-numpy pyyaml
```

The official evaluator video logging launches `ffmpeg` directly — link the `imageio-ffmpeg` executable into the env `bin` directory.

⚠️ Common issues:

- **Vulkan / SAPIEN.** Verify a real NVIDIA Vulkan ICD with `vulkaninfo` (expect `deviceName = NVIDIA ...`); set `LD_LIBRARY_PATH` / `VK_ICD_FILENAMES` before SAPIEN is imported.
- `numpy` pin: internal env uses `numpy 1.26.4` / `torch 2.4.1` / `sapien 3.0.0b1`.

## Step 2: Run evaluation

Run from inside the **benchmark** environment. The run scripts and eval YAMLs ship with `/path/to/...` placeholders — fill them in before running:

```bash
cd /path/to/LoongForge
examples/pi05/eval/run_robotwin_eval.sh    # pi05, action_bridge: pi05_aloha_14d
examples/xvla/eval/run_robotwin_eval.sh    # xvla, action_bridge: ee6d_dual
examples/lingbot_va/eval/run_robotwin_eval.sh    # LingBot-VA, action_bridge: lingbot_va_ee_quat_16d (default config: robotwin_50tasks.yaml)
examples/lingbot_vla_v2/eval/run_robotwin_eval.sh    # LingBot-VLA v2, action_bridge: lingbot_vla_v2_joint14 (default config: adjust_bottle_smoke.yaml)
```

Environment variables: `CONFIG`, `BENCHMARK_PYTHON`, `CUDA_VISIBLE_DEVICES`, plus the SAPIEN Vulkan variables (`LD_LIBRARY_PATH` / `VK_ICD_FILENAMES`).

Key config fields (see `examples/<model>/eval/configs/robotwin/adjust_bottle_smoke.yaml`):

- `benchmark.action_bridge` — selects the official-evaluator protocol:

| `action_bridge` | Model | Protocol |
|---|---|---|
| `pi05_aloha_14d` | pi05 | openpi Aloha joint protocol; `model.action_dim: 14`, `action_horizon: 32` |
| `ee6d_dual` | xvla | X-VLA dual-arm end-effector protocol; `model.domain_id: 6` |
| `lingbot_va_ee_quat_16d` | LingBot-VA | 16-D dual-arm end-effector pose relative to the episode's initial pose, no proprio input; the community protocol also needs `benchmark.instruction_type: seen` (already set in `robotwin_50tasks.yaml`, see [LingBot-VA quick start](../../quick_start_lingbot_va.md)) |
| `lingbot_vla_v2_joint14` | LingBot-VLA v2 | Absolute 14-D joint qpos, three raw RGB views and the float64 `joint_action.vector` in; the community protocol needs `benchmark.instruction_type: unseen` and FP32 inference (`server.use_bf16: false`). The community client replans once per 50-step chunk, so the shipped configs set `benchmark.return_action_chunk: true` + `skip_intra_chunk_obs: true` and leave `chunk_execute_steps` unset: one request and one camera render per chunk instead of per env step (~6x on long tasks) |

- pi05 + RoboTwin additionally needs `server.dataset_statistics_path` pointing at a stats file derived from the weights' openpi `norm_stats.json`; a ready-made copy ships at `examples/pi05/eval/assets/pi05_robotwin2_dataset_stats.json`. To regenerate from another openpi-style weights:

  ```python
  import json
  from pathlib import Path

  raw = json.loads(Path("<weight_dir>/assets/.../norm_stats.json").read_text())["norm_stats"]
  out = {"observation.state": raw["state"], "action": raw["actions"]}
  Path("dataset_stats.json").write_text(json.dumps(out, indent=2))
  ```

## Verification

| Model | Status | Notes |
|---|---|---|
| pi05 | ✅ task success | 50 tasks × 100 eps with the [LoongForge-RoboTwin checkpoint](https://huggingface.co/LoongForge/Loongforge-pi05-RoboTwin), `action_bridge=pi05_aloha_14d`: official step limits `demo_clean` 4313/5000 (86.26%), `demo_randomized` 4274/5000 (85.48%). See [`examples/pi05/RoboTwin/README.md`](../../../../../examples/pi05/RoboTwin/README.md) |
| xvla | ✅ task success | `adjust_bottle demo_clean`, `action_bridge=ee6d_dual`, `domain_id=6` |
| LingBot-VA | ✅ task success | 50 tasks × 50 eps with LoongForge-trained 50000-step weights: Easy 2189/2500 (87.6%), Hard 2143/2500 (85.7%) |
| LingBot-VLA v2 | ✅ reproduces the published numbers | 50 tasks × 100 eps with the official 50000-step SFT weights: `demo_clean` 4675/5000 (93.50%) vs 93.52% published, `demo_randomized` 4640/5000 (92.80%) vs 92.80% published. See [LingBot-VLA v2: correctness and parallel settings](#lingbot-vla-v2-correctness-and-parallel-settings) |

## Outputs

In addition to the standard outputs (see the user guide §4 Outputs), RoboTwin collects the official evaluator logs, deploy config, result file, and `mp4` videos under `artifacts/robotwin/<task_name>/<task_config>/`, and writes one `results.jsonl` row per completed episode.

## Parallel evaluation

The parallel entry point runs one inference service per GPU plus `N` sim workers per GPU
behind a global queue. It is configured by adding `servers` and `pools` to the YAML; the
benchmark client is unchanged. Background: [Parallel evaluation](../parallel_eval.md).

```bash
examples/pi05/eval/run_robotwin_eval_parallel.sh
```

Start from `configs/robotwin/robotwin_pi05_parallel.yaml` (LingBot-VLA v2 has its own
template and measured settings: [LingBot-VLA v2](#lingbot-vla-v2-correctness-and-parallel-settings)).
The RoboTwin-specific switches:

| Key | Value in the parallel config | Why |
|---|---|---|
| `pools.gpu_sim.n_sims_per_server` | 8 | Fits the per-sim memory of the reference tasks |
| `benchmark.episodes_per_chunk` | `floor(E/S)` | One wave, one process start per unit |
| `benchmark.plan_order` | `lpt_long` | Front-loads the long tasks; with `long_task_steps: 1200` + `long_task_episodes_per_chunk: 10` the measured wall clock drops 1.88 → 1.77 h on the full 50×100 sweep |
| `benchmark.long_task_steps` | 1200 | RoboTwin step limits run 400–1700; the ≥1200 tasks dominate the tail |
| `benchmark.long_task_episodes_per_chunk` | 10 | One unit of a 1,500-step task is ~33 min instead of ~83 min |
| `benchmark.return_action_chunk` | `true` | The client owns the action chunk |
| `benchmark.skip_intra_chunk_obs` | `true` | No camera render inside a chunk — the largest single win |
| `benchmark.sim_cpu_threads` | 1 | Avoids thread oversubscription with many sims per card |
| `resources.gpu_sim` | `vram_total_mb` / `vram_per_sim_mb` / `vram_model_mb` | Startup check: `N x per_sim + model <= total`, otherwise the run refuses to start. Fill it with measured peaks — a steady-state average will not catch a card that runs at 99% |

`return_action_chunk` + `skip_intra_chunk_obs` make the policy open-loop inside a chunk
(one observation per `chunk_execute_steps` actions). Keep them off if you need
per-episode agreement with a per-step closed-loop run — see
[Result alignment](../parallel_eval.md#8-result-alignment). For this reason both switches
default to `false` in the runner.

### Offline expert check

RoboTwin's official loop runs an expert rollout before the policy rollout to reject
unsolvable seeds. That pass can be cached and reused:

1. **Scan** — `benchmark.offline_expert_check_scan: <dir>` runs the expert pass only (no
   inference service) and writes `<task>.pkl`. `offline_expert_check_scan_shards: k`
   splits each task's candidate seeds into `k` residue classes (`start+i`, stride `k`)
   and merges the parts at the end of the run.
2. **Consume** — `benchmark.offline_expert_check: <dir>` skips the expert pass and reads
   seeds by index. The planner writes the per-unit cache offset; `start_seed` remains a
   seed value and does not index the cache.
3. **Staleness** — the cache is only valid for the environment that produced it, and
   "environment" means the **full compute stack**: GPU model, driver and CUDA version,
   Python and library versions (torch, SAPIEN/svulkan, cuRobo), the benchmark assets and
   the task/scene definition. GPU or driver changes can alter which seeds are stable, so
   a cache produced on another machine may admit a seed that is unstable here. This
   implementation does **not** record or verify an environment digest, so re-scan
   whenever any of the above changes, and treat the cache as a property of one machine
   configuration.
4. **Stale fallback** — a cached seed that turns out to be unstable here does not fail the
   unit. That episode runs the official expert pass on a **replacement seed outside the
   planned set** (one residue class per shard, so two stale shards never pick the same
   one) and keeps the first candidate the expert admits. The replacement is written back
   into the unit's plan and the episode is replayed with it. The log shows
   `CACHE STALE`, then `candidate N rejected: <reason>`, then `REPLACED seed X -> Y`.
   The reasons are distinct — `UnStableError` is a scene that cannot be built,
   `expert-unsolved` is a scene the expert could not solve — and both count. Three failed
   candidates **in a row** split two ways: if the process has not completed a single
   episode it is considered broken and exits (`no episode has run ... giving up`); if it
   has, only that episode is skipped and the rest of the chunk keeps running. A
   replacement episode keeps its own seed as its `episode_id`, outside the planned range;
   the aggregate dedups by id, so a slot covered this way is never scored twice.

   Retries advance the candidate block instead of replaying it. The coordinator counts
   launches per `(shard, slot)` and passes the count as `benchmark.retry_attempt`; the
   fallback shifts its first candidate by `attempt × 12 × stride`, so the second launch
   of a slot tries seeds the first one never reached. A unit that exits with the give-up
   code is **not** re-queued in place — the candidate list depends only on the shard, so
   a fresh process would repeat the same failures — and the coverage gate decides what
   happens next.

   Repair rounds re-dispatch only the slots that produced nothing. Each repair unit
   carries `repair_slot`, and the worker prints `SLOT n seed s` before every episode so
   the recorded `episode_idx` stays the slot id after a skipped episode has shifted the
   result order. A unit that only repeated an episode another slot already produced does
   not count as covering its slot.


Scan cost scales with the number of candidate seeds and the expert rollout length; use
one shard per available slot to keep the scan short.

The cache is per `task_config`: `demo_clean` and `demo_randomized` have different scenes,
so they admit different seeds and record different `arm_tag`/`origin_z` values. The file
name carries only the task (`<task>.pkl`), so scan a randomized run into its **own**
directory — pointing it at the clean cache overwrites it.

## LingBot-VLA v2: correctness and parallel settings

Template: `examples/lingbot_vla_v2/eval/configs/robotwin/robotwin_50tasks_parallel.yaml`,
launched with `run_robotwin_eval_parallel.sh`. Protocol identical to the serial
`robotwin_50tasks.yaml` (start seed 100000, 100 expert-valid episodes per task,
`instruction_type: unseen`, official per-task step limits, FP32 + `torch.compile`,
50-step chunks), so the two paths are directly comparable.

Measured on 8×A800-80GB with **8 CPU cores**, official 50000-step SFT weights:

| | `demo_clean` | `demo_randomized` |
|---|---|---|
| parallel path (this template) | **4675/5000 = 93.50%** | **4640/5000 = 92.80%** |
| serial path, one process per task, online expert check | 4649/5000 = 92.98% | 4649/5000 = 92.98% |
| community reference implementation, same pod | 4671/5000 = 93.42% | 4639/5000 = 92.78% |
| published | 93.52% | 92.80% |
| end to end | 88.9 min (worker 86.9 min) | 104.3 min (worker 101.4 min) |
| coverage | 5000/5000, `validation.ok`, 0 repair rounds | 5000/5000, `validation.ok`, 1 repair round |

Every per-task gap against both reference runs stays inside the two-sample binomial 99%
band, and the pooled gaps are within 0.6 pt of all three references (parallel vs published: −0.02 pt clean, 0.00 pt randomized). The seed sets are
*not* identical across runs and are not expected to be: the official online expert check
is not reproducible across processes — two runs of the same protocol on the same pod
differed on about 300 of 5000 seeds, and the offline cache differs from either by the same
order. For `demo_randomized` 5 cached seeds turned out unstable at consume time; 4 took a
replacement seed through the official expert pass and 1 was covered by the repair round
(see [Offline expert check](#offline-expert-check)).

Settings behind those runs:

| Key | Value | Why |
|---|---|---|
| `pools.gpu_sim.n_sims_per_server` | 4 | An N sweep (`calibrate.py`, 24 of the 400-step tasks) plateaued around N≈5 on this 8-core host; N=4 trades ~5% throughput for VRAM headroom (sampled peak 55 GB clean / 61 GB randomized per card) |
| `benchmark.episodes_per_chunk` | 25 | 50×100 episodes over 32 slots: a few units per slot so `lpt_long` can refill freed ones |
| `benchmark.plan_order` + `long_task_steps` + `long_task_episodes_per_chunk` | `lpt_long`, 1200, 10 | The 1200/1500/1700-step tasks set the makespan; front-loading them with a finer chunk keeps the tail short |
| `benchmark.sim_cpu_threads` | 1 | 32 sims on 8 cores — the per-process thread pools otherwise oversubscribe the host |
| `benchmark.offline_expert_check` | scan directory | Removes the per-episode expert rollout and the second `setup_demo`; scan once per `task_config` with `offline_expert_check_scan_shards: 1` so the cached seeds are the ones the online check would admit |
| `return_action_chunk` / `skip_intra_chunk_obs` | on, `chunk_execute_steps` unset | The community client replans once per 50-step chunk; with these on the client owns the chunk, so the cameras are rendered once per chunk instead of once per env step. The `take_action` sequence is unchanged — `take_action` is a no-op once `eval_success` or `step_lim` is reached |
| `server.batching` | off | One request per 50 env steps: the batcher never fills, and inference is 3–4% of an episode |

`N` is CPU-bound on a small host. On a machine with many more cores, raise `N` (and
`episodes_per_chunk` with it) and re-measure with
`orchestrator/calibration/calibrate.py`; see [Parallel evaluation](../parallel_eval.md).

## FastWAM: batching is the lever, N is not

FastWAM is inference-bound, not sim-bound: one `predict_action` takes 810 ms while the
GPU idles between requests. Server batching removes that idle time. A single-GPU probe
(`orchestrator/batch_probe.py`) measures 810 / 845 / 843 / 881 ms per call at batch
1 / 2 / 4 / 8 — flat latency, so **7.35x per sample at batch 8**.

Inside the eval the batcher cannot always fill: with 8 sims per service the measured
`mean_batch` is 2.5–3.0 (`max_batch` 7–8), which is still ~3x the inference throughput of
batch 1. `max_wait_ms` cannot raise it — `pending` is usually 0, so arrivals, not the
wait window, are the limit.

That makes N and the batch size compete for the same VRAM budget, and N stops paying:

| | N=8, batch 8 | N=10, batch 4 |
|---|---|---|
| 10 tasks × 100 episodes, wall clock | **43 min** | 58 min |
| episodes/min | **25.3** | 18.9 |
| peak VRAM per card | 73 GB | 81 GB (at the limit) |
| unit failures | 0/145 | 22 units OOM'd once, 1 repair round |
| success rate | 84.1% | 85.8% (same within noise) |

More sims only lengthen the queue: per-episode latency rose 1.2–2.2x while request
throughput rose 6%. **Use N=8 for FastWAM**; the template encodes it together with
`batching.max_batch_size: 8` and `run.unit_timeout_sec: 2400` (a hung unit would
otherwise hold its slot for `chunk x timeouts.per_episode_sec` = 20 h).

Full clean sweep (50 tasks × 100 episodes, seed 100000, offline expert check, 8×A800):

| | Value |
|---|---|
| coverage | 5,000/5,000, 590/590 units, 0 retries, `validation.ok=true` |
| success rate | **92.10%** vs **91.88%** in the paper (+0.22 pt) |
| worker phase / end-to-end | **1.84 h / 1.93 h** |
| throughput | 45.3 episodes/min (43.2 end-to-end) |
| baseline (`demo_clean` only, 16 slots, same protocol) | 28.6 h → **15.5x** (14.8x end-to-end) |

Per task the mean deviation is +0.22 pt; 49 of 50 tasks are within ±7 pt. The one real
gap is `open_microwave` (35% vs 62%), reproduced across three independent runs — that
task needs the official `deploy_policy` entry point to tell a protocol effect from a
checkpoint weakness. The randomized column is also finalized (5,000 episodes, 92.12%
success): 2.36 h end-to-end / 2.29 h worker, **13.5× / 14.0×**.

## Calibration results

Reference environment: 8×A800-80GB, pi05, `adjust_bottle`, official 400-step limit, offline
expert check, `E = 16N`, two episodes per unit.

| N | unit wall | startup | rollout / episode | wall throughput (per GPU) | steady throughput (per GPU) | peak VRAM |
|---|---|---|---|---|---|---|
| 6 | 204.5 s | 167 s | 17.0 s | 3.52 ep/min | 21.1 ep/min | — |
| 8 | 266.6 s | 221 s | 20.8 s | 3.60 ep/min | 23.1 ep/min | — |
| 10 | 323.8 s | 275 s | 22.0 s | 3.71 ep/min | 27.3 ep/min | ~58–60 GB |
| 12 | 389.0 s | 341 s | 21.9 s | 3.70 ep/min | 32.9 ep/min | ~75 GB |

Observations from this run: steady throughput keeps rising through `N=12` (no plateau
yet), while peak memory grows roughly linearly with `N` and approaches the 80 GB card
limit at `N=12`; process startup dominates the wall metric at these unit sizes. Memory
depends on the benchmark scene, the model and the renderer settings — measure on your
setup with `calibrate.py` and keep headroom.

## Measured speedup

Single-task comparison against the original entry point (pi05, same task, 50 episodes,
official step limits, 8 GPUs):

| Task | Baseline | Parallel config | Speedup |
|---|---|---|---|
| `adjust_bottle` (400 steps) | 1040 s total / 699 s episode phase | 513 s / 199 s | 2.0× / 3.5× |
| `open_microwave` (1500 steps) | 4984 s / 4701 s | 756 s / 453 s | 6.6× / 10.4× |

The second number excludes model loading and service startup (about 5 min for eight
services); sim-worker process startup is included. The two runs use different seed sets
(see [Result alignment](../parallel_eval.md#8-result-alignment)), so the failure counts
are not directly comparable. Full-scale π0.5 (50 tasks × 100 episodes): 41.03 h → 1.77 h,
**23.2× E2E / 24.6× steady**. Full-scale FastWAM numbers are in
[FastWAM: batching is the lever](#fastwam-batching-is-the-lever-n-is-not) above.

> **Reproducibility note.** This pipeline is not bit-reproducible on GPU: two identical
> runs (same config, fixed `model.noise_seed`, `max_batch_size: 1`) still differ by 1–3
> steps on the same seed. Per-episode regression against another run is therefore not a
> usable equivalence test; compare aggregate success rates instead (n≥50 has ±7pt
> binomial noise at 1σ, ±14pt at 95%). This is also why the chunk switches above stay
> off by default: their per-episode effect cannot be separated from that noise floor.

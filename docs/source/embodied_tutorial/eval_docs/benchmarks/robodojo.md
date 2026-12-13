# RoboDojo Evaluation

RoboDojo is an Isaac Sim 5.1 benchmark for the dual-arm ARX X5 (`arx_x5`): 42 tasks plus 12
`_random` layout variants, 54 configurations in total. The LoongForge eval module reuses
RoboDojo's official Isaac Sim client unchanged and plugs in through XPolicyLab, so success is
latched by the official reward modules and the evaluation protocol stays the benchmark's own.

Eight LoongForge models have a RoboDojo bridge; six of them were checked against the
benchmark's own published policies on the full 54-configuration sweep (see Verification).

## Step 0: Download weights

The benchmark publishes its reference checkpoints under
[RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
(`ckpt/RoboDojo/<policy>/`). Each bridge below names the policy directory it expects.

| `action_bridge` | Model | Reference checkpoint |
|---|---|---|
| `lingbot_va_joint30` | LingBot-VA | `Lingbot_VA/robodojo_sim_arx_x5_v21/checkpoint_step_5000` |
| `pi05_joint14` | pi0.5 | `Pi_05/` (openpi / orbax, convert to PyTorch first) |
| `pi05_sf_joint14` | Spatial_Forcing | `Spatial_Forcing/` (pi0.5 + a training-only VGGT alignment loss) |
| `xvla_ee20` | X-VLA | `X_VLA/` |
| `fastwam_joint14` | FastWAM | `FastWAM/` |
| `gr00t_n17_joint14` | GR00T-N1.7 | `GR00T_N17/` |
| `gr00t_n16_joint14` | GR00T-N1.6 | no official RoboDojo checkpoint — code parity only |
| `dreamzero_joint14` | DreamZero-AgiBot | public DreamZero-AgiBot weights — code parity only |

## Step 1: Environment setup

Install RoboDojo and its Isaac Sim 5.1 simulator following the official repository, then
point the runner at the checkout with `env.robodojo_root` (or `ROBODOJO_ROOT`). Nothing has to
be copied into the checkout by hand: RoboDojo resolves `--policy_name` to a package under
`XPolicyLab/policy/<name>/`, so the runner generates that package (episode loops, `Model`
entry, `deploy.yml`) on every run and refreshes it when LoongForge changes. A package that
LoongForge did not generate is left untouched and the run fails instead.

Two Python environments are needed, and they are *not* interchangeable:

- **Sim env** (`env.robodojo_python`) — the Isaac Sim environment that runs
  `scripts/eval_policy.sh`. RoboDojo pins `websockets 12`.
- **Policy env** (`env.policy_python`, by default the LoongForge server's Python) — hosts
  the XPolicyLab policy server with the LoongForge bridge. XPolicyLab's server needs
  `websockets>=14` (`websockets.asyncio`), which the sim env cannot provide, so the runner
  starts the bridge in this second environment.

⚠️ Common issues:

- **Headless rendering.** The client renders through Vulkan; check the NVIDIA ICD before the
  run (`VK_ICD_FILENAMES`), and keep Isaac Sim's shader cache warm — a cold cache adds
  minutes to every process start.
- **Crash dialogs.** After a GPU or PhysX crash Isaac Sim's crash reporter keeps trying to
  open a `zenity` dialog and the client never exits. The runner watches for that and stops a
  client that makes no step progress for 240 s afterwards.
- **Proxies.** The runner strips `http_proxy` / `https_proxy` from both child environments:
  the bridge talks to `127.0.0.1` and a proxy breaks the WebSocket upgrade.

## Step 2: Run evaluation

Run from the LoongForge environment; the runner starts the sim client itself.

```bash
cd /path/to/LoongForge
examples/embodied/lingbot_va/eval/run_robodojo_eval.sh    # CONFIG=... to pick a config
```

Example configs (fill the `/path/to/...` placeholders first):

| Model | Config |
|---|---|
| LingBot-VA | `examples/embodied/lingbot_va/eval/configs/robodojo/stack_bowls_smoke.yaml`, `robodojo_all_tasks.yaml` |
| pi0.5 | `examples/embodied/pi05/eval/configs/robodojo/stack_bowls.yaml` |
| Spatial_Forcing | `examples/embodied/pi05/eval/configs/robodojo/stack_bowls_spatial_forcing.yaml` |
| X-VLA | `examples/embodied/xvla/eval/configs/robodojo/put_bottles_into_dustbin.yaml` |
| FastWAM | `examples/embodied/fastwam/eval/configs/robodojo/put_bottles_into_dustbin.yaml` |
| GR00T-N1.7 / N1.6 | `examples/embodied/gr00t_n1_7/eval/configs/robodojo/put_bottles_into_dustbin.yaml`, `gr00t_n1_6/...` |
| DreamZero | `examples/embodied/dreamzero/eval/configs/robodojo/put_bottles_into_dustbin.yaml` |

Key config fields:

| Key | Meaning |
|---|---|
| `benchmark.task_name` | RoboDojo task, e.g. `stack_bowls`; `benchmark.seed` selects the layout set (`Assets/Eval_Layout/<env>/<seed>`) |
| `benchmark.action_bridge` | Selects the per-model protocol (table above) |
| `benchmark.first_chunk_len` / `chunk_len` | The model's chunk schedule; the bridge flags the last action of each chunk so the plugin's loop matches the official one. LingBot-VA derives them from `model.frame_chunk_size` / `action_per_frame` |
| `benchmark.eval_num` | Cap on episodes (default: the task's native count) |
| `benchmark.eval_batch` / `num_envs` | RoboDojo's batched mode: several envs in one Isaac Sim process (below) |
| `env.robodojo_root` / `robodojo_python` / `policy_python` | The checkout and the two environments from Step 1 |

### Several envs per Isaac Sim process (`eval_batch`)

RoboDojo's own batched mode runs `num_envs` envs in one Isaac Sim process and calls
`eval_one_episode_batch`. Set `benchmark.eval_batch: true` and `benchmark.num_envs: <k>`; the
runner then generates the plugin under the name `LoongForgeBatch` with `eval_batch: true` in its
`deploy.yml` (RoboDojo reads it from there, in the sim process) and writes a copy of
`scripts/eval_policy.sh` with the env count into the run directory — the official script takes
`num_envs` from the sim config and drops unknown flags, so it cannot be passed through. Exactly
two lines of the copy differ from the official script, both matched verbatim, so an upstream
change fails the run instead of silently evaluating something else.

The bridge keeps one episode id, PayloadBuilder, ActionDecoder and trace file per env, and
asks the server for a whole chunk per env per chunk (the official batched loop executes it
step by step). The per-step protocol of one env per process is unchanged.

Memory, not throughput, is the limit: with the ARX X5 scenes one Isaac Sim process costs
about 10 GB plus the policy server's own footprint, so a 96 GB card fits roughly
2 processes × 10 envs. An env without an episode still simulates and renders (its seed is
`None`, it is only marked done), so the runner never creates more envs than the run has
episodes.

### Seed refill (abandoned / unstable layouts)

The official client walks the task's whole layout directory and, when a seed is abandoned
(PhysX) or unstable, pulls the next unused seed from that pool instead of skipping the
episode. By default (`benchmark.layout_fallback: true`), each LoongForge shard uses its
own primary layouts first and claims replacements only when it runs short. Shards of the
same task, environment and seed share a replacement pool that excludes all primary
layouts. Each replacement belongs to just one shard, including across retries.

A sweep is complete only when it has the requested number of evaluated episodes. If
the pool runs out, the missing episodes are reported rather than counted as failures or
skips. Parallel shards can select different replacements from the unsharded official
client even when both reach the same episode count. `results.jsonl` records the actual
`layout_id` and, for a sharded run, its `planned_layout_id`. Compare the actual layout
sets before comparing results episode by episode. `layout_fallback: false` opts back
into the legacy fixed-layout mode.

## Verification

Full sweep, 54 configurations × seed 0 (2,100 episodes), LoongForge versus the benchmark's own
policy run on the same layouts. The CI is the 95% interval for the difference of two
independent proportions.

| Model | LoongForge | Official | Difference |
|---|---|---|---|
| Spatial_Forcing | 9.29% | 9.38% | −0.10 pp (±1.76) |
| pi0.5 | 8.43% | 9.19% | −0.76 pp (±1.71) |
| X-VLA | 7.05% | 6.95% | +0.10 pp |
| FastWAM | 1.43% | 1.33% | +0.10 pp (±0.71) |
| GR00T-N1.7 | 0.76% | 1.00% | −0.24 pp (±0.57) |
| LingBot-VA | 0.00% (0/2100) | 0.05% (1/2100) | −0.05 pp (±0.09) |

Every difference falls inside its CI, and no per-configuration difference is significant.
LingBot-VA's published SFT checkpoint is near zero on RoboDojo, so success rate carries no
signal there; the stronger evidence is per-episode agreement — 2,099 of 2,100 episodes end
with the same success flag as the official run.

GR00T-N1.6 and DreamZero have no official RoboDojo policy to compare against (no checkpoint
and no plugin): they are verified by a smoke run plus unit tests that check the payload and
the call sequence against the official source of the sibling policy.

> **Reproducibility note.** RoboDojo is not bit-reproducible: two runs of the same code and
> seed diverge from the first chunk (max |Δaction| ~3e-3 at step 0), so per-episode regression
> against another run is not an equivalence test. Compare aggregate success rates, and use
> offline action parity (same observations, same seed) when a change should be numerically
> neutral.

## Outputs

Besides the standard outputs (user guide §4), the runner copies the official `_result.json`
into `artifacts/robodojo/<task>/seed<seed>/`, records the official result directory and the
video paths, and writes one `results.jsonl` row per episode carrying RoboDojo's
partial-progress `score`. Videos stay where the official client wrote them
(`<robodojo_root>/eval_result/...`) — they are the bulk of the disk cost, so prune them
between sweeps. With `run.trace: true` the bridge also writes a per-episode action trace
(`trace/ep<NNNN>.jsonl`, or `trace/b<batch>e<env>.jsonl` under `eval_batch`), which is what
the offline parity check reads.

A client that exits 0 without its `(eval completed)` line counts as failed: the official
client also exits 0 when it fails while building the environment.

## Performance Optimization & 8-GPU Benchmarks

When running the full 54-configuration (2,100-episode) sweep on 8×96 GB GPUs, LoongForge combines resident Kit process reuse (`kit_group_units`), `chunk_start_obs_only` with `stride=1` intermediate render-sync flush (`ObsManager.render_for_capture()` without GPU-to-CPU readback or intermediate `ffmpeg`/`deepcopy`/`update_obs_batch` RPC), non-essential USD listener muting (`usd_extra_listeners_off`), `joint_state_nocopy`, and LPT task scheduling (`plan_order: lpt_long`). The three sim patches are on by default (see the switch table below). A 600 s cold-start watchdog kills and re-dispatches units that make no step progress, removing deadlock tails. `unpaced_render` is available but opt-in: at 8-GPU saturation a single `k4e10` `flush_render` already costs ~183 ms, far above the 40 ms pacing budget, so the limiter has no sleep to remove; it can help at low concurrency where a render finishes under 40 ms.

### Optimization switches

Every optimization is a config field, so a run records exactly what it used. The defaults keep
the official call order and the official epic-level semantics; a switch changes throughput or
media granularity, never how success is judged.

| Switch | Default | Effect | Measured gain (full sweep at saturation) | Human-observable impact |
|---|---|---|---|---|
| `benchmark.eval_batch` + `benchmark.num_envs` | `false` / native | Several envs in one Isaac Sim process | The largest step (enables the `k×e` recipes below) | None: one video per env |
| `benchmark.kit_group_units` | `1` (off) | One Kit process runs consecutive units | ~7% (removes per-unit Kit restarts) | None |
| `benchmark.plan_order: lpt_long` | `task` (use `lpt_long` for full sweeps) | Longest units start first; needs `task_est_sec` for large sweeps | Less tail idle on a shared queue | None |
| `benchmark.sim_patches` | `[joint_state_nocopy, usd_ui_listeners_off, usd_extra_listeners_off]` | In-process patches: joint-state views instead of copies, non-essential USD listeners muted | `take_action` −8.5% / −9.7% / −3.1% | UI panels and viewport do not refresh in GUI debugging; headless runs are unaffected |
| `benchmark.chunk_start_obs_only` | on when `eval_batch: true` | Observe only at chunk start; intermediate steps still call `render_for_capture()` every step (`chunk_obs_render_stride: 1`) so RTX temporal buffers stay clean | Removes 59–69% of the per-step observation cost | Episode videos keep one frame per chunk instead of one per step |
| `benchmark.batch_parallel` | `false` | Send each env's chunk request on its own connection; the server batches what arrives together (its ceiling comes from the model's server config) | pi0.5 +17% at the same `k` | None |
| `sim_patches: [unpaced_render]` | off (opt-in) | Disable Kit wall-clock rate limiting inside `BaseEnv.render()` | Neutral at 8-GPU saturation (a render already costs ~183 ms vs the 40 ms pacing budget); may help at low concurrency | None |
| `LOONGFORGE_ROBODOJO_STARTUP_HANG_SEC` | `600` | A unit with no `step:` progress for 600 s is killed and re-dispatched | Removes cold-start deadlock tails (one X-VLA sweep: −2,004 s wall) | None |
| `benchmark.layout_fallback` | `true` | Refill abandoned or unstable layouts from a shared pool after using the shard's primary layouts | Targets the requested number of evaluated episodes; reports a shortfall if the pool runs out | None |

The three default sim patches are hardware-independent, leave the call order unchanged, and
refuse to load when the RoboDojo source no longer matches their fingerprints. `sim_patches: []`
turns them off without disabling seed refill. `chunk_start_obs_only: false` restores per-step observations and per-step
videos. Everything else (`eval_batch`, `num_envs`, `kit_group_units`, `batch_parallel`) depends
on the GPU: keep them explicit so a small card fails with a clear OOM instead of silently
running slower.

### Human-in-the-loop mode

For debugging with the Isaac Sim GUI or when per-step videos are required, turn the
media-visible switches off:

```yaml
benchmark:
  eval_batch: false        # one env per process
  chunk_start_obs_only: false
  sim_patches: []          # restore USD listeners / joint-state copies
```

This costs throughput only; evaluation logic and success criteria are identical.

### How to tune `k` (Kits per GPU) and `e` (envs per Kit) on your GPUs

`k` is the number of resident Isaac Sim processes per GPU and `e` is `benchmark.num_envs`, the
envs each of them drives. Tune them on one GPU before a full sweep:

1. **Fix `e` at the official batch size (10) and sweep `k` from 2 upward.** Each Kit costs a
   fixed ~10 GB plus ~1–2 GB per env in ARX X5 scenes; heavy scenes (`make_toast*`) push one
   Kit to ~17–19 GB. Pick the highest `k` whose peak stays below ~95% of the card and whose
   episodes/hour stops improving; a run that aborts with CUDA OOM means `k` is one step too
   high (watch `torch.cuda.max_memory_allocated` per Kit, not the whole-GPU number, to tell
   "one Kit grew" from "too many Kits").
2. **Then sweep `e` around the chosen `k`** (5 vs 10). More envs amortize one Kit's fixed cost
   but grow memory linearly; keep enough headroom for the heaviest task in the sweep, not for
   the average.
3. **Stagger the start** (`coordinator.launch_stagger_sec: 35..40`, seconds between unit
   launches on the same sim GPU). Cold shader caches and CUDA graph capture make the first
   minute spiky; staggering avoids the artificial peak that otherwise caps `k`.
4. **Keep `OMP_NUM_THREADS=6` on 8-GPU hosts.** At 24–32 resident Kits the CPUs are the shared
   bottleneck; the default 8 threads per Kit oversubscribes and slows every Kit down.
5. **Validate with the heaviest tasks** (`make_toast*`, `imitate_sorting_sequence`,
   `store_tools_in_toolbox`) and at least one full task before declaring a recipe stable. A
   recipe that only ran `stack_bowls` can still OOM on the 54-task sweep.

The recipes below were tuned this way on 8×96 GB GPUs; on 80 GB cards start from `k2e5` for
the heavy models and `k3e10` for FastWAM, and re-run step 1.

### Recommended 8×96 GB GPU Concurrency & Optimization Parameters

| Model | Official Optimal (`eval_batch`) | LoongForge Optimal (`k×e`) | LoongForge recipe (`OMP_NUM_THREADS=6` unless noted) |
|---|---|---|---|
| **FastWAM** | `k2e10` (`FastWAM_EvalBatch`, `eval_batch=true`) | `k3e10` (`launch_stagger_sec: 40`) | `OMP_NUM_THREADS=8`, `eval_batch: true`, `num_envs: 10`, `kit_group_units: 2`, `batch_parallel: true` (`server.batching.max_batch_size: 16`), default `sim_patches`, `chunk_start_obs_only` (auto), `plan_order: lpt_long` |
| **pi0.5** | `k2e10` (native `eval_batch=true`, `XLA_MEM=0.3`) | `k4e10` (`launch_stagger_sec: 35`) | `eval_batch: true`, `num_envs: 10`, `kit_group_units: 2`, `batch_parallel: true` (`server.batching.max_batch_size: 16`), default `sim_patches`, `chunk_start_obs_only` (auto), `plan_order: lpt_long`; heavy 54-task scenes (`~17–19 GB/Kit`) make `k5e10` OOM |
| **X-VLA** | `k4e10` (native `eval_batch=true`) | `k4e10` (`launch_stagger_sec: 35`) | Same as pi0.5 with `batch_parallel: false` (`k5e10` similarly hits heavy-scene VRAM limit) |
| **GR00T-N1.7** | `k4e10` (`GR00T_N17_EvalBatch`, `eval_batch=true`) | `k4e10` (`launch_stagger_sec: 35`) | Same as X-VLA |
| **LingBot-VA** | `k2e1` (`eval_batch=false` required) | `k2e1` | `eval_batch: false`, `chunk_start_obs_only: false`, `kit_group_units: 2`, default `sim_patches`, `plan_order: lpt_long` |

**Early dispatch of crash-prone tasks:** Under `plan_order: lpt_long` (`long_task_est_sec: 80`), tasks prone to occasional Isaac Sim / PhysX `rc=99` resets (`store_laptop_and_headphones` and `store_laptop_and_headphones_random`) can otherwise be dispatched late and turn a single retry into a sweep-ending tail. Overriding their per-episode estimate to `79` s (just below `80` s) dispatches them at the front of the non-long queue without altering the 8-GPU long-task shard rotation. `sim_patches.unpaced_render` remains opt-in and disabled by default: on saturated 8-GPU X-VLA runs, single-step render time (~183 ms) already exceeds the 40 ms pacing budget and showed no net speedup.

### 8-GPU Wall Time and Success Rates

All four models below were evaluated across the full 54-configuration / 2,100-episode RoboDojo suite with layout refill enabled, using the same frozen codebase, default simulation patches, early-dispatch schedule above, and empirical maximum stable concurrency per 96 GB GPU (`eval_batch=true` on batch-capable baselines). Every run completed `2,100/2,100` valid policy episodes with zero late-sweep crash-retry tail; denominators include only completed policy successes and policy failures (unstable skips, PhysX aborts, and infra failures are excluded and refilled). Because actual replacement layouts differ slightly between sides and strict host-level audit coverage was incomplete (see notes below), all wall-time multipliers are reported strictly as **observed wall-time ratios**, not contention-free same-layout speedups.

| Model | Official Fastest Wall Time | LoongForge Outer Wall Time | Observed Wall-Time Ratio | Full-Sweep Success Rate (LF vs Official, `/2,100`) | Actual Layout Overlap (Shared / Unique per Side) | Shared-Layout Paired Diff (95% CI) |
|---|---|---|---|---|---|---|
| **FastWAM** | `13,053.52 s` (3.63 h, `k2e10`, peak 87.5 GB) | `6,391.21 s` (1.78 h, `k3e10`)¹ | **2.04×** (−51.0%) | `33/2,100 (1.57%)` vs `28/2,100 (1.33%)` | `2,089` shared (`11` / `11`) | `+0.24 ± 0.49 pp` (within CI) |
| **pi0.5** | `12,157.17 s` (3.38 h, `k2e10`, peak 95.6 GB) | `6,261.56 s` (1.74 h, `k4e10`)² | **1.94×** (−48.5%) | `183/2,100 (8.71%)` vs `163/2,100 (7.76%)` | `2,081` shared (`19` / `19`) | `+0.96 ± 1.14 pp` (within CI) |
| **X-VLA** | `12,971.73 s` (3.60 h, `k4e10`, peak 86.3 GB) | `7,036.16 s` (1.95 h, `k4e10`)³ | **1.84×** (−45.8%) | `144/2,100 (6.86%)` vs `153/2,100 (7.29%)` | `2,084` shared (`16` / `16`) | `−0.38 ± 0.82 pp` (within CI) |
| **GR00T-N1.7** | `11,553.39 s` (3.21 h, `k4e10`, peak 95.0 GB)⁴ | `6,367.64 s` (1.77 h, `k4e10`)⁴ | **1.81×** (−44.9%, ref. only)⁴ | `14/2,100 (0.67%)` vs `12/2,100 (0.57%)`⁴ | `2,085` shared (`15` / `15`)⁴ | `+0.10 ± 0.44 pp` (within CI)⁴ |

1. **FastWAM:** Outer wall time includes startup and shutdown (8 replacement layouts used; all last 5 finishing units had 0 retries). Host resource audit observed **no external GPU processes** (`confirmed_contention=false`), while strict coverage checks did not sign off (`coverage_ok=false`) solely because of sustained unattributed GPU memory delta between device total and summed host PID memory; max sample gap `2.83 s`, mean external CPU `6.85` cores.
2. **pi0.5:** Completed `2,100/2,100` valid episodes (15 replacement layouts; all last 5 units had 0 retries). Against an independent historical official precision control (`193/2,100`, `9.19%`), the sides shared `2,081` layouts (`19` unique per side) with paired difference `−0.53 ± 1.20 pp` (within 95% CI). Host audit recorded brief external GPU processes from another workload near launch (`confirmed_contention=true`), plus two transient GPU PID identity mismatches and sustained unattributed GPU memory delta (`coverage_ok=false`); max sample gap `3.38 s`, mean external CPU `7.18` cores.
3. **X-VLA:** Completed `2,100/2,100` valid episodes (10 replacement layouts; all last 5 units had 0 retries). Against an independent historical official precision control (`146/2,100`, `6.95%`), the sides shared `2,082` layouts (`18` unique per side) with paired difference `−0.10 ± 0.89 pp` (within 95% CI). Host audit observed **no external GPU processes** (`confirmed_contention=false`), while strict coverage checks did not sign off (`coverage_ok=false`) due to one transient GPU PID identity mismatch and sustained unattributed GPU memory delta; max sample gap `3.34 s`, mean external CPU `7.06` cores.
4. **GR00T-N1.7:** Completed `2,100/2,100` valid episodes (8 replacement layouts; all last 5 units had 0 retries). The fastest official batch baseline (`11,553.39 s`, `12/2,100`) had resource-audit coverage for only `22.8%` (`2,629 s`) of its wall time (`timing_valid=false`), so its timing and the `1.81×` observed wall-time ratio are reference-only. Keeping the independent historical precision reference separate: official scored `21/2,100 (1.00%)` vs LoongForge `14/2,100 (0.67%)`, with `2,088` shared layouts (`12` unique per side) and shared-layout paired difference `−0.34 ± 0.51 pp` (within 95% CI). On the LoongForge run, host audit observed **no external GPU processes** (`confirmed_contention=false`), while strict coverage checks did not sign off (`coverage_ok=false`) due to one transient GPU PID identity mismatch and sustained unattributed GPU memory delta; max sample gap `2.99 s`, mean external CPU `7.94` cores.

# Evaluation Module

> **Note:** This module is still under active development and may see changes or adjustments in the future.

This directory contains the LoongForge-Embodied offline evaluation module. It runs benchmark clients and model policy servers as separate processes connected by a WebSocket/msgpack-numpy RPC protocol.

## Architecture

The benchmark client and the policy server run as separate processes:

```text
Benchmark env (client)                          Policy server
  ├─ Adapter                                      ├─ ModelFactory
  │    env obs → canonical observation            │    loads the model, wraps predict_action
  ├─ PayloadBuilder                               ├─ GenericPredictActionPolicy
  │    canonical → predict_action kwargs          │    RPC / chunk cache / shape check
  └─ ActionDecoder                                └─ model.predict_action
       raw chunk → env action                          model inference + normalization

                ◄──────── WebSocket + msgpack-numpy RPC ────────►
                           PolicyRequest / Response
```

Every benchmark drives the same four-stage chain: `Adapter.obs_to_canonical` → `PayloadBuilder.build` → `model.predict_action` (over RPC) → `ActionDecoder`. Details for code contributors: the [evaluation protocol](../../../docs/source/embodied_tutorial/eval_docs/eval_protocol.md) and the [model integration guide](../../../docs/source/embodied_tutorial/eval_docs/model_integration.md).

## Docs

| Doc | Audience | Content |
|---|---|---|
| [User guide](../../../docs/source/embodied_tutorial/eval_docs/user_guide.md) | eval users | Supported models/benchmarks, quick start, config reference, outputs, troubleshooting |
| [Benchmark pages](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/index.md) | eval users | Per-benchmark reproduction guides (env setup, run, verification) |
| [Model integration](../../../docs/source/embodied_tutorial/eval_docs/model_integration.md) | code contributors | New-model integration checklist + `predict_action` contract + development notes |
| [Evaluation protocol](../../../docs/source/embodied_tutorial/eval_docs/eval_protocol.md) | code contributors | Architecture, components, data protocol, PolicyClient interface |
| [Benchmark environments](../../../docs/source/embodied_tutorial/eval_docs/benchmark_envs.md) | eval users | Verified per-benchmark env version records (install per the official benchmark homepages) |
| [Parallel evaluation](../../../docs/source/embodied_tutorial/eval_docs/parallel_eval.md) | eval users | Multi-GPU orchestration: config reference, chunk execution, N calibration, result-alignment caveats |

## Quick Start

The example below runs LIBERO with pi05:

1. **Set up the LIBERO environment** — please refer to the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) for installation; for the eval client deps and common issues, check the [LIBERO guide](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/libero.md#step-1-environment-setup); the verified environment version lists are in [benchmark_envs.md](../../../docs/source/embodied_tutorial/eval_docs/benchmark_envs.md).
2. **Get the weights and edit the config** — download [lerobot/pi05_libero_finetuned_v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044), then fill the `/path/to/...` placeholders in `examples/pi05/eval/configs/libero/object_smoke.yaml`. A field-by-field example: the [user guide](../../../docs/source/embodied_tutorial/eval_docs/user_guide.md#2-quick-start); the config layout: [user guide §3](../../../docs/source/embodied_tutorial/eval_docs/user_guide.md#3-configuration-reference).

3. **Run** — execute the script inside the **benchmark** environment:

    ```bash
    cd /path/to/LoongForge
    examples/pi05/eval/run_libero_eval.sh
    ```

The LIBERO simulator runs in the benchmark environment; the policy server is launched from the YAML `server.python` field, pointing at the LoongForge environment. Other models/benchmarks: the [user guide](../../../docs/source/embodied_tutorial/eval_docs/user_guide.md) and the [benchmark pages](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/index.md).

To run several sim workers per GPU behind a global queue, add `servers:` and `pools:` to the YAML and use the parallel entry (`examples/pi05/eval/run_*_eval_parallel.sh`). Configuration, chunk switches, N calibration and result-alignment caveats: [Parallel evaluation](../../../docs/source/embodied_tutorial/eval_docs/parallel_eval.md).

To calibrate against an inference service that is already running (one model load for the whole `N` sweep instead of one per point), set `server.external_urls` in the calibration config and start the services yourself — see [parallel evaluation §5.1](../../../docs/source/embodied_tutorial/eval_docs/parallel_eval.md#51-reusing-a-resident-inference-service).

## Parallel evaluation

To scale a run beyond one sim per GPU, add `servers:` and `pools:` to the YAML: one inference service per GPU plus `N` sim workers per GPU, all behind a global FIFO queue. The coordinator dispatches episode units to free slots as they drain, so there is no wave barrier.

```yaml
servers:
  - gpus: [0, 1, 2, 3, 4, 5, 6, 7]
pools:
  cpu_sim:                 # CPU-sim (LIBERO, CALVIN); use gpu_sim for RoboTwin / SimplerEnv
    n_sims_per_server: 32
```

Run with the parallel entry (`examples/pi05/eval/run_*_eval_parallel.sh`). The knobs that matter most:

- `n_sims_per_server` — sim workers per GPU (`N`); sweep it with `calibrate.py` to find the throughput knee.
- `episodes_per_chunk` — episodes per unit; larger amortizes the per-unit process startup, at the cost of a longer tail.
- `server.batching` — `max_batch_size` / `max_wait_ms`; batching the request stream raises GPU utilization on inference-heavy models.
- `plan_order` — `lpt` / `lpt_long` front-load long tasks so they do not strand the tail.
- `return_action_chunk` + `skip_intra_chunk_obs` — client-owned action chunks with camera renders skipped inside a chunk (open-loop inside a chunk; not bit-identical to a per-step run).

Full config reference, N calibration and result-alignment caveats: [Parallel evaluation](../../../docs/source/embodied_tutorial/eval_docs/parallel_eval.md). Measured speedups are in [Performance](#performance) below.

## Supported Matrix

| Model | LIBERO | CALVIN | SimplerEnv (WidowX) | RoboTwin | RoboDojo | ManiSkill |
|---|---|---|---|---|---|---|
| **Pi0.5** | task success ([lerobot/pi05_libero_finetuned_v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044)) | connectivity only | connectivity only | task success ([motus-robotics/pi0.5_robotwin2](https://huggingface.co/motus-robotics/pi0.5_robotwin2)) | task success (`ckpt/RoboDojo/Pi_05`) | connectivity only |
| **xvla** | task success ([2toINF/X-VLA-LIBERO](https://huggingface.co/2toINF/X-VLA-LIBERO)) | connectivity only | task success ([2toINF/X-VLA-WidowX](https://huggingface.co/2toINF/X-VLA-WidowX)) | task success ([2toINF/X-VLA-RoboTwin2](https://huggingface.co/2toINF/X-VLA-RoboTwin2)) | task success (`ckpt/RoboDojo/X_VLA`) | connectivity only |
| **GR00T-N1.6** | task success ([0xAnkitSingh/GR00T-N1.6-LIBERO](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO)) | — | task success ([nvidia/GR00T-N1.6-bridge](https://huggingface.co/nvidia/GR00T-N1.6-bridge)) | — | smoke run only — no official RoboDojo checkpoint | — |
| **GR00T-N1.7** | task success ([nvidia/GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO)) | — | task success ([nvidia/GR00T-N1.7-SimplerEnv-Bridge](https://huggingface.co/nvidia/GR00T-N1.7-SimplerEnv-Bridge)) | — | task success (`ckpt/RoboDojo/GR00T_N17`) | — |
| **FastWAM** | task success | — | — | task success | task success (`ckpt/RoboDojo/FastWAM`) | — |
| **LingBot-VA** | task success (Long) | — | — | task success | per-episode agreement with the official run (`ckpt/RoboDojo/Lingbot_VA` scores ~0 on RoboDojo) | — |
| **LingBot-VLA-v2** | — | — | — | task success ([robbyant/lingbot-vla-v2-6b-robotwin](https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin)) | — | — |
| **Spatial_Forcing** | — | — | — | — | task success (`ckpt/RoboDojo/Spatial_Forcing`) | — |
| **DreamZero-AgiBot** | — | — | — | — | smoke run only — no official RoboDojo checkpoint | — |

- **Task success**: at least one episode passed the benchmark's official success criterion. RoboDojo results check the evaluation pipeline against released checkpoints, not LoongForge training results.
- **Weights**: RoboDojo checkpoint paths are relative to [RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo). See the [RoboDojo guide](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/robodojo.md) for verification details.
- **Connectivity only**: the pipeline runs with `random_init: true` and no score — either no domain weights are released, or the benchmark assets block a full run (e.g. xvla CALVIN: the weights are public, but the official online rollout needs the original-format validation dataset).
- **—**: no result listed.
- **GR00T-N1.7** additionally needs `transformers 4.57.3` in the policy env, the version Isaac-GR00T declares. The 5.3.0 our own `pyproject.toml` installs silently degrades every benchmark (`libero_10` 46/50 → 11/50, WidowX 85/120 → 35/120). See the [LIBERO](../../../examples/gr00t_n1_7/LIBERO/README.md#3-evaluation-setup) / [SimplerEnv](../../../examples/gr00t_n1_7/SimplerEnv/README.md#3-evaluation-setup) guides.
- **Detailed results**: see the [benchmark pages](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/index.md).

## Performance

Parallel evaluation runs one inference service per GPU plus `N` sim workers per GPU behind a global queue. Measured on 8×A800-80GB (LIBERO full 2000 episodes, same-backend pairing; RoboTwin full 5000 episodes, GPU-sim):

| Model | Benchmark | Scope | Before | After (E2E) | After (worker) | Speedup (E2E / worker) |
|---|---|---|---|---|---|---|
| Pi0.5 | LIBERO (EGL) | 4 suites, 50 ep/task | 80.24 min | 16.28 min | 12.55 min | 4.9× / 6.4× |
| Pi0.5 | RoboTwin | Easy, 100 ep/task | 41.03 h | 1.77 h | 1.668 h | 23.2× / 24.6× |
| FastWAM | LIBERO (OSMesa) | 4 suites, 50 ep/task | 173.7 min | 20.32 min | 16.80 min | 8.5× / 10.3× |
| FastWAM | LIBERO (EGL) | 4 suites, 50 ep/task | 73.9 min | 18.02 min | 14.57 min | 4.1× / 5.1× |
| FastWAM | RoboTwin | Easy, 100 ep/task | 28.6 h | 1.93 h | 1.84 h | 14.8× / 15.5× |
| FastWAM | RoboTwin | Hard, 100 ep/task | 32.0 h | 2.36 h | 2.29 h | 13.5× / 14.0× |

`Before` is the official LIBERO script with the same rendering backend, or the original RoboTwin setup for each model (16 slots for FastWAM Easy). RoboTwin Easy and Hard correspond to `demo_clean` and `demo_randomized`.

Both speedups use the full `Before` time as the numerator. Divide by `After (E2E)` for the end-to-end speedup (coordinator start to last record), or by `After (worker)` for the worker-phase ratio (excluding parallel service startup). Use E2E to compare total run times. Displayed times are rounded, so ratios calculated from them may differ slightly from the benchmark reports.

Measured runs and worker-count sweeps: [LIBERO](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/libero.md#measured-speedup) and [RoboTwin](../../../docs/source/embodied_tutorial/eval_docs/benchmarks/robotwin.md#measured-speedup); shared configuration and calibration: [Parallel evaluation](../../../docs/source/embodied_tutorial/eval_docs/parallel_eval.md).

## Model Interface

LoongForge model servers share a `predict_action(images, instructions, state=None, dataset_stats=None)` interface instead of a bespoke policy adapter per model. Client-side payload assembly lives in the per-model `PayloadBuilder`; env-side action decoding lives in the `ActionDecoder`; normalization stays inside the model's `predict_action()`. Architecture and protocol: the [evaluation protocol](../../../docs/source/embodied_tutorial/eval_docs/eval_protocol.md). Step-by-step integration checklist: the [model integration guide](../../../docs/source/embodied_tutorial/eval_docs/model_integration.md).

For dual-system VLA checkpoints supported by [DuoRT](https://github.com/duort-project/duort) (`pi05`, `gr00tn1d7`, `xvla`, `lingbot_vla_v2`), set `model.backend: duort` and point `server.python` to an environment with `duort` installed to serve single-GPU or parallel batched evaluation (`server.batching`) through DuoRT's CUDA-Graph / FP8 runtime (`server.duort_precision: auto | bf16 | fp8`).

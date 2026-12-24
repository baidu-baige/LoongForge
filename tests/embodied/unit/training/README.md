# Training regression tests

Run from the repository root in a separate Torch or Megatron training environment.

```bash
python -m pytest -q tests/embodied/unit/training -rsx
python -m pytest -q tests/llm_vlm/unit/training -rsx
python -m pytest -q tests/embodied/unit -rsx
```

The Torch embodied suite uses CPU Torch, Gloo, torchdata, pytest and the normal
trainer imports. Recipe discovery requires the embodied training packages. PEFT
is needed for the adapter round trips. Use a Torch build with CPU FSDP2 support.
The Megatron suite under `tests/llm_vlm/unit/training/` runs catalog checks
everywhere and exercises Megatron resolvers, schema instantiation, trainer phase
registration, masked loss, rerun replay, multimodal RoPE/packing and diffusion
timestep contracts when `transformer_engine`, `megatron.training` and
`megatron.energon` are present. Review skips and expected failures before
interpreting the totals. No pretrained weights, real training data, simulator or
remote logging service are needed.

## What the tests exercise

| Module | Scope |
| --- | --- |
| `tests/embodied/unit/training/test_discovery.py` | Validate all 20 registered Torch recipes against `configs/models`, lock down cold-import discovery defects in fresh subprocesses, and check `build_dummy_dataset` via an explicit 13-family table. |
| `tests/embodied/unit/training/test_recipes.py` | Parse shell launcher flags (28 launchers across 17 recipes + 3 config-only DreamZero recipes, including `--ddp-static-graph`) separately from synthetic order checks. Exercise protocol-specific sources (plain integer, cost-hinted, strict VLDA `(index, epoch)` tuple, DreamZero trajectory-sharded, GR00T-N1.7 episode-sharded) across two logical ranks, two restarts and epoch rollover. |
| `tests/embodied/unit/training/test_data_contracts.py` | Check transformed iterable stream cursors, worker-local RNG state dicts, multi-worker prefetching and partial final batches. |
| `tests/embodied/unit/training/test_preprocessing_vla.py` | Exercise real VLA transforms and preprocessors (`pi05`, `xvla` online vs independent precomputed `image_input`, real `VLDADataset(stage=2)` + `VLDASampler` cross-epoch negative-action change & resume, `wall_oss_0_5`, `giga_brain07`, `lingbot_vla_v2` wrapper with stubbed packing + optional `lingbotvla` symbol resolution, and real `Gr00tN1d6DataCollator` / `Gr00tN1d7DataCollator` with mid-stream sharded prefetch resume). |
| `tests/embodied/unit/training/test_preprocessing_wam.py` | Exercise real WAM / video-action transforms and preprocessors (`fastwam` multi-prompt SHA-256/SHA-1 cache parity + `_compute_video_loss_per_sample` mask/all-pad guard, `dreamzero` cache mixin + real `_build_dreamzero_transforms`, `lingbot_va` latent padding, `vpp2` normalization/cache + RoboDojo override, and `cosmos3` materialized `Cosmos3Batch.to("cpu").videos` multi-sample parity & RNG preservation). |
| `tests/embodied/unit/training/test_lifecycle.py` | Drive public `trainer.train()`, hooks, frozen modules, off-interval final save, step zero, persistent worker shutdown, DCP/PT/safetensors cuts, async DCP, LoRA weight-delta restore and custom trainers (`GR00T`, `VLDA`, `LingBot-VLA-v2` full trainer lookahead resume, `LingBot-VA`). |
| `tests/embodied/unit/training/test_optimizer.py` | Check first-match parameter groups, bias/norm and explicit decay exemptions, all 13 LR decay styles resumed across warmup, milestone and decay cuts with multi-group LRs, custom cosine plateau resume, `Muon` routing and `COATAdamW` ZeRO rejection. |
| `tests/embodied/unit/training/test_training_state.py` | Drive public `trainer.train()` for analytic SGD updates (`accumulation` 1/2/4), clipping, console/JSONL parity, log cadence, NaN/Inf/spike recovery, nonfinite backward grads and incomplete/weights-only checkpoint rejection. |
| `tests/embodied/unit/training/test_distributed.py` | Run production `wrap_model()` and `trainer.train()` on two Gloo processes across 12 resume modes with cross-rank replica and weight-delta checks, verify 2-rank updates against an independent single-process global-batch reference (`ddp`, `zero`, `fsdp`, `tensor_wise`, `ddp-lora`), and verify asymmetric 2-rank async DCP `all_reduce(MIN)` barrier & mid-loop poll commit. |
| `tests/llm_vlm/unit/training/test_catalog.py` | Resolve all 117 registered models across Megatron and Torch engines, parse all additional YAML files under `configs/models/`, and preserve caller `GlobalHydra` state. |
| `tests/llm_vlm/unit/training/test_megatron.py` | Resolve all 97 Megatron configs with custom OmegaConf resolvers, instantiate `TransformerConfig`/`VLMModelConfig` (95 pass + 2 `internlm2.5` strict `xfail`), verify `TRAINERS_BY_ENGINE[MEGATRON]` phase registration, and test LLM masked/ChunkPipe loss, InternVL masked loss, `RerunDataIterator`, `get_mrope_index`, and Wan / Qwen-Image diffusion timestep contracts. |
| `tests/llm_vlm/unit/training/test_packing.py` | Exercise left/right padding and ChunkPipe metadata in `DataCollatorForSupervisedDataset` and VLM sequential token/image packing in `Packer`. |

## Coverage matrix by family and engine

Legend: **Real** = production code exercised directly; **Offline stub** = real repo transform/collator with local offline tokenizer or minimal external HF processor stub; **Shared engine** = verified via shared `FinetuneTrainer` + tiny synthetic policy on CPU/2-rank Gloo; **Custom + tiny** = production custom trainer subclass with tiny policy; **Unit fn** = standalone production function test; **Optional skip** = explicitly skipped when optional upstream package is absent; **XFail** = strict, typed expected failure.

| Engine / Family | Config / Schema | Sampling / Order | Preprocessing / Collation | Training Step | Checkpoint Resume |
| --- | --- | --- | --- | --- | --- |
| Torch / `pi05` | Real | Real | Real (offline tokenizer) | Shared engine | Shared engine |
| Torch / `xvla` | Real | Real | Real (online + independent precomputed) | Shared engine | Shared engine |
| Torch / `vlda` | Real | Real (`(index, epoch)` strict) | Real `VLDADataset(stage=2)` + `VLDASampler` | Custom + tiny (EMA) | Custom + tiny + manifest guards |
| Torch / `fastwam` | Real | Real (+ `fixed` epoch) | Real (SHA-256/SHA-1 cache) | Shared engine + real video-loss mask fn | Shared engine |
| Torch / `vpp2` | Real (+ RoboDojo) | Real | Real (norm + text cache + RoboDojo) | Shared engine | Shared engine |
| Torch / `lingbot_va` | Real | Real (+ balanced switch) | Real (latent padding) | Custom + tiny (loss guard) | Shared engine |
| Torch / `lingbot_vla_v2` | Real | Real | Wrapper real (stubbed packing); upstream symbol resolution optional skip | Custom + tiny (`TensorWise`) | Custom + tiny (lookahead trainer resume) |
| Torch / `gr00t_n1_6` | Real | Real | Real `Gr00tN1d6DataCollator` (offline VLM stub) | Custom + tiny (eager step) | Shared engine |
| Torch / `gr00t_n1_7` | Real | Real (1st restart; 2nd restart XFail) | Real `Gr00tN1d7DataCollator` + mid-stream sharded resume | Custom + tiny (eager step) | Shared engine |
| Torch / `cosmos3` | Real | Real | Real (eager vs materialized `.to("cpu").videos`) | Shared engine | Shared engine |
| Torch / `dreamzero` | Real (4 w/ launcher, 3 config-only) | Real (sharded + lazy workers) | Real `_build_dreamzero_transforms` + cache mixin | Shared engine | Shared engine |
| Torch / `wall_oss_0_5` | Real | Real | Real (`Qwen2VLImageProcessor`, NaN mask, MoE) | Shared engine | Shared engine |
| Torch / `giga_brain07` | Real | Real | Real (FAST DCT + norm) | Shared engine | Shared engine |
| Megatron / LLM | Real (95/97; 2 `internlm2.5` XFail) | Unit fn (`RerunDataIterator`) | Real (`DataCollatorForSupervisedDataset`) | Unit fn (`sft_llm.loss_func`, ChunkPipe) | Not tested |
| Megatron / VLM | Real (Hydra + `VLMModelConfig`) | Unit fn (`RerunDataIterator`) | Real (`Packer`, `get_mrope_index`) | Unit fn (`loss_func_internvl` XFail) | Not tested |
| Megatron / Diffusion | Real (`pretrain` phase) | N/A | N/A | Unit fn (`pretrain_wan`, `pretrain_qwen_image`) | Not tested |

## Interpreting scope

- `test_recipes.py` isolates sampler/stream ordering (`build_transforms_from_args=None`, `collator=list`) so every launcher's sampling contract is verified independently; real transforms and collators are tested in `test_preprocessing_vla.py` and `test_preprocessing_wam.py`.
- Cache/deferred-tail parity is verified specifically on the families that implement precomputed caches or deferred tails (`fastwam`, `vpp2`, `dreamzero`, `xvla`, `cosmos3`); GPU execution of deferred tails still requires GPU validation.
- The CPU suite does not replace full-model GPU loss parity, CUDA graph behavior, DeepSpeed ZeRO execution, Megatron multi-GPU step/optimizer checkpointing or GPU throughput. Use the [embodied regression framework](../../README.md) for full-model loss, precision and throughput regressions.

## Known failure boundaries

The finite sampler tests require [#454](https://github.com/baidu-baige/LoongForge/pull/454)
or equivalent restoration behavior. Do not mark those failures as expected.

Additional reproducible upstream regressions are locked with strict,
exception-specific `xfail` markers so unexpected passes or unrelated errors
fail the suite:

- **GR00T-N1.7 sharded stream second restart** (`test_second_stream_restart`)
- **Auxiliary loader RNG shift on resume** (`test_auxiliary_loader_resume_rng`)
- **Cold-import discovery order** (`test_cold_discovery`: GR00T-N1.7 import cycle and Cosmos3 registration)
- **Default dummy dataset schema gaps** (`test_dummy_input`: 11 of 13 Torch families)
- **InternLM 2.5 config `model_type` mismatch** (`test_megatron_schema`: `internlm2.5-8b`, `internlm2.5-20b`)
- **InternVL all-masked `inf * 0 -> NaN`** (`test_internvl_masked_loss`)

To inspect the raw failures, run:

```bash
python -m pytest tests/embodied/unit/training --runxfail -k 'second_stream_restart or auxiliary_loader_resume_rng or cold_discovery or dummy_input'
python -m pytest tests/llm_vlm/unit/training --runxfail -k 'internlm2.5 or internvl_masked_loss'
```

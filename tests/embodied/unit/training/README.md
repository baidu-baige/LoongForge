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
timestep contracts when `transformer_engine` and `megatron.energon` are present.
Review skips and expected failures before interpreting the totals. No pretrained
weights, real training data, simulator or remote logging service are needed.

## What the tests exercise

| Module | Scope |
| --- | --- |
| `tests/embodied/unit/training/test_discovery.py` | Validate all 20 registered Torch recipes against `configs/models`, lock down cold-import discovery defects in fresh subprocesses, and check `build_dummy_dataset` across all 13 embodied families. |
| `tests/embodied/unit/training/test_recipes.py` | Construct all registered Torch SFT trainers across discovered launch scripts via CLI parsing. Check two logical ranks, two restarts and epoch rollover across map, trajectory-sharded and episode-sharded inputs, plus lazy multi-worker DreamZero sampler restore. |
| `tests/embodied/unit/training/test_data_contracts.py` | Check transformed iterable stream cursors, worker-local RNG state dicts, multi-worker prefetching and partial final batches. |
| `tests/embodied/unit/training/test_preprocessing.py` | Exercise real transforms, collation and `.to("cpu")` transfer across all 13 embodied families with small in-memory tensors and local offline tokenizers/caches, including online vs cached FastWAM SGD parity, Cosmos3 eager vs deferred GPU-tail augmentation parity and GR00T-N1.7 multi-thread shard-prefetch replay determinism. |
| `tests/embodied/unit/training/test_lifecycle.py` | Drive public `trainer.train()`, hooks, frozen modules, off-interval final save, step zero, persistent worker shutdown, DCP/PT/safetensors cuts, async DCP, LoRA restore and custom trainers (`GR00T`, `VLDA`, `LingBot-VLA-v2`, `LingBot-VA`). |
| `tests/embodied/unit/training/test_optimizer.py` | Check first-match parameter groups, bias/norm and explicit decay exemptions, all 13 LR decay styles resumed across warmup, milestone and decay cuts with multi-group LRs, custom cosine plateau resume, `Muon` routing and `COATAdamW` ZeRO rejection. |
| `tests/embodied/unit/training/test_training_state.py` | Drive public `trainer.train()` for analytic SGD updates (`accumulation` 1/2/4), clipping, console/JSONL parity, log cadence, NaN/Inf/spike recovery, nonfinite backward grads and incomplete/weights-only checkpoint rejection. |
| `tests/embodied/unit/training/test_distributed.py` | Run production `wrap_model()` and `trainer.train()` on two Gloo processes across 12 modes: DDP, static DDP, ZeRO-1, mixed-dtype FP32-master ZeRO-1, FSDP2 (`dcp`/`safetensors`/`pt` and BF16 mixed-precision + FP32 master + activation checkpointing), TensorWise (`zero_optimizer/rank_{r}.pt` + `scheduler_rank{r}.pt`), async DCP commit barrier, and DDP/FSDP2 LoRA. |
| `tests/llm_vlm/unit/training/test_catalog.py` | Resolve all 117 registered models across Megatron and Torch engines and parse all additional YAML files under `configs/models/`. |
| `tests/llm_vlm/unit/training/test_megatron.py` | Resolve all 97 Megatron configs with custom OmegaConf resolvers, instantiate `TransformerConfig`/`VLMModelConfig`, verify `TRAINERS_BY_ENGINE[MEGATRON]` phase registration, and test LLM masked/ChunkPipe loss, InternVL masked loss, `RerunDataIterator`, `get_mrope_index`, and Wan / Qwen-Image diffusion timestep contracts. |
| `tests/llm_vlm/unit/training/test_packing.py` | Exercise left/right padding and ChunkPipe metadata in `DataCollatorForSupervisedDataset` and VLM sequential token/image packing in `Packer`. |

## Interpreting scope

- The recipe matrix checks input order with bounded synthetic sources, identity
  transforms and a list collator across every launcher parsed from
  `tests/embodied/config/scripts.yaml`, `examples/` and `cookbook/`. Shell
  scripts are never executed.
- The preprocessing tests use small CPU tensors, local offline WordLevel or
  SentencePiece tokenizers and minimal VLM/upstream seams where external
  checkpoints or optional packages are absent.
- The CPU suite does not establish full-model GPU loss parity, CUDA graph
  behavior, DeepSpeed ZeRO execution or GPU throughput. Use the
  [embodied regression framework](../../README.md) for full-model loss,
  precision and throughput regressions.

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

# Shared embodied training tests

Run from the repository root in a separate Torch training environment.

```bash
python -m pytest -q tests/embodied/unit/training -rs
python -m pytest -q tests/embodied/unit -rs
```

Use CPU PyTorch with Gloo, torchdata, pytest, and the normal trainer dependencies
including W&B, TensorBoard and safetensors. Recipe discovery imports the registered
data packages including LeRobot, Hydra, DreamZero and VPP2 dependencies. Check the
skip summary before reporting coverage. No weights, simulator, remote logging or
training dataset are required. Running these tests consumes CPU and memory. Keep
them separate from throughput benchmarks.

## Coverage

| File | What runs | What to compare |
| --- | --- | --- |
| `test_recipes.py` | Every Torch variant in the registry, its YAML, CLI argument parsing and registered SFT trainer. Use the real loader factory with synthetic samples, a list collator and two logical ranks. | Check rank partitioning and compare each batch after a restart in epoch 1 with a live reader through epoch 2. Trajectory schedules can repeat frames. |
| `test_data_contracts.py` | Map and iterable transforms, a stateful stream, two prefetched workers, and five samplers on a non-divisible dataset. | Compare variable-length features, stream cursor, worker augmentation values and partial tails. Restore twice on each logical rank and check order across epochs. |
| `test_training_state.py` | Shared SFT loop with a scalar policy and a masked sequence policy, real AdamW and SGD, JSONL and console output. | Check accumulation factors 1, 2 and 4 against independent SGD math. Check clipping, LR, logging cadence, consumed samples, nonfinite and spike counters, frozen weights and online versus cached losses. |
| `test_training_state.py` | Single-process DCP, safetensors and PT restarts mid-epoch, at the boundary and in the next epoch. Two Gloo processes exercise DDP and DCP. | Perturb RNGs before restoring. Compare each logged step, sample order, parameters, buffers, optimizer and scheduler state. Reject incomplete and weights-only resumes. Check DDP synchronization, per-rank gradients, a single global record, restored weights, next batch and rank-local random draws. |

## Scope and extension

- The recipe matrix exercises trainer construction and data iteration only. It
  uses small CLI batch sizes and zero workers. The launcher-specific sampler
  and strategy choices live in the recipe fixture. DreamZero needs trajectory
  metadata and a bounded synthetic schedule. Its configured sampler type is kept.
  No FSDP group is started by parsing a recipe.
- New Torch variants enter both recipe tests via the catalog. Model-specific
  sample keys and metadata belong in the recipe fixture. For a new sampling
  policy, check its membership rules separately from the continuation order.
  Add an entry in `_SAMPLERS` for low-level repeated restart coverage.
- The worker fixture explicitly saves its private RNG. A real dataset, transform,
  trainer or sampler with additional private state needs a dedicated continuation
  check. The spike tests check reporting and recovery, without assuming a whole
  optimizer step is skipped when a single micro-batch is rejected.
- Exact equality applies to these controlled CPU inputs. Keep model-specific
  loss keys, production preprocessing, full model forward/backward runs, GPU
  tolerances and performance checks in the [embodied regression framework](../../README.md).
  Align inputs, seeds, precision, parallelism and hardware before comparing
  per-step losses and steady-state timing. Megatron has a separate training path.

The order checks require the sampler restoration fixes in
[PR #454](https://github.com/baidu-baige/LoongForge/pull/454) or equivalent behavior.

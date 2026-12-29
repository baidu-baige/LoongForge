# Embodied FP8 master-weight parameters

This is the shared configuration contract for embodied FP8 training. FP8
support lives entirely in the framework; model source files need no FP8 code.

- **Targets and validation status** come from
  `loongforge/engines/torch/fp8/model_policy.py`. An
  `FP8ModelPolicy` entry records a family's validated target patterns and the
  strategies validated with `--fp8-param` (DDP: `pi05`, `fastwam`, `xvla`,
  `gr00t_n1_7`; FSDP2: `pi05`, `lingbot_va`, `dreamzero`, `cosmos3`). Without
  an entry, the model's own `default_fp8_targets()` is used, and without that,
  every eligible standard `nn.Linear`. Unvalidated primary-storage
  combinations log a warning instead of failing.
- **Token alignment** is handled by the converted Linear: TE FP8 GEMMs need a
  token count divisible by 16, so misaligned inputs are zero-padded and the
  output is cropped. The result equals the unpadded computation.
- **Checkpoint loading** routes every framework-written single-file checkpoint,
  including packed FP8 payload/scale pairs, through the verified generic
  loader. Model `load_pretrained` methods only read external release formats.

```bash
--dtype bfloat16 \
--fp8 --fp8-backend te --fp8-recipe blockwise --fp8-param \
--fp8-weight-master-dtype native \
--distributed-strategy ddp --no-zero-optimizer \
--cuda-graph-impl none --save-format safetensors
```

## Compute, storage, and aliases

- `--fp8` enables selected Linear conversion and FP8 compute.
- `--fp8` alone keeps high-precision weights and quantizes online for GEMMs.
  Add `--fp8-param` for primary FP8 storage, or `--no-fp8-param` to disable it.
  These boolean flags take no numeric value. The same flags apply to all eight
  model/strategy combinations above, independently of `--fp8-param-gather`.
- `--fp8-recipe` overrides the backend's legacy `--fp8-te-recipe` or
  `--fp8-torchao-recipe`. TE recipes are `blockwise`, `tensorwise`, `delayed`,
  and `mxfp8`; legacy `current` resolves to `tensorwise`.
- TorchAO supports **tensorwise online FP8 only**, never primary storage.
- TE primary storage currently requires blockwise scaling, DDP or FSDP2, no
  ZeRO, and safetensors checkpoints. Stock Muon and DMuon are rejected because their
  builders bypass shared master handling, even when argument validation is
  skipped. No unsafe feature-control environment-variable bypass is provided.
- `--fp8-te-format` overrides the TransformerEngine recipe's FP8 format.
  Omit it to keep the recipe default (E4M3 for blockwise).
- `--fp8-param-gather` and `--fp8-wgrad` are compatibility flags. They do not
  control embodied weight storage or gradient precision.

## Master precision and initialization

- `native`: resolve master dtype from **training `--dtype`**, not checkpoint
  dtype or the FP8 tensor's nominal dtype. BF16 training gets BF16 masters even
  when pretrained source values are FP32. Only trainable FP8 weights get masters;
  other parameters are stepped in place.
- `fp32`: retain the existing **all-trainable-parameter** FP32 master layout.
- Initialize TE Linear inside `fp8_model_init` with the same shared recipe used
  for autocast, then copy pretrained values. Preserve an exact pre-quantization
  source stash for master initialization and free it when consumed. TE's random
  construction-time initializer is not the pretrained source.
- Optimizers update masters, then quantize back into live FP8 weights. Initializing
  masters from dequantized FP8 discards source detail and can lose small updates.
- Optimizer state precision remains backend-owned. Stock Adam/AdamW moments
  follow parameter/master dtype; TE FusedAdam may retain FP32 moments.
- FP16 native stock Adam/AdamW rejects epsilon below the smallest FP16 subnormal;
  use `--adam-eps 1e-7` or FP32 masters.

## DDP initialization contract

Primary weights cannot participate in the usual DDP constructor parameter
broadcast because TE blockwise tensors do not support its views. Primary mode
automatically sets the public DDP `init_sync=False` option and warns when the
user requested initialization synchronization. PyTorch builds without this
option fail with an upgrade/online-FP8 recommendation; there is no process-global
monkeypatch. Online FP8 and non-FP8 DDP retain their configured initialization.

**All ranks must load identical parameters and buffers, in identical layouts,
before wrapping.** DDP will neither verify shapes nor synchronize initial state.
Randomly initialized trainable components require identical seeding on all ranks.
Runtime buffer broadcasting and communication-hook settings are not changed.

## Resume compatibility and GR00T

Old native checkpoints can contain FP32 masters. Loading the same master layout
under BF16 native training casts saved masters to BF16 and logs a
precision-migration warning: this is not a bitwise continuation of the previous
FP32 trajectory. Incompatible master counts/layouts are rejected. Changing
between native FP8-only and FP32 all-parameter layouts can require model-only
loading rather than optimizer resume.

GR00T primary runs use the shared eager master adapter. Primary CUDA graph
requests are blocked; online FP8 graph behavior remains unchanged. The shared
blockwise recipe policy applies to initialization, eager autocast, and GR00T
online graph recipe construction.

## Precision and throughput

The figure compares the 20-step action-loss trajectory and steady-state
throughput of BF16, online FP8, and full FP8 on pi05, under both DDP and FSDP2,
from the same pretrained initialization.

![Pi05 FP8 loss and throughput](../../assets/images/pi05_fp8_loss_throughput.png)

Each run used four GPUs, eight samples per GPU, and seed 42. Compare modes
within each strategy: DDP and FSDP2 used different learning-rate schedules.
Mean absolute per-step loss differences from BF16 were 0.532% for both FP8
modes under DDP, and 0.356% (online) and 0.429% (full) under FSDP2.
Mean throughput over steps 3-20 (BF16 / online / full) was 9.083 / 8.567 /
8.547 samples/s/GPU for DDP and 6.334 / 5.928 / 5.183 for FSDP2.
These short runs on a shared host measure training loss and throughput,
not downstream accuracy or dedicated-device performance.

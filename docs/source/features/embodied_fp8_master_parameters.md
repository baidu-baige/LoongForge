# Embodied FP8 master-weight parameters

This is the shared configuration contract for `pi05`, `fastwam`, `xvla`, and
`gr00t_n1_7`. Model-specific loaders, targets, and FP8 checkpoint integration
must be present before enabling primary storage. A model must explicitly declare
`supports_fp8_weight = True`; this declaration is not a substitute for validation.

```bash
--dtype bfloat16 \
--fp8 --fp8-backend te --fp8-recipe blockwise --fp8-param 1 \
--fp8-weight-master-dtype native \
--distributed-strategy ddp --no-zero-optimizer \
--cuda-graph-impl none --save-format safetensors
```

## Compute, storage, and aliases

- `--fp8` enables selected Linear conversion and FP8 compute.
- `--fp8-param 0` preserves high-precision weights and quantizes online inside
  GEMMs. `--fp8-param 1` enables primary FP8 weight storage. The canonical option
  overrides legacy `--fp8-weight`, including an explicit zero.
- `--fp8-recipe` overrides the backend's legacy `--fp8-te-recipe` or
  `--fp8-torchao-recipe`. TE recipes are `blockwise`, `tensorwise`, `delayed`,
  and `mxfp8`; legacy `current` resolves to `tensorwise`.
- TorchAO supports **tensorwise online FP8 only**, never primary storage.
- TE primary storage currently requires blockwise scaling, DDP, no ZeRO, and
  safetensors checkpoints. Stock Muon and DMuon are rejected because their
  builders bypass shared master handling, even when argument validation is
  skipped. No unsafe feature-control environment-variable bypass is provided.
- `--fp8-format`, `--fp8-param-gather`, and `--fp8-wgrad` are command-parity
  metadata/flags, not controls for embodied storage or gradient precision.
  Use the existing backend-specific recipe controls for compute policy.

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

## Validation handoff

CPU stand-in unit coverage checks aliases, unsupported combinations, unsafe
Muon bypass, source precision, master coverage, dtype migration warnings, DDP
constructor policy, GR00T graph guards, and checkpoint packing contracts.
Static migration checks do not establish numerical or performance equivalence.
Real eight-GPU, four-model/five-scene loss, gradient-norm, checkpoint-resume,
memory, and throughput validation must be completed separately after the loader
and checkpoint changes are integrated.

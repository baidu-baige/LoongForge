# composable/: rules for adding or changing a model

These rules cover everything under `loongforge/models/embodied/composable/`. Read
them together with the repository-root `AGENTS.md`. The Chinese version is
`README.zh-CN.md` in this directory; the two must say the same thing.

The goal: **a model is a spec.** A provider function assembles the model from
existing components, `modeling.py` declares a class with attributes only, and
every world-action model (WAM) runs through the one `WorldModel` core. When a
model needs something no component does yet, the new code goes into the layer
that owns it, as a generic component the spec can select. It never goes into
the model package as a custom `nn.Module` or as an overridden method.

## 1. Layers

| Layer | Package | Owns | Typical extension |
| --- | --- | --- | --- |
| L0 geometry | `geometry/` | `GeometrySpec`, `TokenLayout`, `Phase` labels | new geometry field, new label |
| L1 visibility | `visibility/` | atomic rules, `Visibility` algebra, masks | new atomic rule in `rules.py` |
| L2 streams | `streams/` | `StreamSpec`, `ConditionSpec`, engine, blocks, towers, batch sources, per-step layouts, fused kernels | new block in `blocks/`, new `BatchSource` in `sources.py`, new kernel in `kernels/` |
| L3 supervision | `losses/`, `diffusion/` | `LossSpec` and its parts; timesteps, schedules, noising, stepping | new `LossObjective` / `Reducer` / `TimestepDistribution` |
| L4 heads | `heads/` | `HeadSpec`, output heads, `HiddenStateRef` | new head class |
| config | `spec/` | `Spec` + `build`, provider registry, `WorldModelSpec`, `pairs`, `DeclaresBatchInputs` | nothing per model |
| assembly | `factory/` | `ArchModelBase`, `WorldModel`, families, model packages | one package per model |

## 2. Model package layout

```
factory/<model>/
├── __init__.py     imports spec (registers the provider), re-exports the public names
├── spec.py         @register_provider(MODEL_TYPE): returns a WorldModelSpec
├── config.py       ArchModelConfig subclass; provider_kwargs() picks the provider arguments
├── modeling.py     @register_model: the model class, class attributes only
├── transfer.py     checkpoint rename table (*_to_arch)
└── preprocess.py   optional: model-specific BatchSource / mask / check instances
```

Other files are allowed when they hold model-specific components that are
not `nn.Module`s. A component whose code names no model belongs in its layer
even when one model uses it (`streams/step_layout.py` takes its stream names
and phases from the spec).

## 3. Constraints

### C1. `modeling.py` holds class attributes only

The model class inherits the family base (plus `SplitCheckpointMixin` when it
warm-starts from split checkpoints). Its body is a docstring and assignments
from the table below. It has no `def`, no `@property`, no `lambda`, and no
override of `__init__`, `forward` or `encode_batch`.

A callable may be bound as an attribute value. `transfer`, the entries of
`spec_checks` and `batch_checks`, and `split_transfer` are such hooks. Their
code lives in `transfer.py` or `preprocess.py`, never in `modeling.py`.

| Attribute | Declared by | Meaning |
| --- | --- | --- |
| `config_cls` | `ArchModelBase` | the `ArchModelConfig` subclass from `config.py` |
| `transfer` | `ArchModelBase` | `staticmethod(<model>_to_arch)` |
| `checkpoint_loader` | `ArchModelBase` | `staticmethod` for joint checkpoints containing both the core and frozen towers |
| `sharding_plan` | `ArchModelBase` | callable boundaries for compilation and sharding, plus optimizer parameter groups |
| `core_options` | `ArchModelBase` | extend the family's options, e.g. `{**VideoStreamFamilyBase.core_options, "engine_options": {...}}`; never replace `engine_cls` |
| `engine_option_fields` | `ArchModelBase` | `engine option -> config field` |
| `tower_sources` | `ArchModelBase` | extend the family's towers by name |
| `tower_dtypes` | `ArchModelBase` | `tower name -> dtype` to pin |
| `tower_config_fields` | `ArchModelBase` | `tower name -> {constructor kwarg -> config field}` |
| `frozen_streams`, `active_streams` | `ArchModelBase` | streams to freeze or train |
| `spec_checks` | `ArchModelBase` | `fn(spec)`, run before the core is built |
| `batch_checks` | `ArchModelBase` | `fn(batch)`, run at the end of `encode_batch` |
| `metric_aliases`, `zero_metrics` | `ArchModelBase` | metric renames and constant-zero metrics |
| `split_sources`, `split_transfer`, `preserved_module_paths` | `SplitCheckpointMixin` | split warm start |

A new attribute is added to `ArchModelBase` or to the family base, with a
default that means "nothing", and is documented there. It is never introduced
in a model class.

### C2. No `nn.Module` in a model package

`factory/<model>/` defines no `nn.Module` subclass and no wrapper around one.
Networks come from L2 blocks (`streams/blocks/`) and L4 heads (`heads/`) and
are selected with `Spec(cls, params)` in `spec.py`. If an existing class
cannot express the model, generalize it in its owning layer behind a
constructor parameter (`WanVideoStream` takes `patch_embed`, `rope_fn`,
`norm_cls`, `packed`, ...), then pass that parameter from the spec. Changing a
block must leave the `nn.Module` attribute names alone (INV-3).

### C3. Every WAM uses `VideoStreamFamilyBase` and `WorldModel`

A WAM model class inherits `VideoStreamFamilyBase`. That class is the WAM
shell: it binds `core_cls = WorldModel` and the joint-attention engine. A
model does not rebind `core_cls`, does not add a shell class between itself
and the family base, and does not build its core outside
`WorldModel.from_spec`. A topology the family cannot run needs a new family
under `factory/families/`; that is a design change to agree on first, not
part of adding a model.

### C4. Every sub-function is a spec entry

Each behavior a model varies is a field of a spec dataclass that takes a
component. Look the need up in this table before writing code.

| Need | Spec field | Existing components |
| --- | --- | --- |
| stream network | `StreamSpec.impl = Spec(...)` | `WanVideoStream`, `ActionStream`, `WanDiTStream`, `PairedVideoTextStream`, `ChunkedActionStream` |
| attention topology | `AttentionGroup(streams, routes, shared_trunk)` | `JointAttentionEngine` (family) |
| how a stream reads the batch | `StreamSpec.source` | `SampleTensor`, `ActionChunk`, `VideoLatents` |
| how a condition reads the batch | `ConditionSpec.source` | `SampleCondition`, `LatentClips`, `ImageFeatures` |
| which pixel frames a source encodes | `LatentClips.frames`, `ImageFeatures.frames` (`FrameSelector`) | `FirstFrame`, `vpp2.Vpp2ConditionFrames` |
| frozen encoder | `StreamSpec.source_encoder`, `ConditionSpec.source_encoder` / `source_encoder_stream` / `source_cache` | `build_wan_vae`, `build_wan_clip`, `QwenTextEncoder`, `SourceCache`, `CachedSourceRows` |
| condition injection | `ConditionSpec(kind, encoder, value_mask, token_capacity, ...)` | `InjectionKind.{CROSS_ATTENTION, ADD_TO_MODULATION, CONCAT_TOKENS, CHANNEL_CONCAT, APPEND_TO_SLOT}`, `FeaturePadMask` |
| structural visibility | `WorldModelSpec.visibility` | rules `same_stream`, `stream_edge`, `label_edge`, `frame_causal`, `chunk_causal`, `same_sample`, `noise_gate`, ... combined with `&`, `\|`, `~` |
| per-sample padding masks | `WorldModelSpec.attention_masks`, `ConditionSpec.mask_key` | `AttentionMaskBuilder` implementations |
| token labels, layout, per-step layout | `token_labels`, `layout_transform`, `step_layout` | `streams.step_layout.ChunkWindowLayout` |
| fused kernel (C9) | block parameters `qk_norm_cls`, `rope_apply_fn`; `WorldModelSpec.flex_kernel` | `streams.kernels.{te_rms_norm, triton_rope_pair, block64_flex, tiled_block64_flex}` |
| timesteps | `DiffusionSpec.timesteps -> TimestepSampler(distribution, broadcast, rng)` | `UniformShift`, `LogitNormal`, `BetaDist`, `Constant`, `ShiftedGrid` |
| noise schedule, per-stream noising | `DiffusionSpec.schedule`, `stream_noising` | `RectifiedFlow`, `ConstantSigma`, `StreamNoising`, `ConditionCopy` |
| coordinated noise draws | `DiffusionSpec.joint_noising` (`JointNoising`) | return a `JointNoisingResult` with the runtime, mask batch and clean streams. Pass per-step tensors through `ConditionBus.extras` |
| staged supervision | `WorldModelSpec.staged_loss` (`StagedLoss`) | `wall_wm_2_0_vap.noising.PairedStagedLoss` calls `LossSpec.reduce` for each stage |
| inference stepping | `DiffusionSpec.solver`, `sampling_gate` | `EulerSampler`, `UniformSteps` |
| output head | `HeadSpec(impl=Spec(...), source=HiddenStateRef(...))` | `LinearHead`, `NormLinearHead`, `AdaLNLinearHead`, `PatchFlowHead`, `IdentityHead` |
| loss | `LossSpec(objective, reducer, weight_of, gate, loss_mask, target_fn, ramp)` | `MeanSquaredError`, `TokenMeanSquaredError`, `CosineDistance`, `SampleMean`, `MaskedMean`, `WeightedSampleMaskedMean`, `FrameMean`, `PooledMaskedMean`, `Bsmntw`, `GridWeight`, `TimestepThresholdGate`, `BatchGate`, `FrameDeltaTarget`, `WeightRamp` |
| loss mask per stream | `WorldModelSpec.loss_masks` | `LossMaskSpec`, `VideoLossMask` |
| extra batch keys a component reads | the component implements `DeclaresBatchInputs` | the shell forwards every declared key |
| invariants across the spec or the batch | `spec_checks`, `batch_checks` (C1) | `vpp2.validate_vpp2_action_spec`, `vpp2.REQUIRE_CONTEXT_MASK` |

When no component fits, add one to the owning layer:

- It is a frozen dataclass (or a plain function for a check). It holds no
  parameters and no tensors. Trainable parameters live in the core; frozen
  towers live in the shell.
- It implements the layer's protocol (`BatchSource`, `LossObjective`,
  `Reducer`, `TimestepDistribution`, `NoiseSchedule`, `Sampler`,
  `AttentionMaskBuilder`, ...). If it reads batch keys the spec does not
  already declare, it implements `DeclaresBatchInputs`.
- A component only one model uses goes into that model's `preprocess.py`
  (VPP2's `Vpp2VideoLatents`, InternW0-Delta's `VIDEO_SOURCE`). Move it into
  the layer once a second model needs it.
- A `BatchSource` that cannot run without its frozen tower returns `True`
  from `requires_tower`, so `build_towers` fails at construction instead of
  at the first batch.

### C5. Dependencies point down

- At runtime `geometry` imports no other layer, `visibility` imports only
  `geometry`, and `streams` imports only those two. `losses`, `diffusion`
  and `heads` may import all three. `diffusion` may import `losses`;
  `losses` never imports `diffusion` at runtime.
- Layer packages may import the mechanism modules of `spec/` (`core`,
  `pairs`, `batch_inputs`). They import `spec.world` only under
  `TYPE_CHECKING`, and they never import `factory/`.
- A model package imports layers, `spec/` and its own family. It never
  imports another model package. Code two models share moves down into a
  layer or into the family.

### C6. Shared code holds no model names

Code under the layer packages, `spec/`, `factory/base.py`,
`factory/world_model.py` and `factory/families/` does not branch on a stream,
condition or tower name, or on `model_type`. Names reach that code from the
spec or from a class-attribute declaration. The family's `tower_sources`
table and the family spec builder (`video_stream_specs.py`) are such
declarations. A component field may default to a sample key
(`VideoLatents.key = "video"`) because the spec can override it.

### C7. YAML carries scalars; the provider picks components

- The model is selected by `--model-name`; the registry key is the
  provider's `MODEL_TYPE` (`<model>_composable` when the public name also
  has a legacy implementation). A composable model reuses the legacy
  public name: `--config-file` with a directory named `composable` in its
  path selects the composable implementation, and any other path, or no
  `--config-file`, selects the legacy one.
- YAML holds the `ArchModelConfig` sections (`geometry`, `streams`,
  `diffusion`, `heads`, `attention_backend`, `attention_block_size`) and the
  model config's own scalar fields. It holds no class paths and no component
  choices.
- When users must choose between components, the provider takes a scalar
  argument and maps it to a component. `config.py`'s `provider_kwargs()`
  forwards that field. Example: VPP2's `action_only_first_frame_fast_path`
  selects `Vpp2VideoLatents(fast_path=...)`.
- Runtime and checkpoint fields stay out of `provider_kwargs()`.

### C8. Every model proves it matches its reference

- `transfer.py` maps the reference checkpoint onto the composable state dict
  through `remap_state_dict`, using the family rules in
  `families/video_stream_transfer.py` plus the model's own rules.
- Tests under `tests/embodied/unit/`: a strict weight load with zero missing
  and zero unexpected keys, a numerical parity test against the reference
  implementation (per layer and per head where possible), and a mask parity
  test when the model has its own visibility.
- No change renames an `nn.Module` attribute (INV-3); the strict-load test
  is the gate.

### C9. Fused kernels are components the spec passes in

- A fused kernel is a callable in `streams/kernels/` with the signature of
  the portable code it replaces. A block takes it as a constructor parameter
  (`qk_norm_cls`, `rope_apply_fn`) whose default is the portable
  implementation. The FlexAttention kernel is the spec field
  `WorldModelSpec.flex_kernel`, which `WorldModel.from_spec` hands to the
  engine; it is not set through `core_options["engine_options"]`.
- `forward` never picks a kernel by reading a config flag, an environment
  variable or an import probe. When users choose between the fused and the
  portable kernel, the provider maps a scalar to the components (C7;
  LingBot-VA's `fused_kernels` selects all three).
- An `attention_backend` override away from `"flex"` drops `flex_kernel`,
  as it drops `attention_block_size`.
- Triton, Transformer Engine and other optional packages are imported on the
  first call, so building a spec needs none of them.
- A kernel copied from another package records its source in the module
  docstring, and `tests/embodied/unit/test_composable_kernels.py` compares
  the copy with the original.

## 4. Adding a WAM: checklist

1. Write down how the model maps onto the family: streams and their widths,
   attention groups and shared trunks, conditions and their injection kinds,
   heads, losses, timestep sampling, and where each batch input comes from.
   Mark every item no existing component covers.
2. For each marked item, add a generic component to its owning layer (C4),
   with unit tests in that layer's `test_composable_*.py`.
3. Create `factory/<model>/` (section 2). Start `spec.py` from
   `_video_action_streams(...)` in `families/video_stream_specs.py`, then
   `dataclasses.replace` the fields that differ (`impl`, `source`,
   `source_encoder`, `raw_ndim`, ...).
4. Write `modeling.py` with the attributes from C1 only.
5. Add the YAML under `configs/models/<model>/composable/`, bind the model's
   existing public name to both its legacy YAML and this one with a
   `ComposableTorchBinding` under the original family key in
   `loongforge/models/catalog.py` (`model_family` = the provider's
   `MODEL_TYPE`, `<model>_composable` only when the name also has a legacy
   implementation), and add the import line in `factory/__init__.py`. Document
   how to launch the composable model in the existing
   `examples/<model>/finetuning/` script when it can reuse it behind a
   `CONFIG_FILE` branch; otherwise keep the scripts under
   `finetuning/composable/` and point at them from the original script.
6. Write `transfer.py` and the parity tests (C8).
7. Run the checks in section 6.

## 5. Models the family does not cover yet

- **Single-stream WAM** (video and action tokens in one stream). The shell
  loops over `spec.streams` and does not assume two of them, and
  `AttentionGroup(shared_trunk=...)` already runs two streams through one
  set of blocks (LingBot-VA). The four shipped models all have two
  streams, so a truly single-stream spec needs its own shell test first.
- **VLM inside the core** (pi05 style, "VLM-as-a-stream" in
  `factory/base.py`). The VLM's weights live in `core.blocks`, and the shell
  produces image and text tokens instead of latents. This is a new family,
  agreed as a design change before any model package is written.
- **Frozen VLM outside the core** ("VLM-as-a-tower"). One more
  `tower_sources` entry plus a condition `source_encoder`; no new concept.

## 6. Checks before you finish

Run from the LoongForge root:

```bash
PYTHONPATH=. python -m pytest $(ls tests/embodied/unit/test_composable_*.py) \
    tests/embodied/unit/test_vpp2_action_*.py tests/embodied/unit/test_internw0_delta_*.py -q
ruff check <changed .py files>
PYTHONPATH=. python tools/embodied/code_checks.py loongforge/models/embodied/composable
python3 .github/scripts/sensitive_scan.py --paths <changed files>
```

`code_checks.py` enforces the comment language, unused imports, the line
style, the reflection ban (`getattr`/`setattr` and friends outside its
allowlist), C1 (`model_attributes`: the whitelist is `MODEL_ATTRIBUTES`)
and C2 (`model_modules`). `test_composable_style.py` and
`test_composable_probe.py` turn those rules into failing tests.
`test_composable_style.py` also imports every model package and fails on any
`nn.Module` it defines other than the model class in `modeling.py`, which
catches a subclass of a composable block the source rule cannot see. A new C1 attribute goes into `MODEL_ATTRIBUTES` together with
its declaration on the base; a test checks that every listed name is
declared on `ArchModelBase` or `SplitCheckpointMixin`.

# PanPipe Boundary Solver

[中文文档](README.zh-CN.md)

PanPipe Boundary Solver computes non-uniform sequence chunk boundaries — that is, how the sequence is split into chunks and how long each chunk is — from the static configuration available before training (model architecture, parallelism, and chunk count), balancing the steady-state 1F1B time slots of all devices. The solver is decoupled from training execution: it does not start training, probe GPUs, or rely on runtime throughput. It runs offline, based solely on the static configuration and the cost model.

## Quick Start

It is recommended to create an isolated environment in this directory:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
panpipe-boundary examples/deepseek_v3_pp8_n8.yaml
```

You can also run it directly from source:

```bash
PYTHONPATH=. python3 -m panpipe_solver examples/deepseek_v3_pp8_n8.yaml
```

The CLI prints a solver summary and the chunk boundaries:

```text
solver=grid_threshold objective=<objective value> bottleneck=<bottleneck device group> forward_max=<peak F> backward_max=<peak B>
boundaries=<comma-separated boundary sequence>
```

Detailed results are written to `artifacts.output_path`; when `coefficient_snapshot_path` is configured, a snapshot of the parsed stage coefficients is also written. The following configurations are provided in `examples/`:

- `deepseek_v3_pp8_n8.yaml` — MLA + Dense Core, no Indexer, VPP=2, with the partitioning described by a layout string.
- `glm5_2_pp8_n8.yaml` — MLA + Sparse Top-k Core + Indexer, VPP=1, with the partitioning described by explicit decoder boundaries.
- `deepseek_v4_flash_tp8pp4_n8_1m.yaml` — Sparse CSA / HCA + SWA, with the layer types derived from `csa_compress_ratios`.
- `qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml` — Hybrid Linear + Dense (Gated DeltaNet + Gated Attention, 3:1).
- `kimi_k3_tp8pp8_n8_512k.yaml` — Hybrid Linear + Dense (KDA + Gated MLA, 69 + 24 layers, latent MoE).
- `glm5_3_flash_tp8pp5_n8_1m.yaml` — Hybrid Linear + Sparse (KDA + KPool-DSA, 34 + 11 layers, mHC).

## Input Example and Key Parameters

The input is a YAML file following the `panpipe-boundary-input/v1` contract. The sections below use `examples/deepseek_v3_pp8_n8.yaml` as the running example.

| Top-level field | Purpose |
|---|---|
| `schema_version` | Fixed to `panpipe-boundary-input/v1` |
| `model` | Model identity and static overrides (a loader is required when using `static_graph`) |
| `architecture` | Attention capability combination: `projection` / `core` / `indexer` |
| `training` | Phase, sequence length, precision, activation recomputation |
| `parallel` | TP/PP/EP/…, VPP, and decoder boundaries or layout |
| `execution_semantics` | DSA backend and top-k padding semantics |
| `workload_model` | Objective unit, coefficient source, included modules, routing priors |
| `chunking` | Chunk count, boundary alignment, length bounds |
| `solver` | Algorithm and numerical tolerances |
| `artifacts` | Output paths |

All relative paths are resolved relative to the directory containing the input YAML.

### `model` — Model Identity and Static Overrides

```yaml
model:
  loader: loongforge
  config_path: ../../../configs/models/deepseek3/deepseek_v3.yaml
  expected: { family: deepseek, num_decoder_layers: 61, hidden_size: 7168 }
  runtime_overrides:
    moe_router_topk: 8
    padded_vocab: { make_vocab_size_divisible_by: 128 }
    tensor_parallel_for_vocab: 8
```

- `loader`: the model configuration adapter. Only `loongforge` is currently available; `expected` validates identity information such as model family, layer count, and hidden size, preventing the wrong model from being read.
- `runtime_overrides`: static overrides that are known before training but may not be present in the model YAML (for example, `moe_router_topk`).
- The coefficient source is configured under `workload_model.accounting`: `static_graph` derives coefficients from the model structure (requiring the loader/paths above); `predeclared` reads per-stage coefficients directly, **without needing the model files**, which suits experiment reproduction or integrating other model parsers.

### `architecture` — Attention Structure (Decoupled from Model Family)

```yaml
architecture:
  attention:
    projection: mla       # mha / gqa / mla / shared_kv_mqa / gated_deltanet / kda
    core: dense           # dense / sparse_topk / csa / hca / swa / linear_recurrent
    indexer: none         # none / dsa_indexer / csa_indexer
```

The three dimensions are declared independently, and the same model family can combine different attention structures. DeepSeek-V3 uses `mla + dense + none`; GLM-5.2 uses `mla + sparse_topk + dsa_indexer`.

**Mixed layer types.** When different layers use different attention, use `layer_types` (label → one attention declaration) instead of `attention`:

```yaml
# Example: Qwen3.6-35B-A3B, Gated DeltaNet + Gated Attention (3:1, derived from full_attention_interval)
architecture:
  layer_types:
    linear: { projection: gated_deltanet, core: linear_recurrent, indexer: none }
    full:   { projection: gqa, core: dense, indexer: none, output_gate: true }
  # Optional: explicit per-layer labels (length = num_layers), takes precedence over adapter inference
  # layer_pattern: [linear, linear, linear, full, ...]
  # Optional: MTP block layer type; defaults to adapter inference, otherwise follows the last layer
  # mtp_layer_type: full
```

```yaml
# Example: Kimi K3, KDA + Gated MLA (69 + 24 layers, derived from kimi_kda_layers)
architecture:
  layer_types:
    linear: { projection: kda, core: linear_recurrent, indexer: none }   # full-rank output gate
    full:   { projection: mla, core: dense, indexer: none, output_gate: true }
```

```yaml
# Example: GLM-5.3-Flash, KDA + KPool-DSA (34 + 11 layers, derived from glm5_next rule i % 4 == 3)
architecture:
  layer_types:
    linear: { projection: kda, core: linear_recurrent, indexer: none, gate_rank: 128 }  # low-rank output gate
    dsa:    { projection: mla, core: sparse_topk, indexer: dsa_indexer }  # K-pool reads index_kpool: 4
  mtp_layer_type: dsa
```

```yaml
# Example: DeepSeek-V4-Flash, SWA / CSA / HCA (2 + 21 + 20 layers, derived from csa_compress_ratios; MTP block is swa)
architecture:
  layer_types:
    swa: { projection: shared_kv_mqa, core: swa, indexer: none }
    csa: { projection: shared_kv_mqa, core: csa, indexer: csa_indexer, compress_ratio: 4 }
    hca: { projection: shared_kv_mqa, core: hca, indexer: none, compress_ratio: 128 }
```

Complete inputs can be found in `examples/qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml`, `examples/kimi_k3_tp8pp8_n8_512k.yaml`, `examples/glm5_3_flash_tp8pp5_n8_1m.yaml`, and `examples/deepseek_v4_flash_tp8pp4_n8_1m.yaml`.

- Per-layer labels are derived by the adapter from the model configuration: V4's `csa_compress_ratios` (0→`swa`, 4→`csa`, others→`hca`), K3's `kimi_kda_layers`, Qwen's `full_attention_interval`, HF-style `layer_types` lists, and `glm5_next`'s `i % 4 == 3` → `dsa`. If multiple layer types are derived but the input only provides `attention`, an error is raised.
- Each label can carry options: `compress_ratio` (CSA/HCA compression ratio, must match `csa_compress_ratios` layer by layer), `compress_overlap`, `output_gate` (an extra `H→heads·v` projection), `gate_rank` (KDA low-rank output gate), `key_pool` (DSA Indexer K-pool, defaults to reading `index_kpool`). Other keys raise an error.
- The chunk size of linear recurrent cores is read from `execution_semantics.linear_attention.chunk_size` (default 64).
- The solver is unchanged: each layer takes coefficients by its type, then accumulates them into the stage's `linear` / `pair`.

### `parallel` — Parallelism and Pipeline Partitioning

```yaml
parallel:
  tensor_parallel: 8
  pipeline_parallel: 8
  virtual_pipeline_parallel: 2
  expert_parallel: 8
  pipeline_partition:
    mode: layout
    layout: "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
```

`pipeline_partition` describes `PP × VPP` virtual stages and has three `mode`s: `layout`, `explicit` (default), and `uniform`. As long as a `layout` string is present, parsing follows layout regardless of `mode`.

All formats share one virtual-stage numbering scheme: flat index `i` maps to `pp_rank = i % PP`, `vpp_rank = i // PP` (vpp-rank is the outer loop, pp-rank the inner loop). When VPP=1, `i` is the stage index.

**Format 1: `mode: layout` (expresses uneven partitioning and module placement)**

```yaml
pipeline_partition:
  mode: layout
  layout: "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
```

- Megatron `--pipeline-model-parallel-layout` syntax. `|` separates virtual stages, `E`=embedding, `t`=one decoder layer, `m`=MTP, `L`=output logits; `(group)*N` repeats the group N times.
- The number of stages must equal `PP*VPP`, and the total number of `t` must equal `num_decoder_layers`.
- Where embedding / logits / MTP are placed is decided by the `E`/`L`/`m` in the string; `module_placement` does not apply in this case.
- It can also be written directly as `parallel.pipeline_model_parallel_layout` instead of under `pipeline_partition`, with the same effect.

**Format 2: `mode: explicit` (explicit decoder layer boundaries)**

```yaml
# Example: GLM-5.2, PP=8, VPP=1, 78 layers
pipeline_partition:
  mode: explicit
  decoder_layer_boundaries: [0, 10, 18, 26, 34, 46, 58, 70, 78]
  module_placement:
    embedding_stage: 0
    output_logits_stage: 7
    mtp_stage: 7
```

- `decoder_layer_boundaries` must have length `PP*VPP+1`, start at 0, end at `num_decoder_layers`, and be strictly increasing. The `i`-th segment `[b_i, b_{i+1})` is the decoder layer range of the `i`-th virtual stage.
- With VPP>1, boundaries are also written in flat-index order. For example, with PP=4, VPP=2, and 16 layers, `[0, 2, 4, 6, 8, 10, 12, 14, 16]` means pp_rank 0 takes `[0,2)` and `[8,10)`, and pp_rank 3 takes `[6,8)` and `[14,16)`. Supplying only `PP+1` boundaries raises an error.
- `module_placement` takes flat virtual-stage indices in `[0, PP*VPP)`. When omitted, `embedding_stage` defaults to 0, and `output_logits_stage` and `mtp_stage` default to the last virtual stage `PP*VPP-1`. The whole block is optional.
- All MTP layers (`mtp_num_layers`, read from the model configuration) are placed as a block on `mtp_stage` and cannot be split across stages.

**Format 3: `mode: uniform` (uniform partitioning)**

```yaml
pipeline_partition:
  mode: uniform
  module_placement: { embedding_stage: 0, output_logits_stage: 7, mtp_stage: 7 }
```

- Partitions evenly by `num_decoder_layers / (PP*VPP)`; the layer count must be divisible, otherwise an error is raised. DeepSeek-V3's 61 layers are not divisible, so only `layout` or `explicit` can be used.
- `module_placement` rules are the same as in `explicit`.

**Checks performed by all three formats**

- Boundaries run from 0 to `num_decoder_layers` and are strictly increasing (each stage has at least one layer).
- Models with an Indexer (`dsa_indexer_topk_freq > 1`, such as GLM-5.2) must satisfy the IndexShare constraint: the starting layer of each stage must own an Indexer, otherwise `violates IndexShare` is reported. In the GLM-5.2 example above, 10, 18, 26… are chosen according to this constraint.
- With `coefficient_source: predeclared`, the above logic does not run and `pipeline_partition` may be omitted; if written, it must be `mode: explicit` with boundary length `PP+1`, serving as metadata only.

The objective groups by physical device: virtual stages sharing a `pp_rank` share one device and one time slot. `max F` and `max B` are taken within each device, then the maximum across devices.

### `training` — Sequence Length and Activation Recomputation

```yaml
training:
  phase: pretrain
  sequence_length: 1048576
  keep_activations_chunks: 0
```

**`keep_activations_chunks: R`** declares the PanPipe activation recomputation strategy: the last `R` chunks keep their activations, and the first `chunk_count - R` chunks re-run one forward pass during backward.

| Value | Policy |
|---|---|
| Omitted or equal to `chunk_count` | All chunks keep their activations |
| `0` | All chunks are recomputed during the backward pass |
| `0 < R < chunk_count` | The last `R` chunks keep their activations; the rest are recomputed |

The backward cost of a recomputed chunk is `B + F` (the re-run forward counts into the backward slot).

### `workload_model` — Objective and Cost Sources

```yaml
workload_model:
  objective_unit: flops
  objective: forward_backward_minimax
  accounting:
    coefficient_source: static_graph
    per_chunk_fixed_cost: { mode: zero }
    include_output_logits: true
    include_mtp: true
  moe_routing:
    systematic_skew: { mode: uniform }
    sampling_fluctuation: { mode: disabled }
  analytic_efficiency_priors: { gemm: 1.0, indexer: 1.0, sparse_attention: 1.0 }
```

- `objective_unit`: `flops` (theoretical FLOPs, all efficiency ratios 1) or `equivalent_flops` (converted using `analytic_efficiency_priors`).
- `objective`: fixed to `forward_backward_minimax`, i.e. the maximum over devices of `max F + max B`.
- **`moe_routing`** models MoE routing imbalance with two sub-options:
  - `systematic_skew`: deterministic skew caused by non-uniform routing probabilities; proportional to `s_i`, conserved, and does not affect the chunking shape. Currently only `uniform` is supported (= fully balanced, no amplification).
  - `sampling_fluctuation`: with balanced probabilities but finite samples, the peak EP rank randomly receives `c_G√(k·s_i)` extra tokens; this is the only `√s` term entering `Δ_p`. `disabled` turns it off; `gaussian_expected_max` / `analytical_multinomial_bound` generate `Δ_p` from analytic priors (the latter requires `confidence`). This term can only be non-zero when `expert_parallel > 1`.

### `chunking` — Chunk Count and Length Constraints

```yaml
chunking:
  chunk_count: { mode: fixed, value: 16 }
  constraints:
    alignment: 128
    min_chunk_tokens: { mode: derive_grouped_gemm, tile_size: 128, fallback: 4096 }
    max_chunk_tokens: { mode: disabled }
```

- `chunk_count`: v1 only supports `fixed`.
- `alignment`: all boundaries are aligned to 128 tokens.
- **`min_chunk_tokens`**: `derive_grouped_gemm` derives `ceil(num_experts × tile_size / moe_router_topk)` (the M dimension of GroupedGEMM must not fall below the tile, otherwise compute utilization drops), then takes the larger of it and `fallback`; `mode: explicit` can also be used to give a value directly.
- **`max_chunk_tokens`: the maximum length of each chunk** (in tokens — not the chunk count, and not the total length of all chunks). `mode: disabled` defaults to the full `training.sequence_length`, so by default there is no extra length limit. To enable a limit, switch to `mode: explicit` and fill in `value`:

  ```yaml
  training:
    sequence_length: 1048576
  chunking:
    chunk_count: { mode: fixed, value: 8 }
    constraints:
      alignment: 128
      max_chunk_tokens: { mode: explicit, value: 200000 }
  ```

  The solver still has to split the 1,048,576 tokens into 8 chunks, but each chunk may not exceed 200,000 tokens; it does **not** require every chunk to equal 200,000, and it does not guarantee that the found chunks will hit the limit. If no feasible partition satisfies the limit, an error is raised rather than silently ignoring it. Because boundaries are aligned to `alignment`, the effective maximum length is `value` rounded down to a multiple of the alignment (199,936 in this example). Before setting the limit, confirm that the total sequence length can be covered by the given number of chunks: each chunk must be at least the minimum length and at most the maximum length, considering alignment. For example, with 8 chunks and a 200,000 limit, `8 × 199,936` is enough to cover 1,048,576.

  Keep `mode: disabled` if no maximum limit is wanted; to limit, the minimal configuration is `max_chunk_tokens: { mode: explicit, value: <per-chunk limit> }`. `min_chunk_tokens` and the maximum jointly constrain each chunk's length.

### `solver` / `artifacts`

```yaml
solver:
  algorithm: auto
artifacts:
  output_path: ../outputs/deepseek_v3_pp8_n8_boundaries.yaml
  coefficient_snapshot_path: ../outputs/deepseek_v3_pp8_n8_coefficients.yaml
  include_solver_certificate: true
```

`algorithm: auto` uses `grid_threshold` by default; `minimax_dp` is for exact cross-checking on small problems. In most cases, keep the defaults.

## Cost Model and Objective

Each pipeline stage is represented by `StageCost(fixed, linear, pair, routing, forward_fixed, forward_linear, forward_pair, forward_routing, length_square, forward_length_square)`. `fixed/linear/pair/routing/length_square` are the forward+backward totals; `forward_*` is the forward portion, and backward is the difference. On interval `[x,y]` the cost takes the uniform form:

```text
C_p(x,y) = O_p + Phi_p(y) - Phi_p(x) + Q_p (y-x)^2 + Delta_p * sqrt(y-x)
Phi_p(z) = (A_p + B_p/2) z + B_p z^2/2
```

Here `linear`→`A` (per token), `pair`→`B` (per causal (q,k) pair), `routing`→`Δ` (per `√s`), `length_square`→`Q` (the `s²` term of the Indexer bottleneck rank inside a TP group; `Q_p = (1-1/TP)/2 × Indexer pair coefficient`, forward only). Total coefficients give `T_p`, forward coefficients give `F_p`, and the difference gives `B_p`.

The problem is:

```text
minimize  max_g ( max_{i, p∈g} F_p(b_i, b_{i+1}) + max_{i, p∈g} B_p(b_i, b_{i+1}) )
```

`g` is a physical device (same `pp_rank`). In steady-state 1F1B, one time slot runs the forward of one chunk and the backward of another chunk on the same device, so the device `g`'s slot upper bound is `F_g* + B_g*` (its own F peak + B peak); peaks of different devices do not land in the same slot, hence take max within each device and then max across devices.

Coefficient derivation, forward/backward split, the source of `Q_p`, and formulas for the attention/MoE terms are in the design document `panpipe_dsa_moe_workload_model.md` (§5, §7, §8).

## Directory Responsibilities

- `panpipe_solver/config.py` — loads `panpipe-boundary-input/v1`, checks required top-level fields.
- `panpipe_solver/adapters/` — framework config → canonical fields. LoongForge and inline adapters exist; new frameworks can be registered; `layer_types.py` derives per-layer attention types from model config.
- `panpipe_solver/providers/attention.py` — combines formulas along the projection/core/Indexer dimensions.
- `panpipe_solver/coefficients.py` — attention provider + FFN + MoE (incl. latent MoE) + mHC + routing terms → one coefficient set per layer type.
- `panpipe_solver/builder.py` — PP/VPP stage layering, IndexShare ownership, module placement, chunk constraints → `WorkloadProblem`.
- `panpipe_solver/layout.py` — parses Megatron layout strings into virtual stages.
- `panpipe_solver/domain.py` — framework-agnostic stage, constraint, problem, and result objects.
- `panpipe_solver/solvers/` — closed-form, continuous-threshold, integer-grid-threshold, and DP solvers.
- `panpipe_solver/registry.py` — solver registration and `auto` selection.
- `panpipe_solver/verification.py` — does not trust solver caches; recomputes the objective and constraints per edge and per stage.
- `panpipe_solver/serialization.py` — writes boundary YAML and coefficient snapshots.
- `tests/` — coefficient, algorithm-equivalence, invalid-constraint, and output-contract tests.

## Output and Certificate

The boundary output contains:

- `boundaries` and `chunk_lengths`;
- the objective block (`panpipe-boundary-output/v2`): `value`, bottleneck device group `bottleneck_group`, `forward_max`/`backward_max` (`value = forward_max + backward_max`), each group's `slot = F+B` and whether it participates in the search;
- solver name and exactness declaration on the configured domain (`exact_on_configured_domain`);
- `grid_threshold` algorithm extras: lower bound, gap, branch-node count, per-group individual optimal lower bounds;
- `pipeline` block: PP/VPP/layout and each (virtual) stage's `pp_rank`/`vpp_rank`/`decoder_range`/module placement;
- per-chunk `forward`/`backward` blocks with per-stage costs, bottleneck values, `tight`, and whether recomputed; with VPP enabled, device-aggregated `device_costs`;
- total length, alignment, length limits, and objective-residual recomputation.

`exact_on_configured_domain` holds only for the per-device `max F + max B` problem of the current configuration and the solver's declared domain; it is not a global optimum of real training makespan. The coefficient snapshot is for auditing the numbers that actually entered the solver.

## Solvers

| Name | Scope | Properties and main complexity |
|---|---|---|
| `grid_threshold` | Regular C2-aligned grids, arbitrary F/B split, supports recomputation | First solves each device group's exact optimum independently, then branch-and-bounds over boxes of per-group forward shares `r_g`; each box uses a reachability check with binary search for the minimal scale; exact certificate |
| `minimax_dp` | Small regular grids or independent exact verification | Keeps per-group `(max F_g, max B_g)` Pareto labels per state, guarded by a transition budget |
| `auto` | Default entry | Always uses `grid_threshold` |

The exactness of `grid_threshold` comes from three points: reachability is monotone in `C` for fixed per-group bounds (both costs increase with the end and decrease with the start); the optimum satisfies `C* = min_r H(r, 1-r)` (`r_g` is the actual forward share of each group); the box lower bound is the max of the corner, the bottleneck-group, and each group's individual optimum. Device groups dominated coefficient-by-coefficient do not participate in the search.

To add an algorithm, subclass `BoundarySolver` in `solvers/base.py`, implement `solve(problem, options)`, and register with `register_solver(name, factory)`; model construction and the output layer need no changes, and the new algorithm still goes through the unified independent verification.

## Extending to New Structures

First distinguish two orthogonal concerns: **config parsing** (how the config is read) and **cost modeling** (how the parsed config maps into the interval cost function). Do not tie them to model family names.

### 1. Parsing Model Configuration

The model adapter only reads external config, applies static overrides, and outputs canonical fields for providers (`hidden_size`, `q_lora_rank`, etc.); it does no solving.

- A new model using existing fields: declare projection/core/Indexer in `architecture.attention`; usually no new code is needed.
- A new config format/framework: implement the adapter's `load_model`, `validate_partition`, `indexer_owner`, then `register_model_adapter("my_framework", MyFrameworkAdapter)`. Mixed models can additionally implement the optional `layer_types(model)` / `mtp_layer_type(model)`; if not implemented, write `architecture.layer_pattern` in the input.
- No adapter, or just reproducing experiments: use `predeclared` to give per-stage coefficients directly.

### 2. Parsing Attention Structures

Register along three independent capabilities, not by model family name:

```python
from panpipe_solver.providers import AttentionTerms, register_attention_core

def my_core(ctx):
    pair = 2.0 * ctx.heads * (ctx.qk_head_dim + ctx.value_dim)
    return AttentionTerms(core_pair=pair, metadata={"my_core_pair": pair})

register_attention_core("my_core", my_core)
```

Term meanings: `projection_linear`/`sparse_linear` go into `linear` (per token); `index_projection`/`index_backward` go into `linear` (the latter backward-only); `core_pair` goes into `pair` (grows with the historical prefix); `owner_pair` goes into `pair` (Indexer-owning layers only, forward-only); the `*_forward` family decides the F/B split. As long as a new capability fits these terms, the provider, coefficient combiner, and solver need no changes.

### 3. Deciding Whether a New Cost Term Is Needed

The criterion is not whether the structure name is new, but whether its dependence on interval `[x,y]` can be expressed by the existing `StageCost`:

| Dependency form | Term |
|---|---|
| Fixed computation per token | `linear` |
| Interaction of the current token with the historical prefix | `pair` |
| Square-root fluctuation of top-k / routing sampling | `routing` |
| Constant overhead per chunk | `fixed` (note: `AttentionTerms` has no `fixed` field yet; the static builder requires `per_chunk_fixed_cost.mode: zero` — extend the aggregation logic first if needed) |

If `log(s)`, `s^alpha`, dependence on multiple historical chunks, cross-chunk/stage coupling, or position-dependent fixed terms appear, do not force them into existing terms. Extend in order: add a field to `StageCost` → update `cost`/`max_end` → update solver reachability → update `verification.py` → update serialization and tests. If endpoint monotonicity is broken, switch to DP or a new state-space solver; a full flow-shop makespan requires extending `WorkloadProblem` and the solver objective, not just adding a provider.

## Validation

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
python3 -m compileall -q panpipe_solver tests
```

Coverage: static GLM-5.2 coefficients, Indexer forward split, grid solutions recovering closed-form partitions, consistency between each solver and exhaustive search under non-proportional F/B (incl. recomputation), multi-device-group consistency, the cross-stage property that the old objective is no smaller than the new one, the zero-communication 1F1B completion-time upper bound, dominated-group elimination, forward not exceeding total, invalid IndexShare, infeasible alignment, and rejection of non-finite values.

## Current Limitations

- Only `pretrain` is supported; activation recomputation is supported by `grid_threshold`/`minimax_dp` only.
- The objective is per-device `max F + max B` maximized over devices; it only balances steady-state slots. It does not handle PP inter-stage imbalance and does not do full makespan. When `M·N` and `P` are of the same order, warmup/cooldown dominates more, and a smaller objective does not guarantee a shorter makespan.
- No memory constraints; TP is modeled along the fused DSA path, and Megatron's native per-TP-rank repeated Indexer computation is not in the model.
- The built-in model adapter is currently only LoongForge; other frameworks can register an adapter or use `predeclared` directly.
- PP/VPP decoder layering is given by the input or generated uniformly; this tool does not optimize layer boundaries.
- A fixed chunk count is part of the v1 contract; irregular boundary sets or cross-chunk historical constraints need a new state-space solver.
- Both analytical FLOPs and `equivalent_flops` are pre-training models; final fidelity depends on whether the formulas and priors match the target execution semantics.
- Approximations for new attention primitives: SWA counts a full window per token; HCA/CSA compressed entries are continuously visible at `t/m`; the linear recurrent core is counted as the chunked delta-rule `2·nv·(3·dk·dv + C·(3·dk + 2·dv))`, without the C³ triangular solve and per-chunk state transfer (the latter is constant and does not change the optimal boundaries).

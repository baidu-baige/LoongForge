# PanPipe Boundary Solver

[English](README.md)

PanPipe Boundary Solver 根据模型结构、并行配置和 chunk 数量，计算非均匀序列切分边界，使各设备的 1F1B 稳态时间片尽量均衡。求解基于训练前可获得的静态配置和代价模型，可在无 GPU 环境中离线运行。

## 快速上手

建议在本目录建隔离环境：

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
panpipe-boundary examples/deepseek_v3_pp8_n8.yaml
```

也可直接从源码运行：

```bash
PYTHONPATH=. python3 -m panpipe_solver examples/deepseek_v3_pp8_n8.yaml
```

CLI 输出求解摘要和切分边界：

```text
solver=grid_threshold objective=<目标值> bottleneck=<瓶颈设备组> forward_max=<F峰> backward_max=<B峰>
boundaries=<逗号分隔的边界序列>
```

详细结果写入 `artifacts.output_path`；配置 `coefficient_snapshot_path` 后，也会输出 stage 系数快照。`examples/` 中提供了以下配置：

- `deepseek_v3_pp8_n8.yaml` — MLA + Dense Core、无 Indexer、VPP=2、用 layout 字符串描述切分。
- `glm5_2_pp8_n8.yaml` — MLA + Sparse Top-k Core + Indexer、VPP=1、用显式 decoder 边界描述切分。
- `deepseek_v4_flash_tp8pp4_n8_1m.yaml` — Sparse CSA / HCA + SWA，按 `csa_compress_ratios` 分三类层。
- `qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml` — Hybrid Linear + Dense（Gated DeltaNet + Gated Attention，3:1）。
- `kimi_k3_tp8pp8_n8_512k.yaml` — Hybrid Linear + Dense（KDA + Gated MLA，69 + 24 层，latent MoE）。
- `glm5_3_flash_tp8pp5_n8_1m.yaml` — Hybrid Linear + Sparse（KDA + KPool-DSA，34 + 11 层，mHC）。

## 输入样例与关键参数

输入为符合 `panpipe-boundary-input/v1` 格式的 YAML 文件。以下以 `examples/deepseek_v3_pp8_n8.yaml` 为例介绍各配置项。

| 顶层字段 | 作用 |
|---|---|
| `schema_version` | 输入格式版本，当前为 `panpipe-boundary-input/v1` |
| `model` | 模型身份与静态覆盖值（用 `static_graph` 时需要加载器） |
| `architecture` | 注意力能力组合：`projection` / `core` / `indexer` |
| `training` | phase、序列长度、精度、激活重计算 |
| `parallel` | TP/PP/EP/…、VPP 及 decoder 边界或 layout |
| `execution_semantics` | DSA 后端与 top-k padding 语义 |
| `workload_model` | 目标单位、系数来源、模块计入范围、路由先验 |
| `chunking` | chunk 数、边界对齐、长度上下限 |
| `solver` | 算法与数值容差 |
| `artifacts` | 输出路径 |

所有相对路径以输入 YAML 所在目录为基准。

### `model` — 模型身份与静态覆盖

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

- `loader`：模型配置适配器，目前支持 `loongforge`；`expected` 用于校验模型家族、层数和隐藏维度等身份信息。
- `runtime_overrides`：训练前已知、但可能不在模型 YAML 里的静态覆盖项（如 `moe_router_topk`）。
- 系数来源在 `workload_model.accounting.coefficient_source` 中配置：`static_graph` 根据模型结构计算系数；`predeclared` 直接读取各 stage 的系数，适用于复现实验或接入其他模型解析流程。

### `architecture` — 注意力结构（与模型家族解耦）

```yaml
architecture:
  attention:
    projection: mla       # mha / gqa / mla / shared_kv_mqa / gated_deltanet / kda
    core: dense           # dense / sparse_topk / csa / hca / swa / linear_recurrent
    indexer: none         # none / dsa_indexer / csa_indexer
```

三个维度分别描述投影、注意力核心和 Indexer。同一模型家族可按实际结构组合，例如 DeepSeek-V3 使用 `mla + dense + none`，GLM-5.2 使用 `mla + sparse_topk + dsa_indexer`。

**混合层类型。** 不同层用不同注意力时，改用 `layer_types`（标签 → 一套注意力声明），不再写 `attention`：

```yaml
# 例：Qwen3.6-35B-A3B，Gated DeltaNet + Gated Attention（3:1，由 full_attention_interval 推导）
architecture:
  layer_types:
    linear: { projection: gated_deltanet, core: linear_recurrent, indexer: none }
    full:   { projection: gqa, core: dense, indexer: none, output_gate: true }
  # 可选：显式逐层标签（长度 = num_layers），优先于适配器推导
  # layer_pattern: [linear, linear, linear, full, ...]
  # 可选：MTP 块的层类型，默认取适配器推导，否则跟随最后一层
  # mtp_layer_type: full
```

```yaml
# 例：Kimi K3，KDA + Gated MLA（69 + 24 层，由 kimi_kda_layers 推导）
architecture:
  layer_types:
    linear: { projection: kda, core: linear_recurrent, indexer: none }   # 全秩输出门
    full:   { projection: mla, core: dense, indexer: none, output_gate: true }
```

```yaml
# 例：GLM-5.3-Flash，KDA + KPool-DSA（34 + 11 层，由 glm5_next 规则 i % 4 == 3 推导）
architecture:
  layer_types:
    linear: { projection: kda, core: linear_recurrent, indexer: none, gate_rank: 128 }  # 低秩输出门
    dsa:    { projection: mla, core: sparse_topk, indexer: dsa_indexer }  # K-pool 读 index_kpool: 4
  mtp_layer_type: dsa
```

```yaml
# 例：DeepSeek-V4-Flash，SWA / CSA / HCA（2 + 21 + 20 层，由 csa_compress_ratios 推导，MTP 块为 swa）
architecture:
  layer_types:
    swa: { projection: shared_kv_mqa, core: swa, indexer: none }
    csa: { projection: shared_kv_mqa, core: csa, indexer: csa_indexer, compress_ratio: 4 }
    hca: { projection: shared_kv_mqa, core: hca, indexer: none, compress_ratio: 128 }
```

完整输入见 `examples/qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml`、`examples/kimi_k3_tp8pp8_n8_512k.yaml`、`examples/glm5_3_flash_tp8pp5_n8_1m.yaml`、`examples/deepseek_v4_flash_tp8pp4_n8_1m.yaml`。

- 适配器可根据模型配置推导逐层标签，包括 V4 的 `csa_compress_ratios`、K3 的 `kimi_kda_layers`、Qwen 的 `full_attention_interval`、HF 风格的 `layer_types` 列表，以及 `glm5_next` 的层分布规则。包含多种层类型的模型使用 `layer_types` 描述各类层，或通过 `layer_pattern` 指定逐层标签。
- 每个标签可配置 `compress_ratio`、`compress_overlap`、`output_gate`、`gate_rank` 和 `key_pool` 等选项；其中 `key_pool` 默认读取 `index_kpool`。CSA/HCA 的 `compress_ratio` 需与模型配置中的 `csa_compress_ratios` 一致。
- 线性递归核的 chunk 大小读 `execution_semantics.linear_attention.chunk_size`（默认 64）。
- 各层按对应类型计算代价系数，再聚合为所在 stage 的 `linear` / `pair` 系数。

### `parallel` — 并行度与流水切分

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

`pipeline_partition` 描述 `PP × VPP` 个虚拟阶段，支持 `layout`、`explicit`（默认）和 `uniform` 三种模式。指定 `layout` 字符串时，优先按 layout 模式解析。

所有写法共用一套虚拟阶段编号：扁平序号 `i` 对应 `pp_rank = i % PP`、`vpp_rank = i // PP`（vpp-rank 在外层、pp-rank 在内层）。VPP=1 时 `i` 就是 stage 序号。

**写法 1：`mode: layout`（可表达不均匀切分和模块放置）**

```yaml
pipeline_partition:
  mode: layout
  layout: "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
```

- Megatron `--pipeline-model-parallel-layout` 语法。`|` 分隔虚拟阶段，`E`=embedding、`t`=一层 decoder、`m`=MTP、`L`=输出 logits；`(group)*N` 把 group 重复 N 次。
- 阶段个数必须等于 `PP*VPP`，`t` 的总数必须等于 `num_decoder_layers`。
- embedding / logits / MTP 放在哪由字符串里的 `E`/`L`/`m` 决定，这时 `module_placement` 不生效。
- 也可以不写在 `pipeline_partition` 里，直接写 `parallel.pipeline_model_parallel_layout`，效果一样。

**写法 2：`mode: explicit`（显式给 decoder 层边界）**

```yaml
# 例：GLM-5.2，PP=8，VPP=1，78 层
pipeline_partition:
  mode: explicit
  decoder_layer_boundaries: [0, 10, 18, 26, 34, 46, 58, 70, 78]
  module_placement:
    embedding_stage: 0
    output_logits_stage: 7
    mtp_stage: 7
```

- `decoder_layer_boundaries` 长度必须是 `PP*VPP+1`，从 0 开始、到 `num_decoder_layers` 结束、严格递增。第 `i` 段 `[b_i, b_{i+1})` 就是第 `i` 个虚拟阶段的 decoder 层。
- VPP>1 时，边界仍按扁平虚拟阶段序号填写。例如 PP=4、VPP=2、16 层时，`[0, 2, 4, 6, 8, 10, 12, 14, 16]` 表示 `pp_rank=0` 对应 `[0,2)` 和 `[8,10)`，`pp_rank=3` 对应 `[6,8)` 和 `[14,16)`。
- `module_placement` 填的是扁平虚拟阶段序号，取值范围 `[0, PP*VPP)`。不写时 `embedding_stage` 默认 0，`output_logits_stage` 和 `mtp_stage` 默认最后一个虚拟阶段 `PP*VPP-1`。整个块都可以省略。
- MTP 的全部层（`mtp_num_layers`，从模型配置读）整块放在 `mtp_stage` 上，不能拆到多个阶段。

**写法 3：`mode: uniform`（均匀切分）**

```yaml
pipeline_partition:
  mode: uniform
  module_placement: { embedding_stage: 0, output_logits_stage: 7, mtp_stage: 7 }
```

- 按 `num_decoder_layers / (PP*VPP)` 均匀切分，要求 decoder 层数能被虚拟阶段数整除。DeepSeek-V3 的 61 层无法均匀分配到 16 个虚拟阶段，可使用 `layout` 或 `explicit`。
- `module_placement` 规则同 explicit。

**三种写法都会做的检查**

- 边界从 0 到 `num_decoder_layers`、严格递增（每个阶段至少一层）。
- 带 Indexer 的模型（`dsa_indexer_topk_freq > 1`，如 GLM-5.2）要满足 IndexShare 约束：每个阶段的起始层必须是拥有 Indexer 的层，否则报 `violates IndexShare`。上面 GLM-5.2 例子里的 10、18、26… 都是按这个约束挑的。
- 用 `coefficient_source: predeclared` 时不走上面的逻辑，`pipeline_partition` 可以省略；如果写了，必须是 `mode: explicit` 且边界长度为 `PP+1`，只作元数据。

目标按物理设备分组：同一 `pp_rank` 的虚拟阶段共用设备和时间片。先在设备内分别计算 `max F` 与 `max B`，再取所有设备中的最大值。

### `training` — 序列长度与激活重计算

```yaml
training:
  phase: pretrain
  sequence_length: 1048576
  keep_activations_chunks: 0
```

`keep_activations_chunks: R` 指定保留激活的末尾 chunk 数量：

| 取值 | 策略 |
|---|---|
| 省略或等于 `chunk_count` | 所有 chunk 保留激活 |
| `0` | 所有 chunk 在反向阶段重计算 |
| `0 < R < chunk_count` | 最后 `R` 个 chunk 保留激活，其余 chunk 重计算 |

重计算 chunk 的反向时间片包含一次额外前向计算，代价为 `B + F`。

### `workload_model` — 目标与代价来源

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

- `objective_unit`：`flops`（理论 FLOPs，效率比全为 1）或 `equivalent_flops`（读 `analytic_efficiency_priors` 折算）。
- `objective`：固定为 `forward_backward_minimax`，即逐设备 `max F + max B` 取最大。
- **`moe_routing`** 用两个子项描述 MoE 路由负载：
  - `systematic_skew`（系统性偏斜）：描述路由概率不均匀造成的确定性负载差异，目前支持 `uniform`。
  - `sampling_fluctuation`（采样波动）：估计有限 token 采样造成的专家负载波动。`disabled` 忽略该项；`gaussian_expected_max` 使用高斯近似；`analytical_multinomial_bound` 使用多项分布解析上界，并需要配置 `confidence`。当 `expert_parallel > 1` 时，该项可能增加瓶颈设备的代价。

### `chunking` — chunk 数与长度约束

```yaml
chunking:
  chunk_count: { mode: fixed, value: 16 }
  constraints:
    alignment: 128
    min_chunk_tokens: { mode: derive_grouped_gemm, tile_size: 128, fallback: 4096 }
    max_chunk_tokens: { mode: disabled }
```

- `chunk_count`：chunk 数量，v1 支持 `fixed`。
- `alignment`：边界对齐粒度，单位为 token，本例为 128。
- `min_chunk_tokens`：chunk 的最小长度。`derive_grouped_gemm` 按 `ceil(num_experts × tile_size / moe_router_topk)` 推导，并与 `fallback` 取较大值；也可使用 `mode: explicit` 直接指定。
- **`max_chunk_tokens`：单个 chunk 的最大长度，单位为 token。** 默认使用 `mode: disabled`，上限等于 `training.sequence_length`。使用 `mode: explicit` 可指定上限：

  ```yaml
  training:
    sequence_length: 1048576
  chunking:
    chunk_count: { mode: fixed, value: 8 }
    constraints:
      alignment: 128
      max_chunk_tokens: { mode: explicit, value: 200000 }
  ```

  求解器会将上限向下对齐到 `alignment` 的整数倍，本例中实际长度上限为 199,936 tokens。最终切分需同时满足 chunk 数量、长度上下限和对齐约束。

### `solver` / `artifacts`

```yaml
solver:
  algorithm: auto
artifacts:
  output_path: ../outputs/deepseek_v3_pp8_n8_boundaries.yaml
  coefficient_snapshot_path: ../outputs/deepseek_v3_pp8_n8_coefficients.yaml
  include_solver_certificate: true
```

`auto` 使用默认的 `grid_threshold` 求解器。`minimax_dp` 适用于小规模问题的精确核验；数值容差和搜索预算可按需调整。

## 代价模型与目标

对于流水阶段 `p`，区间 `[x,y]` 的计算代价由固定开销、逐 token 计算、历史 token 交互、路由波动和长度平方项组成：

```text
C_p(x,y) = O_p + Phi_p(y) - Phi_p(x) + Q_p (y-x)^2 + Delta_p * sqrt(y-x)
Phi_p(z) = (A_p + B_p/2) z + B_p z^2/2
```

其中，`O` 对应每 chunk 固定开销，`A` 对应每 token 的 `linear` 代价，`B` 对应每个因果 `(q,k)` 对的 `pair` 代价，`Δ` 描述随 `√s` 增长的路由波动，`Q` 对应长度平方项。对于 TP 组内 Indexer 瓶颈 rank，`Q_p = (1-1/TP)/2 × Indexer pair 系数`，且该项仅计入前向。模型分别给出总量和前向代价，反向代价由两者相减得到。

优化目标为：

```text
minimize  max_g ( max_{i, p∈g} F_p(b_i, b_{i+1}) + max_{i, p∈g} B_p(b_i, b_{i+1}) )
```

`g` 表示物理设备，即同一 `pp_rank` 上的虚拟阶段。1F1B 稳态中，一个时间片由该设备上的前向和反向计算组成，因此设备负载上界为该设备的前向峰值与反向峰值之和。目标先在设备内分别取前向、反向最大值，再取所有设备中的最大值。

系数推导、forward/backward 拆分、`Q_p` 的来源与各 attention/MoE 项的公式见设计文档 `panpipe_dsa_moe_workload_model.md`（§5、§7、§8）。

## 目录职责

- `panpipe_solver/config.py` — 加载 `panpipe-boundary-input/v1`，检查必需顶层字段。
- `panpipe_solver/adapters/` — 框架配置 → 规范字段。现有 LoongForge 与 inline 适配器，可注册新框架；`layer_types.py` 从模型配置推导逐层注意力类型。
- `panpipe_solver/providers/attention.py` — 按投影/核心/Indexer 三维度组合公式。
- `panpipe_solver/coefficients.py` — attention provider + FFN + MoE（含 latent MoE）+ mHC + 路由项 → 每种层类型一套系数。
- `panpipe_solver/builder.py` — PP/VPP 分层、IndexShare 归属、模块放置、chunk 约束 → `WorkloadProblem`。
- `panpipe_solver/layout.py` — 解析 Megatron layout 字符串为虚拟阶段。
- `panpipe_solver/domain.py` — 框架无关的 stage、约束、问题与结果对象。
- `panpipe_solver/solvers/` — 闭式、连续阈值、整数格点阈值与 DP 求解器。
- `panpipe_solver/registry.py` — 求解器注册与 `auto` 选择。
- `panpipe_solver/verification.py` — 独立复算各区间和 stage 的代价，校验求解目标与约束。
- `panpipe_solver/serialization.py` — 输出边界 YAML 与系数快照。
- `tests/` — 系数、算法等价性、异常约束与输出契约测试。

## 输出与证书

边界输出包含：

- `boundaries` 与 `chunk_lengths`；
- 目标块（`panpipe-boundary-output/v2`）：`value`、瓶颈设备组 `bottleneck_group` 及 `forward_max`/`backward_max`（`value = forward_max + backward_max`）、每组的 `slot = F+B` 与是否参与搜索；
- 求解器名称及配置域内精确性声明（`exact_on_configured_domain`）；
- `grid_threshold` 的算法附加信息：下界、gap、分支节点数、各组单独最优下界；
- `pipeline` 块：PP/VPP/layout 与每个（虚拟）阶段的 `pp_rank`/`vpp_rank`/`decoder_range`/模块归属；
- 每个 chunk 的 `forward`/`backward` 两块，各含逐 stage 代价、瓶颈值、`tight`、是否重算；VPP 开启时另给按设备聚合的 `device_costs`；
- 总长度、对齐、长度限制与目标残差复算。

`exact_on_configured_domain` 表示结果在当前配置的搜索域及稳态时间片目标下具有精确性保证。实际训练完成时间还会受到流水线填充、排空等因素影响。系数快照记录进入求解器的系数，便于复现和检查。

## 求解器

| 名称 | 适用范围 | 性质与主要复杂度 |
|---|---|---|
| `grid_threshold` | 规则 C2 对齐格点，任意 F/B 拆分，支持重算 | 先对每个设备组单独求精确最优，再对各组前向占比 `r_g` 的盒子做分支定界；每个盒子用可达判定二分求最小规模；精确证书 |
| `minimax_dp` | 小规模规则格点或独立精确核验 | 每状态保留逐组 `(max F_g, max B_g)` Pareto 标签，受转移预算保护 |
| `auto` | 默认入口 | 始终用 `grid_threshold` |

`grid_threshold` 的精确性来自三点：给定逐组上限时可达性对 `C` 单调（两类代价随终点递增、随起点递减）；最优值满足 `C* = min_r H(r, 1-r)`（`r_g` 是各组实际前向占比）；盒子下界取角点、按瓶颈组分、各组单独最优三者最大。被系数逐项支配的设备组不参与搜索。

新增算法时继承 `solvers/base.py` 的 `BoundarySolver`，实现 `solve(problem, options)`，再 `register_solver(name, factory)` 注册；模型构造与输出层无需改，新算法仍走统一独立验证。

## 扩展新结构

扩展新模型或注意力结构时，可分别处理**配置解析**与**代价建模**。这两个环节按配置格式和计算特征组织，不依赖模型家族名称。

### 1. 解析模型配置

模型适配器负责读取外部配置、应用静态覆盖，并输出 provider 使用的规范字段（如 `hidden_size`、`q_lora_rank`）。

- 使用现有结构字段的新模型，可直接在 `architecture.attention` 声明投影、核心和 Indexer。
- 新配置格式/框架：实现适配器的 `load_model`、`validate_partition`、`indexer_owner`，再 `register_model_adapter("my_framework", MyFrameworkAdapter)`。混合模型可再实现可选的 `layer_types(model)` / `mtp_layer_type(model)`；不实现时在输入里写 `architecture.layer_pattern`。
- 没有适配器或只想复现实验：用 `predeclared` 直接给每 stage 系数。

### 2. 解析 attention 结构

按投影、注意力核心和 Indexer 三类独立能力注册：

```python
from panpipe_solver.providers import AttentionTerms, register_attention_core

def my_core(ctx):
    pair = 2.0 * ctx.heads * (ctx.qk_head_dim + ctx.value_dim)
    return AttentionTerms(core_pair=pair, metadata={"my_core_pair": pair})

register_attention_core("my_core", my_core)
```

各项按计算特征映射到代价模型：`projection_linear` / `sparse_linear` 属于逐 token 的 `linear` 项；`index_projection` / `index_backward` 也计入 `linear`（其中 `index_backward` 仅影响反向）；`core_pair` 和 `owner_pair` 属于 `pair` 项，后者仅计入拥有 Indexer 的层及其前向计算。`*_forward` 字段用于拆分前向与反向代价。符合现有代价项的结构可通过 provider 扩展。

### 3. 判断是否需要增加代价项

判断是否需要增加代价项，关键在于区间 `[x,y]` 上的计算依赖能否由现有 `StageCost` 表达：

| 依赖形式 | 归入项 |
|---|---|
| 每 token 固定计算 | `linear` |
| 当前 token 与历史 prefix 交互 | `pair` |
| top-k / 路由采样的平方根波动 | `routing` |
| 每 chunk 常数开销 | `fixed`（注意：`AttentionTerms` 尚无 `fixed` 字段，静态 builder 要求 `per_chunk_fixed_cost.mode: zero`，需要时先扩展聚合逻辑） |

对于 `log(s)`、`s^alpha`、多个历史 chunk 依赖、跨 chunk/stage 耦合或随位置变化的固定项，需要扩展代价模型和求解流程：为 `StageCost` 增加字段，更新 `cost` / `max_end`、求解器可达性判定、`verification.py`、序列化和测试。若扩展后不再满足端点单调性，可采用 DP 或新的状态空间求解器；完整的 flow-shop makespan 目标则需要扩展 `WorkloadProblem` 和求解器目标。

## 验证

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
python3 -m compileall -q panpipe_solver tests
```

覆盖：静态 GLM-5.2 系数、Indexer 前向拆分、格点解恢复闭式切分、非比例 F/B（含重算）下各求解器与穷举一致性、多设备组一致性、跨 stage 旧目标不小于新目标、零通信 1F1B 完成时间上界、支配组剔除、前向不超总量、无效 IndexShare、不可行对齐与非有限数拒绝。

## 支持范围与建模假设

- 训练阶段：`pretrain`。激活重计算支持 `grid_threshold` 和 `minimax_dp`。
- 优化目标：逐设备计算 `max F + max B`，均衡 1F1B 稳态时间片。模型不包含 PP 层间不均衡及完整 makespan；当 `M·N` 与 `P` 接近时，warmup/cooldown 对端到端时间的影响会增大。
- 资源与执行语义：当前不建模显存；TP 按 fused DSA 路径建模，不包含 Megatron 原生每个 TP rank 重复计算 Indexer 的执行方式。
- 模型适配：内置 LoongForge 适配器，其他框架可注册适配器或使用 `predeclared` 系数。
- 流水切分：PP/VPP decoder 层边界由输入指定或均匀生成，求解器优化 chunk 边界，不搜索 decoder 层边界。v1 输入固定 chunk 数量。
- 代价精度：FLOPs 与 `equivalent_flops` 基于训练前模型配置；准确度取决于代价公式、效率先验与目标执行语义的匹配程度。
- 注意力近似：SWA 按每 token 满窗口计；HCA/CSA 压缩条目按 `t/m` 连续可见；线性递归核按 chunked delta-rule 的 `2·nv·(3·dk·dv + C·(3·dk + 2·dv))` 计，不含 C³ 三角求解和每 chunk 的 state 传递（该传递为常数项）。

# composable/：新增或修改模型的约束

本文约束 `loongforge/models/embodied/composable/` 下的全部代码，需与仓库根目录的
`AGENTS.md` 一起阅读。英文版是同目录的 `AGENTS.md`（`CLAUDE.md` 是指向它的软链），
两份内容必须一致。

目标：**模型就是一份 spec。** provider 函数用现有组件装出模型，`modeling.py`
只声明一个带类属性的类，所有世界-动作模型（WAM）都走同一个 `WorldModel` core。
模型需要的功能若还没有组件提供，新代码写进负责它的那一层，做成 spec 可以选用的
通用组件；不写进模型包，不自定义 `nn.Module`，也不覆写方法。

## 1. 分层

| 层 | 包 | 负责 | 典型扩展 |
| --- | --- | --- | --- |
| L0 几何 | `geometry/` | `GeometrySpec`、`TokenLayout`、`Phase` 标签 | 新几何字段、新标签 |
| L1 可见性 | `visibility/` | 原子规则、`Visibility` 代数、mask | 在 `rules.py` 加原子规则 |
| L2 流 | `streams/` | `StreamSpec`、`ConditionSpec`、引擎、blocks、冻结塔、batch 来源、逐步布局、融合算子 | 在 `blocks/` 加 block，在 `sources.py` 加 `BatchSource`，在 `kernels/` 加算子 |
| L3 监督 | `losses/`、`diffusion/` | `LossSpec` 及其部件；timestep、schedule、加噪、步进 | 新 `LossObjective` / `Reducer` / `TimestepDistribution` |
| L4 输出头 | `heads/` | `HeadSpec`、输出头、`HiddenStateRef` | 新 head 类 |
| 配置层 | `spec/` | `Spec` + `build`、provider 注册表、`WorldModelSpec`、`pairs`、`DeclaresBatchInputs` | 模型不改这里 |
| 装配 | `factory/` | `ArchModelBase`、`WorldModel`、族、模型包 | 每个模型一个包 |

## 2. 模型包结构

```
factory/<model>/
├── __init__.py     import spec（完成 provider 注册），导出公共名字
├── spec.py         @register_provider(MODEL_TYPE)：返回 WorldModelSpec
├── config.py       ArchModelConfig 子类；provider_kwargs() 挑出 provider 参数
├── modeling.py     @register_model：模型类，只有类属性
├── transfer.py     checkpoint 改名表（*_to_arch）
└── preprocess.py   可选：模型专用的 BatchSource / mask / 校验实例
```

其他文件只要装的是模型专用、且不是 `nn.Module` 的组件，就可以放。代码里不出现
模型名的组件，即使只有一个模型在用，也放进所属层（`streams/step_layout.py` 的流名
和 phase 都由 spec 传入）。

## 3. 约束

### C1. `modeling.py` 只有类属性

模型类继承族 base（从拆分 checkpoint 热启动时再加 `SplitCheckpointMixin`）。
类体只有 docstring 和下表中的属性赋值：没有 `def`、`@property`、`lambda`，
也不覆写 `__init__`、`forward`、`encode_batch`。

属性值可以是一个可调用对象。`transfer`、`spec_checks` 与 `batch_checks` 的元素、
`split_transfer` 都属于这种钩子。它们的代码写在 `transfer.py` 或 `preprocess.py`，
不写在 `modeling.py`。

| 属性 | 声明处 | 含义 |
| --- | --- | --- |
| `config_cls` | `ArchModelBase` | `config.py` 里的 `ArchModelConfig` 子类 |
| `transfer` | `ArchModelBase` | `staticmethod(<model>_to_arch)` |
| `checkpoint_loader` | `ArchModelBase` | 整体加载同时包含 core 与冻结塔的检查点，使用 `staticmethod` 绑定 |
| `sharding_plan` | `ArchModelBase` | 声明可独立编译和分片的模块以及优化器参数分组 |
| `core_options` | `ArchModelBase` | 在族的选项上扩展，如 `{**VideoStreamFamilyBase.core_options, "engine_options": {...}}`；不得替换 `engine_cls` |
| `engine_option_fields` | `ArchModelBase` | `引擎选项 -> config 字段` |
| `tower_sources` | `ArchModelBase` | 按名字扩展族的冻结塔 |
| `tower_dtypes` | `ArchModelBase` | `塔名 -> 固定的 dtype` |
| `tower_config_fields` | `ArchModelBase` | `塔名 -> {构造参数 -> config 字段}` |
| `frozen_streams`、`active_streams` | `ArchModelBase` | 冻结或训练哪些流 |
| `spec_checks` | `ArchModelBase` | `fn(spec)`，在 core 构造前运行 |
| `batch_checks` | `ArchModelBase` | `fn(batch)`，在 `encode_batch` 末尾运行 |
| `metric_aliases`、`zero_metrics` | `ArchModelBase` | 指标别名与恒为零的指标 |
| `split_sources`、`split_transfer`、`preserved_module_paths` | `SplitCheckpointMixin` | 拆分热启动 |

新属性加在 `ArchModelBase` 或族 base 上，默认值表示「什么都不做」，并在声明处写
文档；不在某个模型类里首次引入。

### C2. 模型包里没有 `nn.Module`

`factory/<model>/` 不定义 `nn.Module` 子类，也不包装已有的 `nn.Module`。网络来自
L2 的 blocks（`streams/blocks/`）和 L4 的 heads（`heads/`），在 `spec.py` 里用
`Spec(cls, params)` 选用。现有类表达不了时，在它所属的层里加一个构造参数把它
通用化（`WanVideoStream` 已有 `patch_embed`、`rope_fn`、`norm_cls`、`packed` 等），
再由 spec 传入。改 block 时 `nn.Module` 的属性名一个不改（INV-3）。

### C3. 所有 WAM 都用 `VideoStreamFamilyBase` 与 `WorldModel`

WAM 模型类继承 `VideoStreamFamilyBase`。这个类就是 WAM 壳：它绑定
`core_cls = WorldModel` 和联合注意力引擎。模型不改绑 `core_cls`，不在自己和族 base
之间再加一层壳，也不绕开 `WorldModel.from_spec` 构造 core。族跑不了的拓扑要在
`factory/families/` 下新建族；这是需要先对齐的设计变更，不属于新增模型的范围。

### C4. 每个子功能都是一个 spec 条目

模型之间有差异的每一种行为，都是某个 spec dataclass 上接收组件的字段。写代码前
先查下表。

| 需求 | spec 字段 | 现有组件 |
| --- | --- | --- |
| 流的网络 | `StreamSpec.impl = Spec(...)` | `WanVideoStream`、`ActionStream`、`WanDiTStream`、`PairedVideoTextStream`、`ChunkedActionStream` |
| 注意力拓扑 | `AttentionGroup(streams, routes, shared_trunk)` | `JointAttentionEngine`（由族绑定） |
| 流从 batch 读什么 | `StreamSpec.source` | `SampleTensor`、`ActionChunk`、`VideoLatents` |
| 条件从 batch 读什么 | `ConditionSpec.source` | `SampleCondition`、`LatentClips`、`ImageFeatures` |
| 来源编码哪几帧像素 | `LatentClips.frames`、`ImageFeatures.frames`（`FrameSelector`） | `FirstFrame`、`vpp2.Vpp2ConditionFrames` |
| 冻结编码器 | `StreamSpec.source_encoder`，`ConditionSpec.source_encoder` / `source_encoder_stream` / `source_cache` | `build_wan_vae`、`build_wan_clip`、`QwenTextEncoder`、`SourceCache`、`CachedSourceRows` |
| 条件注入 | `ConditionSpec(kind, encoder, value_mask, token_capacity, ...)` | `InjectionKind.{CROSS_ATTENTION, ADD_TO_MODULATION, CONCAT_TOKENS, CHANNEL_CONCAT, APPEND_TO_SLOT}`、`FeaturePadMask` |
| 结构可见性 | `WorldModelSpec.visibility` | 规则 `same_stream`、`stream_edge`、`label_edge`、`frame_causal`、`chunk_causal`、`same_sample`、`noise_gate` 等，用 `&`、`\|`、`~` 组合 |
| 逐样本 padding mask | `WorldModelSpec.attention_masks`、`ConditionSpec.mask_key` | `AttentionMaskBuilder` 的实现 |
| token 标签、布局、逐步布局 | `token_labels`、`layout_transform`、`step_layout` | `streams.step_layout.ChunkWindowLayout` |
| 融合算子（C9） | block 参数 `qk_norm_cls`、`rope_apply_fn`；`WorldModelSpec.flex_kernel` | `streams.kernels.{te_rms_norm, triton_rope_pair, block64_flex, tiled_block64_flex}` |
| timestep | `DiffusionSpec.timesteps -> TimestepSampler(distribution, broadcast, rng)` | `UniformShift`、`LogitNormal`、`BetaDist`、`Constant`、`ShiftedGrid` |
| 噪声 schedule、逐流加噪 | `DiffusionSpec.schedule`、`stream_noising` | `RectifiedFlow`、`ConstantSigma`、`StreamNoising`、`ConditionCopy` |
| 多流联合加噪 | `DiffusionSpec.joint_noising` (`JointNoising`) | 返回包含运行时状态、掩码所用批次和干净流的 `JointNoisingResult`。每步的辅助张量通过 `ConditionBus.extras` 传递 |
| 分阶段监督 | `WorldModelSpec.staged_loss` (`StagedLoss`) | `wall_wm_2_0_vap.noising.PairedStagedLoss` 对每个阶段调用 `LossSpec.reduce` |
| 推理步进 | `DiffusionSpec.solver`、`sampling_gate` | `EulerSampler`、`UniformSteps` |
| 输出头 | `HeadSpec(impl=Spec(...), source=HiddenStateRef(...))` | `LinearHead`、`NormLinearHead`、`AdaLNLinearHead`、`PatchFlowHead`、`IdentityHead` |
| 损失 | `LossSpec(objective, reducer, weight_of, gate, loss_mask, target_fn, ramp)` | `MeanSquaredError`、`TokenMeanSquaredError`、`CosineDistance`、`SampleMean`、`MaskedMean`、`WeightedSampleMaskedMean`、`FrameMean`、`PooledMaskedMean`、`Bsmntw`、`GridWeight`、`TimestepThresholdGate`、`BatchGate`、`FrameDeltaTarget`、`WeightRamp` |
| 逐流损失 mask | `WorldModelSpec.loss_masks` | `LossMaskSpec`、`VideoLossMask` |
| 组件要读的额外 batch 键 | 组件实现 `DeclaresBatchInputs` | 壳会转发所有声明过的键 |
| 跨 spec 或跨 batch 的不变式 | `spec_checks`、`batch_checks`（C1） | `vpp2.validate_vpp2_action_spec`、`vpp2.REQUIRE_CONTEXT_MASK` |

没有合适组件时，在所属层新增一个：

- 写成 frozen dataclass（校验可以是普通函数），不持有参数和张量。可训练参数在
  core 里，冻结塔在壳里。
- 实现该层的协议（`BatchSource`、`LossObjective`、`Reducer`、
  `TimestepDistribution`、`NoiseSchedule`、`Sampler`、`AttentionMaskBuilder` 等）。
  要读 spec 尚未声明的 batch 键时，同时实现 `DeclaresBatchInputs`。
- 只有一个模型用的组件放在该模型的 `preprocess.py`（VPP2 的 `Vpp2VideoLatents`、
  InternW0-Delta 的 `VIDEO_SOURCE`）。第二个模型也要用时再下沉到层里。
- 离开冻结塔就跑不了的 `BatchSource`，让 `requires_tower` 返回 `True`，这样
  `build_towers` 会在构造时报错，而不是拖到第一个 batch。

### C5. 依赖只向下

- 运行期 `geometry` 不 import 其他层，`visibility` 只 import `geometry`，`streams`
  只 import 这两层。`losses`、`diffusion`、`heads` 可以 import 这三层。
  `diffusion` 可以 import `losses`；`losses` 运行期不 import `diffusion`。
- 各层可以 import `spec/` 的机制模块（`core`、`pairs`、`batch_inputs`）。`spec.world`
  只在 `TYPE_CHECKING` 下 import；任何层都不 import `factory/`。
- 模型包可以 import 各层、`spec/` 和自己的族，不 import 别的模型包。两个模型共用的
  代码下沉到层或族里。

### C6. 共享代码里没有模型名

各层包、`spec/`、`factory/base.py`、`factory/world_model.py`、`factory/families/`
下的代码不按流名、条件名、塔名或 `model_type` 分支。名字只从 spec 或类属性声明
传进来；族的 `tower_sources` 表和族的 spec 构造函数（`video_stream_specs.py`）
就是这类声明。组件字段可以用 sample 键作默认值（`VideoLatents.key = "video"`），
因为 spec 能覆盖它。

### C7. YAML 只放标量，组件由 provider 选

- 模型由 `--model-name` 选定；注册表键是 provider 的 `MODEL_TYPE`（公开名同时有
  存量实现时为 `<model>_composable`）。composable 模型复用存量的公开名：
  `--config-file` 的路径里有名为 `composable` 的目录时选 composable 实现，其他路径
  或不带 `--config-file` 时选存量实现。
- YAML 放 `ArchModelConfig` 的几个 section（`geometry`、`streams`、`diffusion`、
  `heads`、`attention_backend`、`attention_block_size`）和模型 config 自己的标量字段；
  不放类路径，也不放组件选择。
- 需要用户在组件之间选择时，provider 接收一个标量参数并把它映射到组件，由
  `config.py` 的 `provider_kwargs()` 转发该字段。例：VPP2 的
  `action_only_first_frame_fast_path` 选择 `Vpp2VideoLatents(fast_path=...)`。
- 运行期字段和 checkpoint 字段不进 `provider_kwargs()`。

### C8. 每个模型都要证明与参考实现一致

- `transfer.py` 通过 `remap_state_dict`，用 `families/video_stream_transfer.py`
  的族规则加上模型自己的规则，把参考 checkpoint 映射到 composable 的 state dict。
- `tests/embodied/unit/` 下要有：严格加载权重（missing 与 unexpected 都为零）、
  与参考实现的数值 parity（尽量逐层、逐 head），模型有自己的可见性时再加 mask
  parity。
- 任何改动都不改 `nn.Module` 的属性名（INV-3），严格加载测试是闸门。

### C9. 融合算子是由 spec 传入的组件

- 融合算子是 `streams/kernels/` 下的一个可调用对象，签名与它替换的通用实现相同。
  block 通过构造参数接收它（`qk_norm_cls`、`rope_apply_fn`），参数默认值就是通用
  实现。FlexAttention 算子是 spec 字段 `WorldModelSpec.flex_kernel`，由
  `WorldModel.from_spec` 交给引擎，不经 `core_options["engine_options"]` 设置。
- `forward` 不读 config 开关、环境变量或 import 探测结果来选算子。需要用户在融合
  算子和通用实现之间选择时，由 provider 把一个标量映射到这些组件（C7；LingBot-VA
  的 `fused_kernels` 同时决定三个算子）。
- `attention_backend` 被覆盖成非 `"flex"` 时，`flex_kernel` 与
  `attention_block_size` 一起被清掉。
- Triton、Transformer Engine 等可选依赖在第一次调用时才 import，构造 spec 不需要它们。
- 从别的包拷来的算子，在模块 docstring 里写明出处，并由
  `tests/embodied/unit/test_composable_kernels.py` 与原实现对照。

## 4. 新增一个 WAM：检查清单

1. 写清模型如何映射到族：有哪些流及其宽度、注意力组与共享主干、条件及注入方式、
   head、loss、timestep 采样、每个 batch 输入从哪来。标出现有组件覆盖不了的项。
2. 对每个标出的项，在所属层新增通用组件（C4），并在该层的 `test_composable_*.py`
   里写单测。
3. 新建 `factory/<model>/`（第 2 节）。`spec.py` 从
   `families/video_stream_specs.py` 的 `_video_action_streams(...)` 起步，再用
   `dataclasses.replace` 改掉不同的字段（`impl`、`source`、`source_encoder`、
   `raw_ndim` 等）。
4. `modeling.py` 只写 C1 表里的属性。
5. 在 `configs/models/<model>/composable/` 加 YAML，在
   `loongforge/models/catalog.py` 的原族键（`VPP2`/`FASTWAM`/`LINGBOT_VA`）下用
   `ComposableTorchBinding` 把同一个公开名同时绑到存量 YAML 与该 YAML
   （`model_family` = provider 的 `MODEL_TYPE`，只有与存量实现同名时才用
   `<model>_composable`），在 `factory/__init__.py` 加一行 import；启动方式写进原有的
   `examples/<model>/finetuning/` 脚本（能用 `CONFIG_FILE` 分支复用的就合进原脚本，
   配方差异大的另建 `finetuning/composable/` 并在原脚本注释里指向它）。
6. 写 `transfer.py` 和 parity 测试（C8）。
7. 跑第 6 节的检查。

## 5. 族暂时覆盖不了的模型

- **单流 WAM**（视频与动作 token 在同一条流里）。壳按 `spec.streams` 循环，不假定
  只有两条流；`AttentionGroup(shared_trunk=...)` 也已经能让两条流共用一套 blocks
  （LingBot-VA）。但现有四个模型都是两条流，真正的单流 spec 要先补壳层测试。
- **VLM 在 core 内**（pi05 这类，即 `factory/base.py` 里的 VLM-as-a-stream）。VLM
  权重在 `core.blocks` 里，壳产出图像与文本 token 而不是 latent。这是新族，
  要先作为设计变更对齐，再写模型包。
- **冻结 VLM 在 core 外**（VLM-as-a-tower）。多一个 `tower_sources` 条目，加一个
  条件的 `source_encoder` 即可，不引入新概念。

## 6. 收尾检查

在 LoongForge 根目录执行：

```bash
PYTHONPATH=. python -m pytest $(ls tests/embodied/unit/test_composable_*.py) \
    tests/embodied/unit/test_vpp2_action_*.py tests/embodied/unit/test_internw0_delta_*.py -q
ruff check <改动的 .py 文件>
PYTHONPATH=. python tools/embodied/code_checks.py loongforge/models/embodied/composable
python3 .github/scripts/sensitive_scan.py --paths <改动的文件>
```

`code_checks.py` 检查注释语言、未用 import、行风格、反射禁令（白名单之外的
`getattr`/`setattr` 等）、C1（`model_attributes`，白名单是 `MODEL_ATTRIBUTES`）
和 C2（`model_modules`）。`test_composable_style.py` 与 `test_composable_probe.py` 把这些规则
变成会失败的用例。`test_composable_style.py` 还会 import 每个模型包，除 `modeling.py`
里的模型类外，包里定义的任何 `nn.Module` 都判失败；源码规则看不出的「继承
composable block」由这一条兜住。新增 C1 属性时，要同时把它加进 `MODEL_ATTRIBUTES` 并在 base
上声明；有一条用例检查名单里的每个名字都在 `ArchModelBase` 或
`SplitCheckpointMixin` 上声明过。

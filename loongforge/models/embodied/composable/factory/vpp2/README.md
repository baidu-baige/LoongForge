# VPP2 composable 与 master 的精度差异说明

本文说明 `composable/factory/vpp2` 当前实现与 master VPP2 实现进行训练对比时，
为什么 loss 不能逐步完全一致，以及目前可行的对齐方案。

## 当前结论

composable 与 master 的训练逻辑、数据和 checkpoint 已经基本对齐，但两侧不是同一套
模块实现。当前应将“首步随机状态未对齐”和“后续计算路径的数值差异”分开处理：

1. 首步明显不一致主要由训练开始前的全局 RNG 状态不同造成。
2. 仅使用相同的普通训练 seed，不能保证未被 checkpoint 覆盖的 projection 参数相同。
3. 统一训练 RNG 并显式固定 projection 后，首步可以精确一致。
4. 后续约 0.8% 的 loss 相对误差来自 composable 与 master 参数注册顺序不同，进而导致
   DDP gradient bucket 和 all-reduce 顺序不同。浮点规约不满足结合律，不同规约顺序
   会产生舍入误差；误差经过 optimizer update 逐步累积到后续 loss。
5. 使用与 master 一致的 ordered all-reduce，可以让 loss、grad norm 和 LR 在
   100 iter 内逐步完全对齐。

## 差异来源

### 1. 训练 RNG 起点不同

训练中的 diffusion noise、action timestep 以及其他使用全局 RNG 的操作依赖
训练开始时的 Python、NumPy、PyTorch CPU 和 CUDA RNG 状态。

**当前 DEV 侧不做任何训练前的 RNG 重置。** 模型构造和 DataLoader 初始化都会消耗
全局随机数，等第一个 step 时 RNG 状态已经漂移，漂移量取决于「构造过程用了多少
随机数」——composable 与 master 的模块树和参数注册顺序不同，消耗量就不同。

master 侧由 `model.initialization_seed` 控制，默认 `None`（不重置）：

| master 配置 | master 行为 | 与 DEV 首步 loss 的关系 |
| --- | --- | --- |
| `initialization_seed=None`（默认） | 构造后不重置 | 两侧都从「构造消耗后」的状态开始，但消耗量不同，首步 loss 差异可达 50% 以上（实测 `0.3049` vs `0.8518`） |
| `initialization_seed=42` | 构造前 + loader 后各重置一次 | master 从 `42 + rank` 开始；DEV 不重置，两侧起点仍不同 |

**因此，仅靠 `--seed 42` 无法让两侧首步对齐。** 需要三者同时满足：

1. 两侧加载同一份 `projection_init_checkpoint`（固定 checkpoint 未覆盖的 6 个 projection tensor）；
2. master 设 `model.initialization_seed=42`；
3. DEV 侧在 loader 建好后执行一次 `set_seed(42 + rank)`。

第 3 条当前不在模型包里。如果要做逐步对齐验证，可在验证脚本里临时补上，例如：

```python
# 验证脚本中，loader 建好后、训练开始前
from loongforge.engines.torch.utils.runtime import set_seed
set_seed(args.seed + rank)
```

这不是 sampler 顺序差异：VPP2 sampler 使用独立的、由 trainer seed 构造的
generator。问题主要发生在训练开始后由全局 RNG 产生的噪声和 timestep。

### 2. projection 参数不在生产 checkpoint 覆盖范围内

生产 checkpoint 覆盖 video tower 和 action backbone，但以下三个 projection
module 的参数不在这些 checkpoint 中：

- action encoder；
- action flow head；
- proprio encoder。

这些模块合计 6 个 tensor。两侧模型构造路径、模块注册顺序、初始化时机和部分
dtype/device 处理并不完全相同，因此即使使用相同整数 seed，也不能保证它们消耗
相同的随机数并生成相同权重。

composable 当前的行为是：

- 配置 `projection_init_checkpoint` 时，加载其中的 6 个 tensor；
- 未配置时，保留模型构造时生成的 projection 参数，再与 video/action checkpoint
  一起严格加载。

因此 `initialization_seed` 只能控制随机初始化过程，不能替代显式的 projection
权重校验。

### 3. 参数 all-reduce 顺序不同

composable 与 master 的模块树和参数注册顺序不同。默认 DDP 根据参数注册和 gradient
ready 顺序构造 bucket，并按对应顺序发起 collective。即使两侧拥有相同参数值、
输入、noise、timestep 和单卡梯度，参数顺序不同也会形成不同的 gradient bucket
和 all-reduce 调度顺序。

浮点加法不满足结合律：

```text
(a + b) + c != a + (b + c)
```

因此，不同的 all-reduce 规约顺序会产生微小舍入误差。首步 forward 和 loss 可以
精确一致，但第一次 backward 后的规约梯度开始出现差异；optimizer 更新后参数不再
bitwise 相同，差异在后续 iteration 中传播到 forward 和 loss。这与实际现象一致：

- 默认 DDP 下首步 loss 精确一致；
- 后续 grad norm 和 loss 出现小幅差异；
- 单进程或不涉及跨 rank gradient reduction 的对照可以精确一致；
- 启用 ordered all-reduce 后，100-step loss、grad norm 和 LR 全部精确一致。

ordered all-reduce 显式规定参数顺序和 bucket 顺序，使 composable 与 master 以相同顺序
打包和规约梯度，从而消除这部分浮点规约误差。

### 4. 两侧执行路径不同，但不是已验证的剩余 loss 根因

master 使用 legacy VPP2 的模型组织和 action-stage 执行路径，composable 使用通用
`StreamCore`、`VideoStreamFamilyBase`、stream execution 和 `Spec` 驱动的执行路径。
两侧虽然已经通过 CPU oracle 对 sampled noise、timestep、target、mask、loss
weighting/reduction 和 head 行为进行对照，但完整 transformer forward/backward
并不是同一份代码。

两侧存在以下实现差异：

- attention/QKV 组织和执行顺序；
- frozen video stream 与 action stream 的调用顺序；
- BF16 中的 reduction 顺序；
- SDPA 或其他 attention kernel 的 forward/backward 数值路径；
- gradient checkpointing、autocast 和不同模块边界带来的计算顺序差异。

但是，ordered all-reduce 验证已经表明：在当前 VPP2 对齐配置中，这些差异不会
阻止记录的 loss、grad norm 和 LR 实现 100/100 逐步精确一致。当前剩余 loss
误差的已验证原因是默认 DDP all-reduce 顺序不同，而不是 loss 定义或 projection
之后仍存在未解释的 forward 误差。

### 5. loss 定义不是当前主要问题

已有 CPU 对照表明两侧的 action loss 在以下方面一致：

- Rectified Flow target；
- shifted-uniform timestep；
- BSMNTW timestep weight；
- action padding/terminal mask；
- token MSE 和有效 token reduction；
- action-only video loss 为零。

因此，当前不应优先修改 loss 公式来解决训练曲线差异。

## 实际验证证据

在 `开发节点` 的 GPU 4、5、6、7 上，master 和 composable 各运行 100 iter：

- world size 4，每卡 batch size 1；
- trainer seed 42；
- master `model.initialization_seed=42`；
- 两侧加载相同 video/action checkpoint；
- 两侧加载相同 projection initializer；
- BF16 DDP，`save_interval=0`；
- 两侧退出码均为 0，100/100 iter 完成，NaN/skipped 均为零。

结果：

| 指标 | 结果 |
| --- | ---: |
| 首步 master/composable loss | `0.8517847657203674` / `0.8517847657203674` |
| 首步 master/composable grad norm | `3.53125` / `3.53125` |
| LR 精确一致 | 100/100 |
| loss 平均绝对误差 | `0.003883950375020504` |
| loss 平均相对误差 | `0.8042833111030955%` |
| loss 最大相对误差 | `4.8664035658330445%`，第 90 步 |

作为对照，master 使用同样 trainer seed、但 `initialization_seed=None` 时，
首步 loss 为 `0.3049878478050232`，grad norm 为 `1.53125`。这证明
`initialization_seed` 对训练起始 RNG 状态有实际影响。

另外，历史 ordered all-reduce 的 8 卡 100-step 对照已经验证：

| 配置 | loss 精确一致 | grad norm 精确一致 | LR 精确一致 |
| --- | ---: | ---: | ---: |
| ordered all-reduce | 100/100 | 100/100 | 100/100 |
| 移除 ordered all-reduce | 仅首步一致 | 14/100 | 100/100 |

移除 ordered all-reduce 后，loss 平均相对误差为 `0.7707884020474323%`；
启用时 loss 和 grad norm 的平均、最大绝对误差均为 `0`。这组控制实验直接说明
默认 DDP 的参数/bucket all-reduce 顺序是剩余 loss 误差的原因。

完整报告位于：

`outputs/vpp2_4gpu_100iter_20261202.md`

ordered all-reduce 对照报告位于：

- `outputs/vpp2_dev_master_100step_ordered_ddp_20261130b/RESULTS.md`
- `outputs/vpp2_review_fix_20261201a/RESULTS.md`

## 解决方案

### 方案 A：精度完全对齐，启用 ordered all-reduce

在 projection、训练 RNG、数据和 checkpoint 已经对齐的前提下，为 VPP2 配置与
master 一致的参数顺序，并启用 ordered all-reduce：

1. 按双方约定的 canonical parameter order 构造 gradient bucket；
2. 保证所有 rank 使用相同的 bucket 划分；
3. 按固定顺序发起 all-reduce；
4. 按原参数映射顺序将规约结果写回 gradient。

该方案已经在 8 卡、100 iter 对照中实现：

```text
loss exact:      100/100
grad norm exact: 100/100
LR exact:        100/100
```

如果验收目标是 DEV/master 的逐步完全对齐，应使用 ordered all-reduce，而不是
接受默认 DDP 下约 0.8% 的累计 loss 误差。

### 方案 B：保留显式 projection initializer

继续使用：

```text
trainer seed = 42
projection_init_checkpoint = <same six-tensor initializer>
master initialization_seed = 42
```

职责划分如下：

- trainer seed：控制 sampler 和训练随机流；
- 训练开始前的 `seed + rank` reset：对齐 noise/timestep 起点；
- projection initializer：固定 checkpoint 未覆盖的 6 个 projection tensor；
- video/action checkpoint：固定生产模型权重。

这是当前最可控、最容易复现和最适合 DEV/master 精度对比的方案。

projection initializer 解决的是 checkpoint 未覆盖参数的初值问题，ordered
all-reduce 解决的是 backward 跨 rank 浮点规约顺序问题，两者不能互相替代。

### 方案 C：composable 引入 `initialization_seed`

可以参考 master 在 composable 配置中增加 `initialization_seed`，但不建议直接复制
master 的双重职责。更清晰的实现是：

1. `initialization_seed` 只负责模型构造阶段的随机初始化；
2. 训练开始前仍使用普通 trainer seed，即 `args.seed + rank`；
3. 不让 `initialization_seed` 隐式覆盖训练 RNG；
4. 如果不加载 projection initializer，增加构造后 projection tensor checksum
   对照，确认两侧真实生成了相同权重。

如果模型构造顺序和初始化实现没有完全统一，仅增加这个配置项仍不能保证
projection 权重相同。

### 方案 D：统一两侧模型初始化实现

若目标是完全移除 projection initializer，需要同时统一：

- projection module 的创建和注册顺序；
- `reset_parameters()` 的实现；
- 初始化 dtype、device 和 generator；
- 模型构造前后的 RNG reset 时机；
- checkpoint 加载和 projection 覆盖顺序。

之后应在模型构造完成后逐 tensor 比较：

- shape；
- dtype；
- min/max/mean/std；
- SHA256 或完整 tensor checksum。

只有这些值一致后，才有理由认为可以只依赖 seed 对齐初始化。

## 不建议的做法

- 不要把相同的 `initialization_seed` 直接当作相同 projection 权重的证明。
- 不要用 8 卡结果和 4 卡结果直接逐步比较全局 loss。
- 不要仅凭 `torch.save` 文件 hash 判断 tensor 内容不同；应比较 tensor checksum。
- 不要在没有 batch/noise 捕获证据时，把 loss 为零归因于全 padding。
- 不要把默认 DDP 下约 0.8% 的误差归因于 loss 公式或 projection；控制实验已经
  表明 ordered all-reduce 可以消除该误差。

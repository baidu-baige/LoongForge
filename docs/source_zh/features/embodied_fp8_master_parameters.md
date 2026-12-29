# 具身 FP8 主权重参数

这是具身 FP8 训练的共享配置契约。FP8 支持完全由框架负责，模型源码不需要任何 FP8 代码。

- **转换目标与验证状态**来自
  `loongforge/engines/torch/fp8/model_policy.py`。一条 `FP8ModelPolicy`
  记录一个模型族已验证的目标模式，以及已用 `--fp8-param` 验证过的并行策略
  （DDP：`pi05`、`fastwam`、`xvla`、`gr00t_n1_7`；FSDP2：`pi05`、`lingbot_va`、
  `dreamzero`、`cosmos3`）。没有登记时使用模型自带的 `default_fp8_targets()`，
  再没有则转换所有满足对齐条件的标准 `nn.Linear`。未经验证的主权重组合只记录
  一条警告，不会直接报错。
- **Token 对齐**由转换后的 Linear 处理：TE FP8 GEMM 要求 token 数能被 16 整除，
  因此不满足时会先补零、输出后再裁掉，结果与不补齐的计算完全一致。
- **Checkpoint 加载**会把框架自己写出的单文件 checkpoint（包括打包的 FP8
  payload/scale 对）统一走带校验的通用加载器。模型的 `load_pretrained`
  只读取官方发布的外部格式。

```bash
--dtype bfloat16 \
--fp8 --fp8-backend te --fp8-recipe blockwise --fp8-param \
--fp8-weight-master-dtype native \
--distributed-strategy ddp --no-zero-optimizer \
--cuda-graph-impl none --save-format safetensors
```

## 计算、存储与别名

- `--fp8` 启用所选的 Linear 转换与 FP8 计算。
- 只传 `--fp8` 时保留高精度权重，在 GEMM 时在线量化。追加 `--fp8-param`
  启用 FP8 主权重存储，或用 `--no-fp8-param` 显式关闭。布尔开关不接数字。
  上述八组模型与并行策略使用相同的开关，与 `--fp8-param-gather` 无关。
- `--fp8-recipe` 覆盖后端旧版的 `--fp8-te-recipe` 或 `--fp8-torchao-recipe`。
  TE recipe 包括 `blockwise`、`tensorwise`、`delayed`、`mxfp8`；旧版 `current`
  等价于 `tensorwise`。
- TorchAO 仅支持 **tensorwise 在线 FP8**，不支持主权重存储。
- TE 主权重存储当前要求 blockwise scaling、DDP 或 FSDP2、关闭 ZeRO，并使用
  safetensors checkpoint。原生 Muon 与 DMuon 会被拒绝，因为它们的构建器绕过
  共享 master 处理，即使跳过参数校验也不行。没有提供不安全的特性开关环境变量。
- `--fp8-te-format` 用于指定 TransformerEngine 配方的 FP8 格式。
  省略时沿用配方默认值（blockwise 默认为 E4M3）。
- `--fp8-param-gather` 和 `--fp8-wgrad` 是兼容性开关，不控制具身模型的
  权重存储方式或梯度精度。

## Master 精度与初始化

- `native`：master dtype 由**训练 `--dtype`** 决定，而不是 checkpoint dtype 或
  FP8 张量的名义 dtype。BF16 训练即使预训练源是 FP32，master 也是 BF16。只有
  可训练的 FP8 权重才拥有 master，其他参数就地更新。
- `fp32`：保留现有的**所有可训练参数** FP32 master 布局。
- 在与 autocast 相同的共享 recipe 下，在 `fp8_model_init` 内初始化 TE Linear，
  再拷贝预训练值。为 master 初始化保留一份精确的量化前源值，用完即释放。TE
  构造时的随机初始化不是预训练源。
- 优化器更新 master 后，再量化回实际 FP8 权重。用反量化后的 FP8 初始化 master
  会丢失源值细节，可能丢失小更新。
- 优化器状态精度仍由后端负责。原生 Adam/AdamW 的矩随参数/master dtype 变化；
  TE FusedAdam 可能保留 FP32 矩。
- 在 FP16 native 模式下，原生 Adam/AdamW 会拒绝低于最小 FP16 次正规数的 epsilon；请使用
  `--adam-eps 1e-7` 或 FP32 master。

## DDP 初始化契约

主权重不能参与通常的 DDP 构造参数广播，因为 TE blockwise 张量不支持其中的
视图。主权重模式会自动设置公开的 DDP `init_sync=False`，并在用户请求初始化同步
时发出警告。缺少该选项的 PyTorch 构建会给出升级/改用在线 FP8 的建议而失败；
没有进程级 monkeypatch。在线 FP8 和非 FP8 的 DDP 保持各自配置的初始化。

**所有 rank 必须在包装前以相同布局加载相同的参数和 buffer。** DDP 既不会校验
形状，也不会同步初始状态。随机初始化的可训练组件需要在所有 rank 上使用相同的
种子。运行时 buffer 广播和通信钩子设置不会被改变。

## Resume 兼容性与 GR00T

旧的 native checkpoint 可能包含 FP32 master。在 BF16 native 训练下加载相同的
master 布局会把保存的 master 转成 BF16 并记录精度迁移警告：这不是之前 FP32
轨迹的逐位续跑。不兼容的 master 数量/布局会被拒绝。在 native FP8-only 与 FP32
全参数布局之间切换，可能需要只加载模型而不是恢复优化器。

GR00T 主权重运行使用共享的 eager master 适配器。主权重 CUDA graph 请求会被拒绝；
在线 FP8 的 graph 行为不变。共享的 blockwise recipe 策略同时作用于初始化、eager
autocast 和 GR00T 在线 graph 的 recipe 构造。

## 精度与吞吐

下图对比了 pi05 在 DDP 与 FSDP2 两种策略下、从同一预训练初始化出发，BF16、
online FP8、full FP8 三种模式 20 步的 action loss 轨迹与稳态吞吐。

![Pi05 FP8 loss and throughput](../../assets/images/pi05_fp8_loss_throughput.png)

每组使用 4 张卡，每卡 batch 为 8，随机种子为 42。DDP 和 FSDP2 的学习率调度不同，
只在各自策略内比较。相对 BF16 的逐步绝对相对误差均值在 DDP 下均为 0.532%，
在 FSDP2 下分别为 0.356%（在线）和 0.429%（全 FP8）。
按 BF16、在线 FP8、全 FP8 的顺序，第 3 至 20 步平均每卡吞吐在 DDP 下为
9.083、8.567、8.547 样本/秒，FSDP2 下为 6.334、5.928、5.183 样本/秒。
这些共享主机上的短跑结果仅反映训练 loss 和吞吐，不代表下游任务精度或独占卡性能。

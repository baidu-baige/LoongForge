# RoboDojo Sys2 + Sys1 局级联合训练

使用 RoboDojo 专用 OpenPI 权重、50 步动作样本和 Qwen 全参数微调时，参见[原生训练与双冻结对照](native/README.md)。下文介绍单卡 PyTorch 方案。

Stage 3 在单张 CUDA 卡上训练 Qwen2.5-VL 的语言注意力 LoRA（Sys2）和 π0.5 的动作专家与投影层（Sys1）。单组训练用 [train_joint_episode.py](train_joint_episode.py)，多组对照用 [compare_joint_episode.py](compare_joint_episode.py)。

## 1. 准备输入和环境

以下命令从 LoongForge 仓库根目录执行。原始轨迹根目录下面应有多局 Tracer v2 结果，每局包含 `result.json`、`meta.json`、`transcript.jsonl`、`trace.jsonl`、`frames/` 和 `sys1/`（manifest、步级 gzip 日志和三路视频）。转换环境需要 NumPy、OpenCV 和 Pillow；训练环境需要 LoongForge 的 π0.5 依赖、支持 `logits_to_keep` 的 Transformers Qwen2.5-VL、PEFT 和 safetensors。训练侧使用本地 HF Qwen2.5-VL-Instruct、Torch π0.5 基座和 PaliGemma tokenizer，不使用老师的 JAX/Orbax 权重。

验收环境使用 Transformers 5.3.0 及 LoongForge GPU 训练镜像。训练环境需要挂载仓库、导出数据、模型目录和可写输出目录。

```bash
export TRACE_ROOT=/path/to/tracer_v2/shards
export EXPORT_DIR=/path/to/new/distill_success
export SYS2_MODEL=/path/to/Qwen2.5-VL-3B-Instruct
export SYS1_CHECKPOINT=/path/to/pi05_base_pytorch
export SYS1_TOKENIZER=/path/to/paligemma-3b-pt-224
export NO_ALBUMENTATIONS_UPDATE=1
```

## 2. 从原始轨迹批量导出

```bash
python examples/embodied/hier_distill/export_insert_tubes.py \
  "$TRACE_ROOT" "$EXPORT_DIR" --batch --horizon 10
```

`EXPORT_DIR` 必须不存在、且在输入树之外。默认只处理成功局。纯直驱轨迹缺少 Sys1 动作段，批量导出时会在索引中记录并跳过。检查 `$EXPORT_DIR/index.json` 中的 `error` 条目和 `sys2_rows`、`sys1_rows`。每个 `episode_*` 目录包含：

- `fast_rua/decisions.jsonl` 和它引用的 PNG：每行是一条 Sys2 决策，包含工具 schema、历史和最后一轮老师答案。
- `loopengine_replay/replay.npz`：每行是一次 Sys1 RPC，输入是起点三路 RGB、指令、动作前状态，目标是实际执行的 `10×14` 绝对关节/夹爪命令。不足 10 步的行保留 `executed` 和补零，训练时排除。
- `conversion_report.json`：记录动作编码、有效步数和对齐信息。

## 3. 生成共用的分局 manifest

```bash
export MANIFEST="$EXPORT_DIR/pi05_manifest.json"
python -m examples.embodied.hier_distill.prepare_pi05_replay_manifest \
  "$EXPORT_DIR/index.json" "$MANIFEST" --val-fraction 0.2 --seed 42
```

至少需要两局成功、且含完整动作段的轨迹，才能划分 train/val。manifest 不复制图片或动作，只记录 `episode`、split、相对于 manifest 的 NPZ 路径、有效段计数和从训练集完整段拟合的 q01/q99。保留原目录布局，联合 trainer 从同一个 episode 目录读取 Sys2 和 Sys1；它只训练两侧都有监督的 train 局，不自动跑 val。若导出与训练在不同容器，挂载或复制整个 `EXPORT_DIR`，不要只复制 manifest。

## 4. 先跑一局，再训练全部训练局

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.embodied.hier_distill.train_joint_episode \
  --manifest "$MANIFEST" --sys2-model "$SYS2_MODEL" \
  --sys1-checkpoint "$SYS1_CHECKPOINT" --sys1-tokenizer "$SYS1_TOKENIZER" \
  --output-dir ./outputs/joint_smoke --max-steps 1 --no-save --verify-update
```

用 `--episode episode_XXXXX` 指定训练局。检查 `metrics.jsonl` 中的 `sys2_updated` 和 `sys1_updated` 是否均为 `true`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.embodied.hier_distill.train_joint_episode \
  --manifest "$MANIFEST" --sys2-model "$SYS2_MODEL" \
  --sys1-checkpoint "$SYS1_CHECKPOINT" --sys1-tokenizer "$SYS1_TOKENIZER" \
  --output-dir ./outputs/joint_train --backward-mode separate --epochs 3 \
  --sys2-weight 0.5 --sys1-weight 0.5 \
  --sys2-lr 2e-5 --sys1-lr 2.5e-5 --sys1-microbatch 2 --save-every 10
```

每次使用新输出目录。`--max-steps` 限制总更新次数，每局更新一次。显存紧张时可降低 `--sys1-microbatch` 或 `--sys2-max-pixels`。

两个入口默认新建 LoRA。接续 Stage 1 时，加 `--sys2-adapter "$S1_ADAPTER" --lora-rank 8`，让 `S1_ADAPTER` 指向包含 `adapter_config.json` 和 `adapter_model.safetensors` 的 PEFT 目录。使用同一 Qwen 基座，rank 按实际值填写。适配器文件只包含语言模型注意力层 Q、K、V、O 投影的 LoRA A/B 权重，alpha 为 rank 的两倍。

## 5. 读 loss 和权重产物

每局的目标为 `episode_loss = sys2_weight × sys2_loss + sys1_weight × sys1_loss`。两个权重默认均为 0.5。默认的 `episode` 聚合方式对 Sys2 有效回答的目标 token 平均交叉熵，对 Sys1 所有完整动作段的 10 × 14 个元素平均流匹配误差。

| `--backward-mode` | 反向传播时机 | 显存和计算 |
|---|---|---|
| `separate`（默认） | 每条决策、每个偏好对、每个动作小批次分别加权反向，累积梯度 | 逐项释放计算图 |
| `joint` | 汇总整局加权损失，调用一次 `backward()` | 保留整局输入，反向时重算激活并复用前向噪声，长轨迹可能占用更多显存 |

两种方式都对 Sys2、Sys1 分别按范数 1.0 裁剪，再调用一次 `optimizer.step()`。Sys1 使用录制指令，梯度不会穿过工具调用传给 Sys2。两种方式的目标相同，混合精度下梯度累加顺序可能导致数值差异。

- 默认最后另存一个 `step-XXXXXX/`；`--save-every N` 增加周期保存，`--no-save` 禁用权重导出。目录包含 `sys2_adapter/`（与原 Qwen 基座一起加载）、`sys1_trainable.safetensors`（先按相同配置加载原 Torch π0.5，再向 `PI05Policy` 加载训练参数）和 `recipe.json`（命令参数与归一化统计）。这些是权重增量，不能用于恢复 optimizer 或 sampler 的进度；原始基座需保留。

下游加载时，Sys2 用 `PeftModel.from_pretrained(qwen_base, step_dir / "sys2_adapter")`，工具调用沿用训练模板。Sys1 先按本脚本配置初始化 `PI05Policy` 并调用 `policy.model.load_pretrained(base_path)`，再用 `policy.load_state_dict(load_file(step_dir / "sys1_trainable.safetensors"), strict=False)` 加载增量；只应缺少没保存的冻结参数，不应有 unexpected keys。推理端需沿用 `recipe.json` 的动作统计做反归一化，输出仍是 14 维绝对关节/夹爪命令，不做 delta 还原。

## 6. 按决策轮聚合的对照实验

原命令默认使用 `--loss-reduction episode`。只改为 `--loss-reduction turn` 即可在同一份 manifest 上比较两种目标。每个输出目录需唯一。若训练集某列的 q01 和 q99 在 float32 下相等，新版 manifest 构建器对该列改用训练集的最小值、最大值。已有 manifest 不会自动更新，比较两种模式时应共用同一版统计。

- Sys2 对每个决策的最后回答先取有效 token 平均交叉熵，再按决策求平均。
- Sys1 用 conversion_report.json 中 handoffs 的原始 replay_span 关联动作，在每次 vla_act 内求完整 RPC 的平均 flow matching 误差，再按有完整动作的调用求平均。短段只保留原始索引。非 vla_act 工具及无有效 RPC 的轮次只参与 Sys2。
- 仍然每局一次 optimizer.step()。两个分支独立归一化和裁剪。使用记录指令，两个模型之间没有跨工具的梯度。按轮结果与默认模式的 loss 口径不同，比较时用固定验证集和相同仿真初态。

可选的 `--turn-weights PATH` 适用于 turn 和 source 模式，文件为以训练集 decisions.jsonl 中的完整 id 为键的 JSON 对象。每个值允许包含 sys2、sys1 中的一个或两个字段。浮点权重范围为 [0, 1]，缺省为 1，0 跳过该轮对应标签。两个分支分别除以本局各自的有效权重和，每局每侧至少保留一项正权重。只给 vla_act 提供 sys1 权重。一个例子如下。

```json
{"robodojo/precision/insert_tubes/ep00027/t001": {"sys2": 1.0, "sys1": 0.5}}
```

示例仅说明格式，不代表此轮应降权。执行失败需先区分调度、执行、外部异常，不能由分数未变推断错误。未使用权重时无需额外文件。权重应绑定当前导出的数据版本，重导后核对 id。此功能不提供在线反馈或自动标注。日志的 sys2_rows 和 sys1_rows 只计入实际监督的样本，turn 模式的 sys1_turns 记录参与更新的调用数。

## 7. 按来源加权普通动作、纠偏和交接

使用新的成功局导出目录，保留可访问的原始轨迹。执行以下命令生成额外的索引和监督。额外文件按局生成，已存在时停止，恢复运行时可针对未处理的局使用单独的 index 文件。选定划分后固定该 manifest 做所有对照，训练集的完整 VLA 和纠偏动作一起拟合归一化统计，验证集不参与。

```bash
export MANIFEST="$EXPORT_DIR/source_manifest.json"
python -m examples.embodied.hier_distill.prepare_recovery "$EXPORT_DIR/index.json"
python -m examples.embodied.hier_distill.prepare_pi05_replay_manifest \
  "$EXPORT_DIR/index.json" "$MANIFEST" --val-fraction 0.2 --seed 11 --with-recovery
python -m examples.embodied.hier_distill.train_joint_episode \
  --manifest "$MANIFEST" --sys2-model "$SYS2_MODEL" \
  --sys1-checkpoint "$SYS1_CHECKPOINT" --sys1-tokenizer "$SYS1_TOKENIZER" \
  --output-dir ./outputs/source_trial --epochs 1 --verify-update \
  --loss-reduction source --sys1-mix 0.7 0.2 0.1
```

三类目标都沿用 π0.5 原生 flow matching，使用实际动作之前的图像和关节状态，监督后续 10 个 25 Hz 的绝对 joint14 命令。按局使用以下分组。

| 组 | 取样范围 | 先做组内平均 |
|---|---|---|
| normal | 完整 VLA 动作段，移除被标记为交接的首段 | 每次调用内先平均，再按调用平均 |
| recovery | VLA 因 chunk_budget 或 contact_stall 结束后，教师连续 move_eef 干预且有局部进展 | 每次干预内先平均，再按干预平均 |
| handoff | 干预后沿相同指令继续执行且有进展的 vla_act 的首个完整 RPC | 每次合格交接一段 |

- 允许中间有零动作的 locate。每次干预要求所有运动达到目标或成功，无回退。最后一个运动取得进展，或者紧接着的同指令 VLA 有进展，才保留该干预。局部进展按工具调用结束时的增分或成功判定。第一段不足 10 步时跳过交接。这个标注只能作为局部代理信号，无法证明干预必要或首段导致后续成功。
- 从干预结束点倒推不重叠的完整窗口，丢弃不足 10 步的前缀，标签可跨同一连续干预内的运动调用。沿用干预前 VLA 的实际任务指令。教师动作说明和未来图像不作为输入。请检查每局 loopengine_replay/recovery.json 中的指令、时间区间、局部证据和过滤原因。额外图像、状态和命令保存在同目录 recovery.npz。
- 默认系数为 0.7、0.2、0.1。每局只对有有效监督、系数为正的组重新归一化。没有交接时为 7/9、2/9、0。只有普通动作时为 1、0、0。分组后置零会移除该组，普通组不会重新计入交接首段。对照原始全量 VLA 可用 turn 模式。
- 可传 --turn-weights 改变组内 VLA 调用的相对权重，normal 与 handoff 分别归一化，recovery 仍按干预等权。日志中各组的 *_rows、*_weight 和 *_loss 分别记录实际训练段数、局内系数和组内平均误差。无监督的组记为 null。source 模式的 sys1_turns 统计参与的组内单元数，包括干预，同一次 VLA 可以拆成交接和普通两部分。
- Sys2 的 CE 沿用按轮平均。两种反向方式均支持按来源加权。离线记录的动作只更新 Sys1。三类系数是实验初值，调参时同时查看普通任务和纠偏任务的固定验证集指标。

## 8. 可选同状态偏好训练

只有经执行对照或人工审核的同状态候选才适用。保持执行器、初态、历史、后续策略和预算一致，无法判断或持平时跳过。给训练命令加 `--preferences pairs.jsonl --pref-weight 0.1 --dpo-beta 0.1`。缺省不开启。每行须有以下四个字段，且一个训练决策最多一对。

| 字段 | 内容 |
|---|---|
| id | 训练集 decisions.jsonl 中的决策 id |
| state_sha256 | 用 preference.state_sha256(row, decisions.root) 计算的工具、前文和图像文件摘要 |
| chosen | 该决策最后一个 assistant 的原始 tool_calls[0].function，只有 name 和 arguments |
| rejected | 同一输入下经审核的另一个工具调用，格式与 chosen 相同，工具必须在可用列表中 |

代码复用同一条历史及同一批图像，只替换末轮工具调用。要求已录制的纯工具回答是优选项，以兼容 CE。摘要能检查标签绑定的输入有没有改变，不能验证候选执行质量。被屏蔽的决策、跨划分 id、重复或相同回答均拒绝。

对最后回答和结束符求条件 log 概率之和。令 Δ 为优选与次选的对数概率之差。冻结参考为 `--sys2-model` 指定的 Qwen 基座。计算参考概率时关闭 LoRA 并使用 `no_grad`。通过 `--sys2-adapter` 加载的 Stage 1 权重只用于待训练模型。每局对有效对的 `-logsigmoid(beta * (Δpolicy - Δref))` 求均值。Sys2 目标为 `sys2_ce + pref_weight * preference_loss`，每对实际参与反传，只更新 Sys2。没有偏好对的局仍按 CE 更新，日志中 preference_pairs 为 0，preference_loss 为 null。单路径轨迹无法直接给出这个偏好标签。

## 9. 多工具轨迹和外部验证集

当同一条 assistant 回复包含多个工具调用，或含有无需蒸馏的推理文本时，两批导出都加 `--tool-only`。导出会从上下文和监督中移除 assistant 正文和推理字段，保留有序调用和工具结果。每条回复只产生一个决策，最多允许一次 vla_act。无论是否启用 `--tool-only`，任一调用返回 error、refused、localization_failed 或 policy_error 时，联合训练跳过整个回答的 CE，后续回答仍可看到这轮历史。参数错误可能发生在第一次 RPC 之前，这种调用对应空动作区间。检查 conversion_report.json 的 trace_rows（工具次数）、sys2_rows（含被屏蔽的回答）和 handoffs 中的 decision_index（对应回答，从 0 开始）。这里的 handoffs 是调用映射，不代表全部符合第 7 节的交接条件。

若验证轨迹来自独立采集，使用两个新目录分别导出。以下示例沿用前文环境变量，另设 `VAL_ROOT` 和 `VAL_EXPORT` 指向独立的原始目录与导出目录。

```bash
python -m examples.embodied.hier_distill.export_insert_tubes "$TRACE_ROOT" "$EXPORT_DIR" --batch --tool-only
python -m examples.embodied.hier_distill.export_insert_tubes "$VAL_ROOT" "$VAL_EXPORT" --batch --tool-only
for dir in "$EXPORT_DIR" "$VAL_EXPORT"; do
  python -m examples.embodied.hier_distill.prepare_recovery "$dir/index.json"
done
python -m examples.embodied.hier_distill.prepare_pi05_replay_manifest \
  "$EXPORT_DIR/index.json" "$EXPORT_DIR/source_manifest.json" \
  --val-index "$VAL_EXPORT/index.json" --with-recovery
```

指定 `--val-index` 后，用两个索引直接划分，忽略随机抽取比例。验证局 ID 带有 `val/` 前缀，两个索引不能重复引用同一原始路径或导出文件。复制过的同一轨迹仍需调用方核对。检查每个 index 的导出错误以及两侧实际可用局数，只有训练侧参与归一化。该选项只负责划分数据，训练命令不会自动跑验证。

长历史可在联合训练命令加 `--history-observations 4`，保留系统消息、首个用户交互块和含当前观测的最近三个块。以 user 消息为分界，块内的工具调用和回复一起保留。该参数下限为 2，默认保留全部历史。偏好样本的输入摘要需使用同样的历史设置。

## 10. 对照损失和反向方式

使用第 7 或第 9 节生成的 `source_manifest.json`，其中需同时包含训练局和验证局。以下命令固定按轮平均，从相同权重出发，对比分别反向和联合反向。

```bash
python -m examples.embodied.hier_distill.compare_joint_episode \
  --manifest "$EXPORT_DIR/source_manifest.json" --sys2-model "$SYS2_MODEL" \
  --sys1-checkpoint "$SYS1_CHECKPOINT" --sys1-tokenizer "$SYS1_TOKENIZER" \
  --output-dir ./outputs/paired_sft --arms turn --backward-mode separate joint \
  --seed 42 --sys1-microbatch 4 --history-observations 4 --sys2-max-pixels 50176
```

| 要比较的内容 | 参数 |
|---|---|
| 整局平均、按轮平均、按来源加权 | `--arms episode turn recovery` |
| 三种损失各跑两种反向方式，共六组 | `--arms episode turn recovery --backward-mode separate joint` |
| 仅调整 `recovery` 组的普通、纠偏、交接权重 | `--arms recovery --sys1-mix 0.7 0.2 0.1` |

对照入口的 `recovery` 默认使用 `0.7 0.2 0`。交接首段从普通组移出，权重为零时不参与训练。若某局只剩零权重的动作，脚本会在加载模型前报错。单组入口的 `--loss-reduction source` 默认使用 `0.7 0.2 0.1`，复现时请显式对齐。

每组重置参数和 AdamW 状态，复用训练顺序、逐步随机种子及验证噪声。两入口均可设置 `--epochs`（默认 1）、`--max-steps`、`--sys2-lr`、`--sys1-lr`、`--sys2-weight`、`--sys1-weight`、`--lora-rank` 和第 8 节的偏好参数。

- `results.jsonl` 中 `init` 是训练前的共用验证结果。按 `tag` 和 `backward_mode` 找到各组的训练和验证记录。
- 同时跑两种反向方式时，权重和 `recipe.json` 保存到 `<反向方式>/<组名>/step-XXXXXX/`。只跑一种时沿用 `<组名>/step-XXXXXX/`。
- `val` 记录每局的 Sys2 回答平均交叉熵及各动作来源的 Sys1 平均误差（噪声种子 701 至 704）。`episode_mean` 只对有该项监督的局取平均。任务得分和成功率需另跑闭环仿真。

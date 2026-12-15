# RoboDojo Sys2 + Sys1 局级联合训练

首版使用单张 CUDA 卡、一个 PyTorch 进程和一个 `JointEpisodeTrainer`。Sys2 是 Transformers 的 Qwen2.5-VL（训练语言 attention 的 LoRA），Sys1 是 LoongForge 原生 π0.5（训练 action expert 和动作相关投影）。不启动两套独立 trainer，也不需要先打包 WebDataset。

## 1. 准备输入和环境

以下命令从 LoongForge 仓库根目录执行。原始轨迹根目录下面应有多局 Tracer v2 结果，每局包含 `result.json`、`meta.json`、`transcript.jsonl`、`trace.jsonl`、`frames/` 和 `sys1/`（manifest、步级 gzip 日志和三路视频）。转换环境需要 NumPy、OpenCV 和 Pillow；训练环境需要 LoongForge 的 π0.5 依赖、支持 `logits_to_keep` 的 Transformers Qwen2.5-VL、PEFT 和 safetensors。训练侧使用本地 HF Qwen2.5-VL-Instruct、Torch π0.5 基座和 PaliGemma tokenizer，不使用老师的 JAX/Orbax 权重。

验收环境使用 Transformers 5.3.0 和 LoongForge GPU 镜像 `iregistry.baidu-int.com/hac_test/loongforge:ubuntu24.04-cu13.3-torch2.13.0a0-py312_v0.2.2_release`；命令在训练环境内执行时，需要同时挂载仓库、导出数据、模型目录和可写输出目录。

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

`EXPORT_DIR` 必须不存在、且在输入树之外。默认只导出成功局。检查 `$EXPORT_DIR/index.json` 中的 `error` 条目和 `sys2_rows`、`sys1_rows`。每个 `episode_*` 目录包含：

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

加 `--episode episode_XXXXX` 可指定 manifest 里的某个 train 局；真实验收批里的 `insert_tubes/init0` 对应 `episode_00027`，其他批次以 `index.json` 为准。它应产出一条 `metrics.jsonl`，包含 `sys2_rows=2`、`sys1_rows=30`、`sys1_action_elements=4200`，以及 `sys2_updated=true`、`sys1_updated=true`。默认两个分支各乘 0.5，`episode_loss` 应等于 `0.5*sys2_loss + 0.5*sys1_loss`。

单卡真实权重验收：该局的 Sys2 有效 token 数为 72，Sys2 loss `0.308039`，Sys1 loss `0.333525`，联合 loss `0.320782`；一次更新后 Qwen LoRA 和 π0.5 动作投影参数都变了。这是链路验收，不是模型效果指标。

```bash
CUDA_VISIBLE_DEVICES=0 python -m examples.embodied.hier_distill.train_joint_episode \
  --manifest "$MANIFEST" --sys2-model "$SYS2_MODEL" \
  --sys1-checkpoint "$SYS1_CHECKPOINT" --sys1-tokenizer "$SYS1_TOKENIZER" \
  --output-dir ./outputs/joint_train --epochs 3 \
  --sys2-weight 0.5 --sys1-weight 0.5 \
  --sys2-lr 2e-5 --sys1-lr 2.5e-5 --sys1-microbatch 2 --save-every 10
```

输出目录每次必须是新目录。每 epoch 按种子洗牌；`--max-steps` 数的是局级更新，不是动作步。显存紧张时可将 `--sys1-microbatch` 改为 1，或降低 `--sys2-max-pixels`（单图像素预算）。当前仅支持单进程单卡，不要用多进程 `torchrun` 启动。

## 5. 读 loss 和权重产物

- `get_batch()` 返回一个 episode 的两侧样本引用。Sys2 逐决策前向，只监督最后 assistant 的工具调用和结束符；交叉熵总和除以整局有效目标 token 数。Sys1 分 microbatch 前向，原生 π0.5 flow-matching 误差总和除以整局完整段的有效动作元素数（完整段数 × 10 × 14）。
- 每个 microbatch 反传前已经乘本分支权重并除以整局分母。两侧全部完成才执行一次 `optimizer.step()`，产出一个局级 `episode_loss`。不把两个分支的标签拼接，也不让动作 loss 穿过 `vla_act`；Sys1 用录制时的实际指令，不执行当前 Qwen 新生成的指令。
- 两个模型用独立的优化器参数组、学习率和梯度裁剪。loss 权重定义目标值及裁剪前的梯度缩放，不等同于 AdamW 两侧参数更新量的比例。
- 默认最后另存一个 `step-XXXXXX/`；`--save-every N` 增加周期保存，`--no-save` 禁用权重导出。目录包含 `sys2_adapter/`（与原 Qwen 基座一起加载）、`sys1_trainable.safetensors`（先按相同配置加载原 Torch π0.5，再向 `PI05Policy` 加载训练参数）和 `recipe.json`（命令参数与归一化统计）。这些是权重增量，不能用于恢复 optimizer 或 sampler 的进度；原始基座需保留。

下游加载时，Sys2 用 `PeftModel.from_pretrained(qwen_base, step_dir / "sys2_adapter")`，工具调用沿用训练模板。Sys1 先按本脚本配置初始化 `PI05Policy` 并调用 `policy.model.load_pretrained(base_path)`，再用 `policy.load_state_dict(load_file(step_dir / "sys1_trainable.safetensors"), strict=False)` 加载增量；只应缺少没保存的冻结参数，不应有 unexpected keys。推理端需沿用 `recipe.json` 的动作统计做反归一化，输出仍是 14 维绝对关节/夹爪命令，不做 delta 还原。

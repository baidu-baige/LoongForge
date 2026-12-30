# RoboDojo 原生 π0.5 与 Qwen2.5-VL 联训

从 Tracer v2 轨迹训练 Sys2 决策模型和 Sys1 动作模型。Sys1 加载采集时的 RoboDojo 专用 OpenPI 检查点及其归一化参数。这里的动作预测长度为 50 步。[单卡 PyTorch 方案](../JOINT_TRAINING.md)使用另一种检查点格式。

## 环境

从仓库根目录执行。Sys2 需要 PyTorch、支持 `logits_to_keep` 的 Transformers 和本地 Qwen2.5-VL 模型。LoRA 还需 PEFT 和 safetensors。Sys1 使用 RoboDojo 的 XPolicyLab、OpenPI、JAX、Flax 和 Optax 环境，需提前准备 PaliGemma tokenizer。两个进程可在不同容器中运行，数据和输出目录需挂载到相同的绝对路径。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
H=examples/embodied/hier_distill
N="$H/native"
RAW=/path/to/tracer_v2
RUN=/path/to/new_run
QWEN=/path/to/Qwen2.5-VL-3B-Instruct
PI05=/path/to/robodojo_pi05/checkpoint  # 包含 params/ 和 assets/
PLAN="$RUN/paired/plan.json"
mkdir -p "$RUN"
```

## 数据转换

在装有 NumPy、Pillow 和 OpenCV 的环境执行。每次使用新的输出目录。检查两个索引中的 `error` 字段，确认符合预期的成功局均已导出。

```bash
python "$H/export_insert_tubes.py" "$RAW" "$RUN/decisions" --batch --tool-only --decisions-only
python "$H/export_insert_tubes.py" "$RAW" "$RUN/replay" --batch --tool-only
python "$N/plan.py" --index "$RUN/replay/index.json" --output-dir "$RUN/paired"
```

- Stage 1 用 `decisions/index.json`，包含纯直驱局。每轮仅对最后一条有效回答计算交叉熵。失败调用保留在历史中。
- Stage 2 和 3 用同一份 [plan.json 生成逻辑](plan.py)。每局在同一次 `vla_act` 内选取至多 3 个连续 50 步的动作样本，样本间允许重叠。没有完整样本的局跳过。生成计划时仍需读取原始轨迹。
- Stage 3 还使用[满足进展条件的纠偏动作](../prepare_recovery.py)。按每次 `move_eef` 单独切分，保留前一次 `vla_act` 的指令。短段重复最后一个动作补齐，补齐步不计损失。

## 单独微调

```bash
# Stage 1，Sys2 全参数。加 --lora-rank 8 可改为训练 LoRA。
python "$N/sys2.py" --mode standalone --model "$QWEN" \
  --index "$RUN/decisions/index.json" --output-dir "$RUN/stage1"

# Stage 2，Sys1 动作输出层的前 14 个通道
python "$N/sys1.py" --mode standalone --checkpoint "$PI05" \
  --plan "$PLAN" --output-dir "$RUN/stage2"
```

Stage 1 默认每批 8 条回答，学习率 2e-6。可用 `--split` 指定索引中从 0 开始的记录位置，例如 `{"train":[0,2],"val":[1]}`。不传时使用所有成功导出记录。Stage 2 默认每批 8 个普通动作样本，学习率 1e-5。全参数训练显存不足时可用 `--offload-moments` 把 AdamW 状态放到主机内存，3B 模型约需额外 30 GB。

## Stage 3 与双冻结对照

在各自的环境中分别启动以下两个进程，各用一张可用 GPU。在两个终端设置相同的变量、模式、计划和输出目录。以下为第 3 组。

```bash
# Sys1
CUDA_VISIBLE_DEVICES=0 python "$N/sys1.py" --mode joint --plan "$PLAN" \
  --checkpoint "$PI05" --action-head "$RUN/stage2/sys1/native.npz" \
  --sys1-mix 0.7 0.2 --output-dir "$RUN/group3"

# Sys2
CUDA_VISIBLE_DEVICES=1 python "$N/sys2.py" --mode joint --plan "$PLAN" \
  --model "$RUN/stage1/sys2/model" --output-dir "$RUN/group3"
```

| 组别 | 两端模式 | Sys2 初始权重 | Sys1 初始权重 |
|---|---|---|---|
| 1 | joint | Stage 1 全参数模型 | 专用 π0.5，省略 `--action-head` |
| 2 | joint | `--model "$QWEN" --adapter "$ADAPTER"` | 专用 π0.5 + Stage 2 动作层 |
| 3 | joint | Stage 1 全参数模型 | 专用 π0.5 + Stage 2 动作层 |
| 双冻结 | frozen | `--model "$QWEN"` | 专用 π0.5，省略 `--action-head` |

每组使用独立的输出目录。第 2 组的 `ADAPTER` 指向已有的 Qwen 语言注意力 LoRA 目录。两边加 `--limit 1` 可以先验证一局。双冻结组仅计算损失，评测时直接加载输入权重。

- Sys2 按轮平均交叉熵，默认保留首轮和最近三轮观测，学习率 1e-6。此入口不计算偏好损失。
- Sys1 对每个动作样本的有效步平均流匹配误差，再按普通和纠偏两类分别平均。`--sys1-mix` 默认权重为 0.7 和 0.2，仅对当局存在的类型归一化。学习率 1e-5。
- 每局计算 `joint_loss = 0.5 × sys2_loss + 0.5 × sys1_loss`。两边可同步指定 `--sys2-weight` 和 `--sys1-weight`。PyTorch 与 JAX 分别计算加权梯度，录制指令不传递梯度。两边核对局编号后各更新一次，完成后才写入 `joint.jsonl`。

两边都生成 `complete.json` 且没有 `ABORT` 才表示运行成功。训练产物为 `sys1/native.npz` 和 `sys2/model/` 或 `sys2/adapter/`。用[闭环仿真](EVALUATION.md)在相同任务和初始状态下比较原始权重、联训前和联训后的成功率与均分。

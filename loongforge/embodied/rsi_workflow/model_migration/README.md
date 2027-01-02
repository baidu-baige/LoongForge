# Model migration RSI

An RSI-style workflow for adapting a model into LoongForge and then proving
numerical parity.

- `skills/model-adaptation/` — port BASE → TRANSPLANT (dataset/sampling, network,
  trainer).
- `skills/precision-alignment/` — prove loss/gradient/LR parity step by step.
- `core/` — the scheduler: invocation parsing, preflight, dataset flatten,
  skill execution, structural/parity gates, reports. See
  [core/README.md](core/README.md).

Quick start:

```bash
# 任务
使用 RSI 调度器完成一次模型迁移 + 精度对齐。
RSI 位于 /workspace/LoongForge/loongforge/embodied/rsi_workflow/model_migration，
你只负责按下面的参数驱动它执行，不要手工重写迁移逻辑。

# 参数（按需修改）
model            = giga-brain0.7
base_path        = /workspace/giga-brain-0、/workspace/giga-datasets、/workspace/giga-models、/workspace/giga-train
transplant_path  = /workspace/LoongForge
landing_dir      = loongforge/embodied
scope            = all
base_log_dir     = /workspace/tmp/base_log
transplant_log_dir = /workspace/tmp/transplant_log
run_id           = giga-brain07-parity
run_root         = /workspace/tmp/transplant_log/rsi/giga_brain07/giga-brain07-parity
# 可选：已有 port profile 时填这里；留空则走“现场生成”
spec_path        =

# 执行要求
工作目录：/workspace/LoongForge

## 情况 A：spec_path 已填
直接执行：

python -m loongforge.embodied.rsi_workflow.model_migration.core run \
"使用skill:model-adaptation对<model>进行模型移植，
base_path = <base_path>
transplant_path = <transplant_path>
landing_dir = <landing_dir>
scope = <scope>
base_log_dir = <base_log_dir>
transplant_log_dir = <transplant_log_dir>" \
--agent builtin \
--spec-path <spec_path> \
--run-id <run_id> \
--run-root <run_root>

## 情况 B：spec_path 为空（现场生成 port profile）
1) 先让 RSI 生成交接提示：

python -m loongforge.embodied.rsi_workflow.model_migration.core synth \
"使用skill:model-adaptation对<model>进行模型移植，
base_path = <base_path>
transplant_path = <transplant_path>
landing_dir = <landing_dir>
scope = <scope>
base_log_dir = <base_log_dir>
transplant_log_dir = <transplant_log_dir>" \
--out loongforge/embodied/rsi_workflow/model_migration/temp/<run_id>

2) 读取 <out>/SYNTHESIS.md，按里面的契约在 <out> 下写出：
   spec.json、generator.py（def generate(ctx)）、probe.py（def probe(ctx)）。
   契约要点：
   - generate(ctx) 返回 {status, summary, changed_files, registration, contract, errors}
   - probe(ctx) 返回 {status, step1:{loss_rel_diff,max_grad_rel_diff,grad_tensors_compared}, finite}
   - ctx 提供 model/slug/base_paths/transplant/landing/dataset_dir/run_dir/日志目录/spec
   - 只写 <out>；不要写 BASE、skills 或 RSI 的 core 目录

3) 用生成的 profile 执行迁移：

python -m loongforge.embodied.rsi_workflow.model_migration.core run \
"使用skill:model-adaptation对<model>进行模型移植，
base_path = <base_path>
transplant_path = <transplant_path>
landing_dir = <landing_dir>
scope = <scope>
base_log_dir = <base_log_dir>
transplant_log_dir = <transplant_log_dir>" \
--agent builtin \
--spec-path loongforge/embodied/rsi_workflow/model_migration/temp/<run_id>/spec.json \
--run-id <run_id> \
--run-root <run_root>

# 验收（必须逐项检查后再汇报）
1. RSI 最终状态是 PASS；查看 <run_root>/RSI_REPORT.md 的 Stages / Gates 表。
2. 两个 artifact 存在且 status=pass：
   <run_root>/artifacts/model-adaptation.json
   <run_root>/artifacts/precision-alignment.json
3. 迁移产物存在且可编译：
   loongforge/embodied/model/<slug>/
   loongforge/embodied/data/datasets/<slug>/
   configs/models/embodied/<slug>.yaml
   examples/embodied/<slug>/
4. temp 已清空：loongforge/embodied/rsi_workflow/model_migration/temp 下没有残留。
5. 没有在 loongforge/embodied/rsi_workflow/ 下新增任何模型相关信息。

# 汇报格式
- 最终状态（PASS/FAIL/BLOCKED）
- 各 stage 与关键 gate 结果
- 精度结果：parity（bitwise/band）、loss_rel、grad_rel、比较的梯度张量数
- 生成/修改的文件数
- temp 是否已清理
- 失败时贴出：失败 gate 名、对应日志路径（<run_root>/logs/*.log）

# 硬性约束
- BASE 四个仓库只读，不得写入。
- 不得修改 loongforge/embodied/rsi_workflow/model_migration/skills/。
- 不得把模型相关代码或配置写进 loongforge/embodied/rsi_workflow/。
- 迁移结束（成功或失败）后 temp 必须清空；若未清空，先清理再汇报。
```

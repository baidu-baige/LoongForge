# 从 Tracer v2 轨迹导出蒸馏数据

这里蒸馏的是老师实际做出的工具选择和实际发给环境的动作，不需要复现 LoopEngine 的相对反馈训练。以下命令均从 LoongForge 仓库根目录执行；原始轨迹、导出数据和模型不包含在示例中，请自行提供，并按本地目录布局替换示例路径。

## 导出

在能读取原始结果目录且已安装 NumPy、OpenCV、Pillow 的 Python 环境运行。输出目录必须不存在，且不能位于输入目录下。

```bash
python examples/embodied/hier_distill/export_insert_tubes.py \
  ./tracer_runs/shards ./distill_success --batch
```

批量模式默认只导出整局成功的轨迹。`index.json` 列出来源、产物、样本数或错误；每个 `episode_*` 目录有 `fast_rua/decisions.jsonl`、相对路径引用的 PNG、`loopengine_replay/replay.npz` 和转换报告。`--horizon` 默认 10，表示导出宽度，不代表老师完整预测长度；设得比已执行段短会报错。

后续冒烟检查使用 `insert_tubes/init0` 的单局产物。将输入替换为该局的实际目录，不带 `--batch`：

```bash
python examples/embodied/hier_distill/export_insert_tubes.py \
  ./tracer_runs/insert_tubes/init0 ./insert_tubes_init0_export
```

## 喂给我们自己的模型

- **Sys2**：每行用 `tools`、`messages[:-1]` 和对应图片作输入，`messages[-1]` 作唯一监督目标。目标模型必须支持轨迹中的工具 schema，例如 `vla_act` 和 `move_eef`。使用我们模型自己的 chat template 并检查历史不算 loss。批量读取时保留每个 JSONL 自己的图片根目录；若合并 JSONL，要重写图路径，避免不同局的 `frames/0000_*.png` 冲突。
- **Sys1**：以 `replay.npz` 的一行为一条决策样本。三路 RGB、`state[i]`、`prompt[i]` 作为观测；`actions[i, :executed[i]]` 是老师实际执行的双臂绝对关节命令。脚本只把 `vla_act` 段导出为 Sys1 标签；`move_eef` 仍是 Sys2 标签和历史。由目标训练 loader 做图像预处理、动作编码和归一化。若目标直接预测 RoboDojo 绝对关节命令，不要额外做差分。固定长度训练要屏蔽尾部补零；不支持 mask 的训练器只能取符合其完整长度要求的段。
- **划分**：先按 `index.json` 里的 episode 划分训练/验证，再分别读两份数据，同一局不能跨集合。分数只用于离线选样和检查，不是任一模型的预测标签。

导出脚本负责校验数据和对齐，不启动训练，也不验证任意目标 checkpoint 的 processor 或动作接口。安装 PyTorch 和 Transformers 后，可用本地的 Sys2、Sys1 processor 跑两路 CPU DataLoader 冒烟检查，不加载模型权重：

```bash
python examples/embodied/hier_distill/get_distill_batch.py ./insert_tubes_init0_export \
  --sys2-processor ./models/sys2-processor --sys1-processor ./models/sys1-processor
```

例如，对 `insert_tubes/init0` 的产物，Sys1 从零开始的第 16 行是第二次接管的首个 RPC：

```python
import numpy as np

with np.load('insert_tubes_init0_export/loopengine_replay/replay.npz', allow_pickle=False) as data:
    i = 16
    observation = {
        'images': {name: data[f'{name}_image'][i] for name in ('head', 'left_wrist', 'right_wrist')},
        'state': data['state'][i],
        'instruction': str(data['prompt'][i]),
    }
    actions = data['actions'][i]   # [导出 horizon, 14]
    valid = np.arange(len(actions)) < data['executed'][i]
```

实际 loader 可在打开每个分片时缓存使用的列，不必为每条样本重复解压 `.npz`。

## LoongForge Qwen Sys2 数据接入

使用现有 `chat_mix` WebDataset / Energon 入口。将每条 `messages[].content` 的多模态列表映射为字符串：文本原样保留，图块原位置替换为 `<image>`；保留行级 `images` 的顺序和 `tools`、`tool_calls`。然后用 LoongForge 的 `tools/vlm_data_preprocess/convert_to_webdataset.py --sample_type chat_mix --media image` 打包。使用支持工具调用和 generation 区间的渲染器，并开启 `--history-mask-loss`。不能用会丢弃结构化工具调用的纯图文模板。

在包含 LoongForge、Loong-Megatron 和 `jq`，且可使用 CUDA 的训练环境执行：

```bash
bash examples/embodied/hier_distill/run_qwen_sys2_smoke.sh . \
  ./models/Qwen2.5-VL-3B-Instruct \
  ./insert_tubes_init0_export/fast_rua
```

脚本选取 `insert_tubes/init0` 的第二次决策，保留六张图和真实工具调用。沿用 Qwen2.5-VL 图像插件，使用支持工具调用的渲染器。`DISTILL_NATIVE_BATCH` 来自原生训练器的 batch，检查只有第二次调用受监督。该脚本只尝试一步，不保存 checkpoint。

冒烟环境可用 `DISTILL_VISION_SDPA=1`：仅当 Transformer Engine 对无掩码的 `thd` 自注意力拒绝选择后端时，按原 `cu_seqlens` 分段，改用 PyTorch SDPA。它不改变数据或标签，不作为正式训练的默认后端。若只看到 `DISTILL_NATIVE_BATCH`、没有训练迭代日志，表示数据已接通，但优化器步骤尚未验证。

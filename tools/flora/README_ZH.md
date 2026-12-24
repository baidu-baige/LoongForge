# FLORA 编排接入层

本工具是 LoongForge 侧的
[NVIDIA FLORA](https://github.com/NVlabs/Flora) 接入层，负责统一数据清单、
规划任务、分阶段运行 TempSeg/Captioner，并调用上游 Outcome/Dense Rewarder
命令行。上游仓库与模型加载实现保持独立，不在本目录复制或修改。

## 目录结构

```text
flora/
├── adapters/         数据清单适配器
├── contracts/        上游标注与 Rewarder 任务协议
├── steps/            配置、推理、调度与校验
├── tests/            仅依赖 CPU 的测试
├── cli.py            命令行入口
├── pipeline.py       计划生成与高层编排
└── requirements.txt  本地编排层依赖说明
```

## 依赖与环境

本地编排层仅使用 Python 标准库，`requirements.txt` 中没有第三方依赖。本工具
调用了上游的内部函数，因此固定到已验证的 NVlabs/Flora commit
`8a75bf46f9181848ba8c022bcef40eb69e3d5a05`。上游目录不在该 commit 或改动过
受跟踪文件时，`doctor`、`run-annotation` 和 `run-score --execute` 会直接报错。
按上游 `AGENTS.md` 安装上游仓库和两个独立环境（二者固定了不同版本的
PyTorch/vLLM）：

```bash
git clone https://github.com/NVlabs/Flora.git /path/to/flora-workspace/repo
cd /path/to/flora-workspace/repo
git checkout 8a75bf46f9181848ba8c022bcef40eb69e3d5a05
python3.12 -m venv .venv-annotation
.venv-annotation/bin/pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv-annotation/bin/pip install -r captioner/batch_utils/requirements.txt
python3.12 -m venv .venv-rewarder
.venv-rewarder/bin/pip install -r rewarder/batch_utils/requirements.txt
```

Rewarder 首次运行会编译 Triton kernel，需要 C 编译器和 Python 3.12 头文件。
没有完整 CUDA toolkit 时，vLLM 启动预热阶段编译 FlashInfer 采样器也会失败。
上游使用贪心解码（temperature 0），不经过该采样器，因此可将其关闭：

```bash
apt-get install gcc python3.12-dev
export VLLM_USE_FLASHINFER_SAMPLER=0
```

上游 FLORA 负责模型仓库、版本和加载。模型通过上游 Hugging Face 集成下载；
迁移缓存时使用标准环境变量 `HF_HOME` 和 `FLORA_MODEL_CACHE`。本工具不另设
模型 ID 到本地权重目录的解析逻辑。

路径默认按上述工作区布局解析，可用命令行参数或环境变量覆盖：

| 变量 | 默认值 | 用途 |
|------|--------|------|
| `FLORA_WORKSPACE` | 当前目录 | 工作区根目录（`--workspace`） |
| `FLORA_REPO` | `<workspace>/repo` | 上游仓库（`--upstream-repo`） |
| `FLORA_ANNOTATION_PYTHON` | 当前解释器 | 标注环境 Python |
| `FLORA_REWARDER_PYTHON` | `<repo>/.venv-rewarder/bin/python` | 评分环境 Python |
| `FLORA_REWARDER_REPO` | `nvidia/Flora-Rewarder` | Rewarder `--model`（Hub ID 或本地快照） |
| `FLORA_OFFLINE` | `0` | 设为 `1` 时启用 Hugging Face 离线模式（`--offline`） |

## 检查与测试

`doctor` 检查上游 commit 是否为固定版本、本工具调用的上游函数和解释器隔离；
不会下载或加载模型权重、执行推理或占用 GPU。

```bash
python3 -B tools/flora/cli.py doctor \
  --workspace /path/to/flora-workspace \
  --annotation-python /path/to/repo/.venv-annotation/bin/python \
  --rewarder-python /path/to/repo/.venv-rewarder/bin/python
python3 -B -m unittest discover -s tools/flora/tests -p 'test_*.py'
```

## 计划与执行

标注先对全部任务运行 TempSeg，再对全部任务运行 Captioner，每个阶段只加载
一次模型；首次加载模型前会先检查全部输入视频。两个阶段分别保存结果，续跑时
可复用已完成的阶段。`run-annotation` 在进程内导入上游流水线，需使用标注环境
的解释器运行。

```bash
/path/to/repo/.venv-annotation/bin/python -B tools/flora/cli.py run-annotation \
  --workspace /path/to/flora-workspace --dataset robotwin \
  --manifest /path/to/robotwin.jsonl --output-dir /path/to/outputs/robotwin
```

Outcome/Dense 评分会先生成分片任务和 `plan.json`。添加 `--execute` 后每个
分片启动一个上游 Rewarder 进程。

```bash
python3 -B tools/flora/cli.py run-score \
  --workspace /path/to/flora-workspace --mode outcome --dataset libero_long \
  --manifest /path/to/libero.jsonl --output-dir /path/to/outputs/libero_outcome \
  --shards 4 --gpu-ids 0,1,2,3 --with-rationale --execute
```

上游把 TempSeg 放在第一张可见 GPU 上、把 Captioner 分摊到全部可见 GPU，并
假定这些卡都空闲；因此可见 GPU 被其他任务占用时，`run-annotation` 不会加载
模型，请用 `CUDA_VISIBLE_DEVICES` 指定空闲的卡。多于一个分片时，`--gpu-ids`
须为每个分片指定一张不重复的 GPU。
`plan --kind outcome|dense` 只生成相同的 Rewarder 任务文件和 `plan.json`，
不执行推理。`plan --kind annotation` 生成供上游命令行
（`captioner/infer.py --input-jsonl`）使用的分片输入；`run-annotation` 直接
读取清单，不使用这些文件。结果中的 `dataset` 为适配器名称（如
`libero_long`）；清单行自带的 `dataset` 字段作为来源信息保存在 metadata 中。

## 结果复用与输出校验

默认复用已有结果，`--overwrite` 用于重新计算。只有当已有结果正是由当前输入
生成时才会复用，否则停止运行并提示加 `--overwrite`：

- TempSeg 与标注结果：episode id 和 dataset 相同，各相机视频的 SHA-256 内容
  （上游 `input_sha256`）、profile、`yam32` 和 instruction 都相同；字幕还必须
  保持当前 TempSeg 的分段边界。
- Rewarder 分片：每个输出旁有 `<output>.inputs.json`，记录上游命令（模型和
  参数）、任务文件的 SHA-256 和每个输入视频的 SHA-256。其中任何一项变化，
  或输出旁没有这份记录，都不会复用。

Rewarder 输出（新生成的和复用的）都按上游输出协议校验：每个计划任务恰好一条
记录，id 和 task 一致；Outcome 的 `score` 为 1–5，`probabilities` 给出
P(1..5)，并有 `expected_score`、`progress`，加 `--with-rationale` 时还要有
rationale；Dense 的分数都在 1–3，包含 `per_second`、`segments`、`clips`，
`invalid_clips` 与 clips 中的解析失败数一致，加 `--frame-scores` 时每帧一个
分数。上游不会写出单条失败记录（Outcome 答案无法解析时整个进程退出），所以
不符合协议的记录会使该分片失败。Dense 中答案无法解析的 clip 会被上游按
normal 计分，相关 episode 会作为 `degraded` 返回并写入日志，不会被静默忽略。

## 相机布局

清单行按角色命名相机：`video`（主视角），以及 `left_wrist` + `right_wrist`
（双臂）或 `wrist`（单臂）二选一。也可直接提供 Rewarder 的 `videos` 列表，
按给定顺序透传。适配层将角色映射到上游两套协议：

| 清单相机 | 标注（TempSeg/Captioner） | Rewarder `videos` |
|----------|---------------------------|-------------------|
| `video` | 主视角 | `[main]` |
| `video` + `wrist` | 主视角；`wrist` 记入 `unused_camera_roles` | `[main, wrist]` |
| `video` + `left_wrist` + `right_wrist` | 主视角 + 双腕（不可用 `human`） | `[left_wrist, main, right_wrist]` |

上游标注只接受单视角或完整三视角，因此不会复制单腕视频或用它顶替缺失的腕部
相机。Rewarder 顺序遵循上游 README（两视角：外部、腕部；三视角：左、中、右）。
同一清单内所有行必须使用相同布局。其他布局（如两个外部相机加一个腕部相机，
或四视角）通过按上游顺序排列的 `videos` 列表评分，标注时每行只给一个 `video`。

LIBERO 以 `agentview_rgb` 作为 `video`、`eye_in_hand_rgb` 作为 `wrist`；
`libero_long` 适配器使用 `yam`（平行夹爪）profile 标注。

## 与 Ego2Robot 管线的接入

Ego2Robot 工具（`tools/ego2gripper`、`tools/ego2dex`）把第一人称人类视频转换
成 LeRobot v3.0 机器人数据；`ego2gripper` 目前每个 episode 只写一条任务文本
（来自源标注），并在 `meta/gripper_quality/` 下写逐 episode 的几何质量标签。
FLORA 只处理 RGB 视频，可以接在两个位置：

- 源视频，`load` 之前：用 `human` profile 标注 EgoVerse/Human-1M episode，
  得到带时间戳的指令（TempSeg 分段，每段一条 Captioner 指令），可替代每个
  episode 单一的任务文本；并用 Outcome/Dense 给源 episode 打分，在
  mask/inpaint/retarget 等高成本步骤之前做筛选。
- 生成的机器人视频，`lerobot` 之后：对合成后的 `observation.images.ego`
  （以及腕部）视频做 Outcome/Dense 评分，作为几何 `gripper_quality` 之外的
  行为层检查。Rewarder 是在真实机器人视频上训练的，用于合成视频的效果尚未
  验证。

输入协议：每个 episode 视频一行清单，见上文。输出协议：TempSeg/标注结果
（`tempseg/<id>.json`、`annotations/<id>.json`）中的 `segments` 以输入视频
首帧为零点（`source_clock`），单位为秒，并带有该片段在源 episode 中的偏移
`source_start_s`；Rewarder JSONL 为上游逐 episode 字段。帧率为 `fps` 的
LeRobot episode，第 `frame_index` 帧对应源时间 `frame_index / fps`，因此一个
分段覆盖第 `round((source_start_s + start_s) * fps)` 到
`round((source_start_s + end_s) * fps)` 帧。

尚未实现：把这些标签写入 LeRobot 数据集（子任务标注、按奖励筛选 episode），
以及用该数据集训练 LoongForge 具身模型的验证。计划在后续 PR 中完成。

## 范围与限制

- 输入是已准备的视频路径和 JSONL 清单；本工具不读取原始数据集，也不负责
  下载或转换媒体文件。
- 数据集适配器只统一清单字段，不代表原生支持该数据集所有版本或目录结构。
- 写给上游的任务文件只包含其协议接受的字段；来源身份和时间信息保存在本地
  计划与结果中。
- 标注和 Rewarder 评分是相互独立的流程。Outcome/Dense 不消费 TempSeg 或
  Captioner 的结果。
- 导出到 LoongForge/LeRobot，以及合并评分旁文件，不属于当前实现范围（见上文）。

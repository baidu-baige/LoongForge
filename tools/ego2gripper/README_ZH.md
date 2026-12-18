# ego2gripper — EgoVerse 到 16 种双臂 morphology 的 LeRobot 数据集管线

把第一视角双手操作视频转成 16 种双臂机器人 morphology 的 LeRobot v3.0 训练数据。每种 morphology 使用对应的 MuJoCo 模型、关节布局、末端 TCP 标定和夹爪映射，复现 Qwen-RobotManip 的 retargeting 思路。

核心链路是人做什么动作，机器人在 MuJoCo 中复现同一动作，把机器人合成到抹除人手后的真实背景上，最后写出 LeRobot 数据集。

## 本次发布内容

2026 年 12 月 17 日版本 `optim-gripper-20261217-view-reuse-frontend-cache` 在原有统一增强版基础上加入了两项优化，均已默认开启并覆盖全部 16 种型号。

| 优化 | 内容 | 实测效果 |
|---|---|---|
| 相机几何计算复用 | 在同一帧、同一次姿态评价内共享机械臂网格投影，工作区和夹爪遮挡计算复用同一份结果 | 16 种型号、48 对完整片段累计耗时下降 8.0%，其中整臂与基座求解阶段下降 9.2%，48 对导出关节轨迹逐位一致 |
| 共享前处理缓存 | 加载、对齐、SAM3 掩码、ProPainter 补背景及可识别的本地 DA3 深度按阶段和 episode 缓存，跨型号复用 | 445 帧长视频重复前处理耗时从约 393 秒降至 14.7 秒，下降约 96% |

两项优化都通过输入内容、参数、相机标定、模型和相关代码生成缓存键，命中后重新校验产物内容。同一个缓存键由并发作业加锁构建一次。机械臂求解、渲染、验收和导出仍各自执行。

共享 Sharpa 兼容路径只保留当前调用方使用的实现：`coupled_mapping.py`、`coupled_mapping_v6.py`、`coupled_mapping_v17.py`、`coupled_mapping_v22.py`、`coupled_mapping_v53.py` 和 `coupled_mapping_v54.py`。未被引用的历史 mapping 版本已移除。

## Pipeline

```text
load（读入、清洗、重采样 zarr）
  -> align（构造 16 维 state 并平滑动作）
  -> mask（SAM3 时序分割人体、手部和前臂）
  -> inpaint（ProPainter 抹除人手，得到干净背景）
  [-> depth（Depth Anything 3 场景深度）]        # 可选：run-all --with_depth
  -> retarget（双基座搜索 + morphology-aware IK + 深度或 alpha 合成）
  -> lerobot（写出 LeRobot v3.0 数据集，H.264）
  -> demo（合成视频和关键帧图）
```

## 目录结构

```text
ego2gripper/
├── cli.py                  # 统一入口：python cli.py <子命令>
├── gripper_cli.py          # 夹爪缓存入口，同时支持 Orientation17 缓存和 run-all
├── pipeline.py             # run-all 编排，固定 01_load..08_demo 子目录
├── requirements.txt        # 核心依赖
├── models/                 # Jaco、Sawyer 夹爪和 SO-ARM101 的本地模型资产
├── steps/
│   ├── config.py           # 集中管理路径，可用 EGO2ROBOT_* 环境变量覆盖
│   ├── loader.py           # 第 1 步数据加载与清洗
│   ├── path_b.py           # Path B：纯视频到 WiLoR/DynHaMR 再到 Zarr
│   ├── action_alignment.py # 第 2 步动作构造
│   ├── hand_mask.py        # 第 3 步 SAM3 人体、手部、前臂时序分割
│   ├── inpaint.py          # 第 4 步 ProPainter 背景补全
│   ├── depth_estimate.py   # 第 5 步可选 DA3 深度估计
│   ├── gauss_recon.py      # 保留的上游 DVLT 模块
│   ├── gauss/              # DVLT 推理、SLAM 投影和导出
│   ├── camera_geometry.py  # 相机几何工具
│   ├── camera_motion.py    # 相机运动估计
│   ├── camera_selfcal.py   # 相机自标定
│   ├── frontend.py         # 前处理编排，可选共享缓存
│   ├── frontend_cache.py   # 内容校验的前处理缓存实现
│   ├── robot_registry.py   # 16 种 morphology 注册与 MJCF、夹爪组合
│   ├── robot_retarget.py   # 第 6 步兼容入口和 CLI
│   ├── retarget/           # 第 6 步目标、IK、基座搜索、碰撞和渲染模块
│   ├── end_effectors/      # 16 种型号共用的夹爪求解、恢复、渲染和验收实现
│   ├── hands/              # 共享的机械臂、手部与相机辅助模块
│   ├── sharpa/             # 共享的 TCP、碰撞、相机与运动学模块
│   ├── recovery17/         # 恢复相关模块
│   ├── lerobot_writer.py   # 第 7 步 LeRobot v3.0 数据写出
│   ├── export_hdf5.py      # 第 7b 步可选 HDF5 导出
│   └── validate.py         # 健检
└── tests/                  # 相机、Path B、DynHaMR 相关测试
```

## 支持的机械臂

共 16 种。所有型号共用 `steps.end_effectors.runner.run_case`，通过 `--robot_type` 切换。

```text
panda, xarm7, arx_l5, piper, yam, fr3, ur5e, ur10e,
kinova_gen3, sawyer, iiwa, jaco, viperx, widowx, aloha_agilex, so_arm101
```

`steps/robot_registry.py` 保存型号参数。`steps/end_effectors/morphology.py` 提供原生模型、TCP、夹爪联动、自由度及能力。`steps/end_effectors/panda_gripper.py` 仅为旧脚本的兼容读接口，内部委托通用 backend，没有独立数值实现。

## 默认配置

| 项目 | 默认值和作用 |
|---|---|
| 验收档 | `balanced`，唯一支持的档位 |
| TCP 位置 | ≤ 10 mm |
| TCP 旋转 | ≤ 0.30 rad |
| 工作区遮挡 | 平均 ≤ 10%，最大 ≤ 50% |
| 手近端遮挡 | 平均 ≤ 10% |
| 手臂占画面 | 最大 ≤ 70% |
| 迭代预算 | 24 次 |
| 恢复尝试 | 4 次 |
| 像素修复试验 | 最多 20 次 |
| 候选并行 | 8 个进程 |
| 基座搜索并行 | 4 个进程 |
| 逐帧评价分块 | 2 个进程 |
| 基座左右约束 | 每侧距中线至少 9 cm |
| 旋转精修 | 先尝试 6 次 SQP 迭代，必要时做 1 次投影精修 |
| 前处理缓存 | 默认开启 |

原生碰撞、关节限位、手指耦合、刚性安装、配置速度上限、原相机、时钟和视频完整性都在验收范围内。完整但质量失败的结果仍会写入 LeRobot，并携带质量标签。工程完整和质量通过分开统计。

## 使用方式

### 从原始 Zarr 跑完整流程

```bash
python gripper_cli.py run-all \
  --input_dir <egoverse_zarr_dir> \
  --output_dir <output_root> \
  --robot-type panda \
  --episodes <ep1> <ep2>
```

常用可选参数包括 `--with_depth`、`--depth_mode alpha`、`--skip_depth`、`--gripper-optimize-jaws`、`--gripper-recovery-attempts`、`--gripper-max-iterations` 和 `--gripper-pixel-repair-trials`。

### 从已有 Orientation17 缓存跑

```bash
python gripper_cli.py \
  --orientation-cache <cache_root> \
  --reference-dir <reference_root> \
  --robot-type panda \
  --output-dir <output_dir>
```

`--rotation-policy` 可选 `original` 和 `stabilize`，默认 `stabilize`。`--review-profile` 当前只支持 `balanced`。

### 前处理缓存控制

缓存默认开启，目录为 `$XDG_CACHE_HOME/ego2gripper/gripper_frontend_v1`。未设置 XDG 时使用 `~/.cache/ego2gripper/gripper_frontend_v1`。`EGO2ROBOT_FRONTEND_SHARED_ROOT` 可指定上级目录，`EGO2ROBOT_FRONTEND_CACHE` 或 `--frontend-cache` 可直接指定缓存目录，命令行优先。

```bash
# 使用独立缓存目录
python gripper_cli.py run-all --frontend-cache /path/to/cache \
  --input_dir <zarr> --output_dir <output_root> --robot-type panda

# 关闭缓存
python gripper_cli.py run-all --no-frontend-cache \
  --input_dir <zarr> --output_dir <output_root> --robot-type panda
```

`EGO2ROBOT_FRONTEND_CACHE` 可指定缓存根目录。输入目录、输出目录和缓存目录应互相独立。每次运行使用新的输出目录。

## 验收与数据

渲染后会重新加载模型，对原始目标和当前目标分别做独立验收。`independent_validation.json` 给出最终结论，`original_reference_validation.json` 给出原始目标结论。

验收报告中的 `checks` 包含基座左右、TCP 位置、TCP 旋转、原始朝向角度、关节限位、速度上限、耦合、刚性安装、原生手臂碰撞、全帧像素和视频完整性等项。

导出目录中的 `07_lerobot/meta/gripper_quality/` 保存每个 episode 的质量标签。

| 字段 | 含义 |
|---|---|
| `quality_passed` | 最终独立验收是否通过 |
| `failed_checks` | 未通过的具体检查项 |
| `visual_review_pending` | 是否仍待人工目视复核 |
| `included_despite_quality_failure` | 该 episode 是否在质量失败的情况下仍被导出 |
| `export_policy` | 导出策略，当前为 `all_completed` |

## 优化说明

### 相机几何计算复用

`steps/end_effectors/view.py` 和 `view_base.py` 在同一帧、同一次姿态评价内共享机械臂网格投影。工作区遮挡和夹爪遮挡计算复用同一份投影结果。相机视野边界和工作区轮廓由同一目标序列复用。每次姿态变化后都会重新投影，保证几何约束和雅可比与原有实现一致。

该改动在 16 种型号、48 对完整片段上验证过，累计耗时从 303.40 分钟降至 279.16 分钟。

### 前处理缓存

`steps/frontend.py` 负责编排。缓存键包含原始输入内容、帧范围、时间信息、相机标定、处理参数、模型和相关代码。每个阶段构建完成后校验产物内容，再发布到缓存。并发作业使用文件锁，同一个键只构建一次。命中缓存后把结果复制到作业自己的输出目录。

任务输出中的 `frontend_cache.json` 记录各阶段命中、构建和实际耗时。

## 已知限制

- 上游 DVLT 高斯重建和相关相机模块保留了源码。当前夹爪 `run-all` 入口尚未接入 `--with_gauss` 和 `gauss-recon` 子命令。
- 16 种型号均验证了工程兼容性和完整导出。真实质量结果由各自样本的独立报告决定。
- SO-ARM101 在部分样本上仍出现位置和旋转误差超限，报告中保留了拒收标记。
- 基座是整段静态的，未验证真实安装面。
- 配置速度、接触、动力学、实机执行和训练效果尚未认证。
- EGL 在较新 MuJoCo 版本上可能产生大块黑边，GPU 机器建议使用 `MUJOCO_GL=osmesa`。
- 使用 `--with_depth` 时，DA3 从补全后的背景估计场景深度，机器人深度由 retarget 渲染。仅当机器人比背景更靠近相机时才替换像素。可用 `--skip_depth` 或 `--depth_mode alpha` 回退到原始掩码合成。
- 视频播放和 MD5 校验已在 30 FPS、10 秒片段上验证。

## 外部参考

- EgoVerse: Hugging Face 上的 `EgoVerse` 或内部镜像
- LeRobot v3.0: <https://github.com/huggingface/lerobot>

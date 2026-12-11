# SO-ARM101：用 LoongForge 推理，用 LeRobot 控制

[English](README.md) | 简体中文

本工具把 LoongForge 的 Pi0.5 推理服务接入 LeRobot 的 SO-ARM101 rollout。LoongForge 加载模型并通过 RPC 返回动作；LeRobot 读取相机和关节状态，执行动作，也负责校准和数采。Pick30 流程用于双相机方块抓取，不是任意 checkpoint 的通用部署配置。

![SO-ARM101 抓取方块演示](assets/pick30-demo.gif)

### 工作原理

LeRobot 原有的远程推理接口与 LoongForge RPC 不兼容，不能只换服务地址。本工具新增了一个 [LeRobot Policy 插件](src/lerobot_policy_loongforge/)，把观测转换成 LoongForge 的请求，再把返回的动作交给 LeRobot 执行。不修改机械臂驱动、控制循环或服务协议。

```text
SO-ARM101 + 相机
      ↓ 观测
LeRobot 原生 rollout（sync）
      ↓ select_action()
loongforge Policy 插件 ← 本工具新增的桥接
      ↕ LoongForge 原生 RPC
LoongForge 推理服务
```

## 1. 安装控制端

以下命令均从 **LoongForge 仓库根目录**运行。控制端需要 `uv` 和 Python 3.12 或 3.13；示例用已有的 Python 3.13：

```bash
uv sync --project tools/soarm101 --extra control --python 3.13 --no-python-downloads
```

LeRobot 固定到 [pyproject.toml](pyproject.toml) 中的提交；LoongForge 从当前仓库以 editable 模式安装，兼容基线见 [compatibility.json](compatibility.json)。其余依赖按声明的兼容范围解析，生成的 `uv.lock` 不提交。安装控制端不安装模型、不下载权重、不连接机械臂。

## 2. 准备配置和模型

请自行准备 `outputs/soarm101/` 下的站点文件和模型产物；本工具不附带这些文件。

| 场景 | 需要准备什么 |
|---|---|
| **Mac MPS 推理 + 本机控制** | 编辑 `site.yaml`，核对 `service` 地址、`model` 的模型目录/摘要/任务、`robot` 的串口/相机/校准目录，以及 `limits`。模型目录必须事先准备好：checkpoint、tokenizer、数据统计、源配置、安装清单和所需的 `runtime_deps`。`model.install_dir` 和 `robot.calibration_dir` 的相对路径以站点 YAML 所在目录的上一级为基准（默认是 `outputs/soarm101/`）。 |
| **Linux / Pod CUDA 推理** | 在已有 LoongForge CUDA 环境的容器中，编辑 `serve_pi05_pick30.yaml`，使 checkpoint、tokenizer、数据统计和 CUDA 设备指向容器内可用的资源。这个路径不依赖 Mac 的 `.venv` 或模型安装目录。 |

Mac 真机 rollout 需要匹配 checkpoint 的双相机输入（`front`、`wrist`）、六维关节顺序和已校准的 SO101 从臂。先确认相机索引和实际分辨率，勿仅为绕过报错修改分辨率或限位。

## 3. 启动推理服务

两种环境使用同一个入口 [`scripts/run/serve.py`](scripts/run/serve.py)，按场景选一条。服务只监听回环地址 `127.0.0.1`，不打开串口或相机。

```bash
# Mac MPS：默认读取 outputs/soarm101/configs/site.yaml
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/serve.py

# Linux / Pod CUDA：用容器内的 Python 和原生 eval 配置
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python3 -B \
  tools/soarm101/scripts/run/serve.py \
  --config outputs/soarm101/configs/serve_pi05_pick30.yaml
```

看到 `PolicyServer listening` 后服务才就绪。示例中的端口是 Mac `10094`、CUDA `10093`。Mac 可用 `--site PATH` 指定站点配置；它与 CUDA 的 `--config` 互斥。Pod 命令仅启动 Pod 内的服务，不等于 Mac 可以直连；下节是 **Mac 本机服务 + 本机机械臂** 的操作流程。

## 4. 预览与真机 rollout

推理服务保持运行，在另一个终端按需执行：

```bash
# 只预览：读取真实相机和关节状态并请求一次推理，不下发动作
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/rollout_so101.py shadow

# 真机：先做同样的预览，只有输入 MOVE 才启动原生 rollout
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/rollout_so101.py move
```

如服务侧使用了自定义 Mac 站点配置，rollout 也传入同一个 `--site PATH`。`shadow` 会访问设备，并不等于离线测试；预览不通过时不要进入 `move`。

**真机注意事项：**输入 `MOVE` 前先确认校准、关节范围、工作区和独立停止手段。原生连接会写入电机配置并启用扭矩；未配置限位不代表机械范围已验证。`move` 只启动一次 rollout，不限时、不自动判定抓取成功；操作员用 `Ctrl-C` 请求正常退出。**`Ctrl-C` 不是急停**，可能无法打断正在等待的 RPC。

## 5. 校准与数采

校准与数采使用 LeRobot 原生命令。需要重新校准时，先检查参数：主臂用 `--teleop.*`，从臂用 `--robot.*`，并让校准产物路径与实际录制或 rollout 配置一致。

```bash
tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_calibrate --help
```

录制前检查配置中的主从臂端口、ID、校准目录和相机，保持 `dataset.push_to_hub: false` 以仅保存本地数据：

```bash
HF_LEROBOT_HOME="$PWD/outputs/soarm101/datasets" \
  tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_record \
  --config_path=outputs/soarm101/configs/record_cube_pick30.yaml
```

可将配置换为同目录下的 `record_cube_smoke.json` 做单条试录，或 `record_cube_manual.yaml` 做手动分段录制。训练不由桥接插件执行。

## 目录与排查

- [`scripts/run/`](scripts/run/) 是日常入口；[`src/lerobot_policy_loongforge/`](src/lerobot_policy_loongforge/) 是 LeRobot ↔ LoongForge 桥接；[`tests/`](tests/) 是回归测试。
- 模型、配置、校准文件、数据集和报告统一位于 `outputs/soarm101/`，不随桥接包安装。
- **版本或导入不符**：运行 `tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/check_environment.py --check-transport`。
- **相机尺寸不符**：检查 `site.yaml` 的索引和实际输出分辨率，确认前视和腕部没有配反。**预览超时**：先看服务端日志，再区分未就绪、连接失败和推理本身慢；不要以真机运动测试代替服务排查。

# SO-ARM101：用 LoongForge 推理，用 LeRobot 控制

[English](README.md) | 简体中文

本工具把 LoongForge 推理服务接入 LeRobot 的 SO-ARM101 rollout。LoongForge 加载模型并通过 RPC 返回动作；LeRobot 读取相机和关节状态，执行动作，也负责校准和数采。Pick30 流程用于双相机方块抓取，不是任意 checkpoint 的通用部署配置。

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

## 2. 准备站点与模型配置

配置和产物由你自行准备，不随工具发布。默认站点配置是 `outputs/soarm101/configs/site.yaml`，也可以用 `--site` 指定。配置内容有三类来源：

| 站点字段 | 从哪里获得 |
|---|---|
| `robot` | 运行下文的设备发现和原生校准命令，记录串口、从臂 ID、校准目录及相机。数采时使用同一份 `robot` 设置；在数据集的 `meta/info.json` 中核对 `features` 的相机名称和尺寸。`camera_order` 必须匹配训练时的视角顺序；可省略，此时按 `cameras` 在 YAML 中的声明顺序发送。 |
| `model` | 从已安装的 checkpoint 与训练配置填写 `name`、`install_dir`、`device: mps`、`checkpoint_sha256`、`action_dim`、`action_horizon`；`task` 使用训练任务描述，`fps` 按数据集的 `meta/info.json` 核对。Mac 模型目录需要 checkpoint、tokenizer、数据统计、`serve_source.yaml`、安装清单及 `runtime_deps`。 |
| `service`、`limits` | 填本机服务的 `host: 127.0.0.1` 和可用端口。可选设置 `connect_timeout_s`、`preview_timeout_s`、`reset_timeout_s`；正式推理没有回复超时。关节动作限位与 `max_relative_target` 由操作员确认后填写，不能直接当作校准文件产物。 |

`model.install_dir` 和 `robot.calibration_dir` 的相对路径以站点 YAML 所在目录的上一级为基准。桥接策略配置从站点设置生成，不需要单独维护 policy JSON。

站点 YAML 结构如下。替换所有占位符；按训练视角增加 `cameras` 条目。

```yaml
service:
  host: 127.0.0.1
  port: <local RPC port>
robot:
  type: so101_follower
  use_degrees: true
  id: <follower calibration ID>
  port: <follower serial port>
  calibration_dir: <follower calibration directory>
  cameras:
    <training view name>:
      type: opencv
      index_or_path: <camera index or path>
      width: <recorded width>
      height: <recorded height>
      fps: <camera FPS>
model:
  name: <model name>
  install_dir: <installed model directory>
  device: mps
  checkpoint_sha256: <installed checkpoint SHA-256>
  task: <training instruction>
  fps: <recording FPS>
  action_dim: 6
  action_horizon: <trained action horizon>
limits: {}
```

**CUDA：**根据 LoongForge 的[原生评测配置示例](../../examples/pi05/eval/configs/)自行创建 YAML。`model` 使用训练配置中的模型参数（含 `model_type`）；`server` 指向容器内的 checkpoint、tokenizer 和训练使用的数据统计，并填入 CUDA 设备及端口。Pi0.5 需设置 `use_bf16: false` 以保留原生分层 dtype，归一化设置需与 checkpoint 的 `processor_config.json` 一致。CUDA 配置不是 LeRobot 校准或数采的输出。

Mac MPS 目前只实现了 Pi0.5 安装包加载器。CUDA 由 LoongForge 原生注册表选择模型；只支持符合 SO-ARM101 六维绝对关节动作契约的 checkpoint，其他模型未做真机验证。

## 3. 启动推理服务

两种环境使用同一个入口 [`scripts/run/serve.py`](scripts/run/serve.py)，按场景选一条。服务只监听回环地址 `127.0.0.1`，不打开串口或相机。

```bash
# Mac MPS：默认读取 outputs/soarm101/configs/site.yaml
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/serve.py

# Linux / Pod CUDA：先将 CUDA_EVAL_CONFIG 设为你的评测 YAML 路径；用容器内的 Python 和原生 eval 配置
PYTHONPATH="$PWD" python3 -B \
  tools/soarm101/scripts/run/serve.py \
  --config "$CUDA_EVAL_CONFIG"
```

看到 `PolicyServer listening` 后服务才就绪。监听端口以你的配置为准。Mac 可用 `--site PATH` 指定站点配置；它与 CUDA 的 `--config` 互斥。Pod 命令仅启动 Pod 内的服务，不等于 Mac 可以直连；下节是 **Mac 本机服务 + 本机机械臂** 的操作流程。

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

## 5. 校准与数采：配置怎么获得

先用 LeRobot 发现串口和相机。已有校准可以直接复用；只有需要创建或更新校准时，才运行下面的 `lerobot_calibrate`。校准会连接机械臂并交互写入校准数据，请在设备旁操作。先把命令中的环境变量设为你的实际串口、设备 ID 和保存目录。

```bash
tools/soarm101/.venv/bin/lerobot-find-port
tools/soarm101/.venv/bin/lerobot-find-cameras opencv
tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_calibrate \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" \
  --robot.id="$FOLLOWER_ID" --robot.calibration_dir="$FOLLOWER_CAL_DIR"
```

从臂校准写入 `$FOLLOWER_CAL_DIR/$FOLLOWER_ID.json`；站点 `robot` 使用相同的 ID 和目录。校准主臂时改用 `--teleop.type=so101_leader` 及对应的 `--teleop.*` 参数。

LeRobot 不会自动生成数采 YAML。根据 `lerobot-record --help` 保存你自己的配置：`robot` 复用从臂、校准和相机设置（`camera_order` 是本工具专用字段，不要复制给 LeRobot）；`teleop` 填主臂设置；`dataset` 填 `repo_id`、`root`、`single_task`、帧率及回合数，并设 `push_to_hub: false` 仅保存本地。将 `RECORD_CONFIG` 设为该文件的路径，再运行：

```bash
tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_record \
  --config_path="$RECORD_CONFIG"
```

数采后，在 `dataset.root` 下的 `meta/info.json` 核对帧率、相机名称和尺寸；训练时另外保存视角顺序及处理器配置。桥接不负责训练。

## 目录与排查

- [`scripts/run/`](scripts/run/) 是日常入口；[`src/lerobot_policy_loongforge/`](src/lerobot_policy_loongforge/) 是 LeRobot ↔ LoongForge 桥接；[`tests/`](tests/) 是回归测试。
- 模型、配置、校准文件、数据集和报告统一位于 `outputs/soarm101/`，不随桥接包安装。
- **版本或导入不符**：运行 `tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/check_environment.py --check-transport`。
- **相机尺寸不符**：检查 `site.yaml` 的索引和实际输出分辨率，确认前视和腕部没有配反。**预览超时**：先看服务端日志，再区分未就绪、连接失败和推理本身慢；不要以真机运动测试代替服务排查。

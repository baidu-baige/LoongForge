# LoongForge 模型导出到 PhyAI：对接说明

LoongForge 训练出的模型导出成 **bundle** 目录后，[PhyAI](https://github.com/mingti-org/phyai) 可以直接加载推理。两边只通过磁盘上的 bundle 文件交接，互不 import 对方代码。

完整流程分三步：

1. 在 LoongForge 里把训练好的模型导出成 bundle。
2. 在 PhyAI 里加载 bundle，确认能用。
3. 用 `phyai server` 部署成服务。

目前支持导出的模型有三个：`pi05`、`dreamzero`、`vpp2`。导出器分别在 `loongforge/models/embodied/<model_type>/export_<model_type>.py`，它们依赖的公共件（布局、清单、自检报告、键名变换、配置字段覆盖断言）在 `loongforge/models/embodied/export/`，那里的 `README.md` 说明了三类闸门的区别和怎么给新模型写导出器。

## 1. 导出 bundle（LoongForge 侧）

在 LoongForge 根目录准备环境。训练脚本里设置过的路径环境变量要照样设置，因为模型 YAML 会读取它们：

```bash
cd /path/to/LoongForge
export PYTHONPATH=$(pwd)

# dreamzero
export WAN21_CKPT_DIR=/path/to/wan21                 # umT5 / CLIP / VAE / DiT 的上游目录

# vpp2
export VPP2_ASSETS_ROOT=/path/to/vpp2_assets         # Wan2.1-I2V-14B-480P 等资产的根目录
export VPP2_VIDEO_CHECKPOINT=/path/to/trained.pt     # 训练产出的视频专家权重
```

pi05 的 YAML 不读环境变量，权重路径在脚本里给。训练用 DCP 格式保存时，先合并成单文件再导出：

```bash
python tools/torch_dcp_convert/dcp_to_safetensors.py \
    --ckpt /path/to/output/steps_10000 --out /path/to/trained.pt --format pt
```

把下面的脚本保存为 `export_bundle.py`，改掉开头三个变量后运行 `python export_bundle.py`：

```python
import importlib

from omegaconf import OmegaConf

from loongforge.models.catalog import get_config_path
from loongforge.models.embodied.registry import build_model

MODEL_NAME = "pi05"                     # 训练时的 --model-name，例如 dreamzero_full_wan21_14b、vpp2
CKPT = "/abs/path/to/trained_ckpt"      # 训练产出的权重；vpp2 走环境变量，这里留空即可
BUNDLE = "/abs/path/to/bundle"          # 输出目录，必须是绝对路径

# 各模型的 config dataclass，和 loongforge/training/torch_args.py 解析 --model-name 时取的是同一个
CONFIG_CLASSES = {
    "pi05": ("loongforge.models.embodied.pi05.model_configuration_pi05",
             "Pi05ModelConfig"),
    "dreamzero": ("loongforge.models.embodied.dreamzero.model_configuration_dreamzero",
                  "DreamZeroConfig"),
    "vpp2": ("loongforge.models.embodied.vpp2.modeling_configuration_vpp2",
             "VPP2ModelConfig"),
}

yaml_cfg = OmegaConf.load(get_config_path(MODEL_NAME))
model_type = yaml_cfg.model.model_type
module_path, class_name = CONFIG_CLASSES[model_type]
config_cls = getattr(importlib.import_module(module_path), class_name)

# 按训练时的方式构建 config：dataclass 默认值叠加 YAML 的 model 段
model_cfg = OmegaConf.merge(OmegaConf.structured(config_cls),
                            yaml_cfg.get("model", {}))
if model_type == "dreamzero":          # DreamZero 在构建时按这两个字段加载权重
    model_cfg.dit_init_checkpoint_path = CKPT
    model_cfg.action_state_init_checkpoint_path = CKPT
model_cfg = OmegaConf.to_object(model_cfg)

# vpp2.yaml 里 init_on_meta 为 false，构建时就按 video_checkpoint_path、
# action_dit_pretrained_path 和 model_id 严格加载全部权重
model = build_model(model_cfg).eval()
if model_type == "pi05":               # pi05 在构建后加载 safetensors
    model.model.load_pretrained(CKPT)

exporter = importlib.import_module(
    f"loongforge.models.embodied.{model_type}.export_{model_type}")
report = exporter.export(model, model_cfg, BUNDLE,
                         max_shard_bytes=5 * 2**30, overwrite=True)
print("written:", report.written_keys, "failed:", report.failed, "unmet:", report.unmet)
```

怎么判断导出结果：

- `failed` 非空：导出失败，目录里不会写出任何东西，按报错修改后重新导出。
- `unmet` 非空：bundle 可以正常使用，只是记录了一条提示，例如没有登记上游权重版本（`G8_upstream_pinned`）。

### bundle 长什么样

pi05 和 dreamzero 用标准布局，权重和配置各一份：

```text
bundle/
  config.json            # PhyAI 插件读取的模型配置
  model.safetensors      # 权重；超过 5 GiB 时分片，并附 model.safetensors.index.json
  arch_manifest.json     # 模型类型、插件名、加载参数
  capabilities.json      # 支持等级
  export_report.json     # 本次导出的自检结果
```

vpp2 用的是发布布局，两个专家分开放，`config.json` 是发布清单而不是模型配置：

```text
bundle/
  config.json            # PhyAI 读取的发布清单，不是模型配置
  video/                 # 视频专家，canonical 键名的 safetensors；超过 5 GiB 时分片
  action.pt              # 动作专家 + proprio 投影，并内嵌模型配置
  arch_manifest.json     # 模型类型、插件名、加载参数
  capabilities.json      # 支持等级
  export_report.json     # 本次导出的自检结果
```

vpp2 的 `config.json` 形如下面这样。`variants` 的键是 PhyAI `VPP2Args.variant` 的默认值，所以插件侧只需要指定 `checkpoint_dir`：

```json
{
  "variants": {
    "robodojo_joint2b_100k": {"video_checkpoint": "video", "action_checkpoint": "action.pt"}
  },
  "shared_assets": {"wan_model_dir": "/path/to/vpp2_assets/Wan2.1-I2V-14B-480P"}
}
```

vpp2 还有两点需要知道：

- **bundle 不是自包含的。** umT5、CLIP 和 VAE 三座冻结塔是未经改动的上游 Wan2.1 产物，有十几 GB，导出时不复制，只把 `model_id` 的绝对路径写进 `shared_assets.wan_model_dir`。搬运 bundle 时这个目录要一起可达，否则 PhyAI 侧加载 encoder 会失败。
- **视频权重写的是 canonical 键名。** 这样 PhyAI 能零拷贝直接 mmap，省掉首次加载时几十 GB 的缓存复制。动作权重则必须是 `.pt`：插件在没有显式传 `config` 时会拒绝目录或 `.safetensors` 形式的动作检查点，改从 `.pt` 的 `resolved_config.model` 里恢复配置。

## 2. 在 PhyAI 中验证 bundle

在 PhyAI 仓库根目录准备环境：

```bash
git clone https://github.com/mingti-org/phyai.git
cd phyai
uv sync && source .venv/bin/activate
```

**pi05 和 dreamzero** 直接用自带示例，把 `--checkpoint` 指向 bundle 目录：

```bash
# pi05：--raw 用随机输入跑通推理，不需要 tokenizer
python examples/pi05/run_pi05.py --checkpoint /abs/path/to/bundle --raw

# dreamzero：需要 UMT5 tokenizer，动作保存到 action.npy
python examples/dreamzero/run_dreamzero.py --checkpoint /abs/path/to/bundle \
    --tokenizer /path/to/umt5-xxl
```

能打印出耗时或动作，就说明 bundle 可以被 PhyAI 正常加载。输入是随机数据，动作数值本身没有意义。

dreamzero 的示例除了 bundle 还要读 `experiment_cfg/metadata.json` 和 `experiment_cfg/conf.yaml`，
前者是动作和状态的归一化统计，后者是各模态的键名。两份都是训练数据集的产物，导出器只看得到模型和
模型配置，造不出来，需要从训练产出目录拷到 bundle 根下。只验证权重能不能被插件严格加载时不需要它们。

**vpp2 只验证加载。** 这一步不需要三座冻结塔，适合在没有资产的机器上先确认 bundle 本身没问题。把下面的脚本保存后，用 bundle 目录作参数运行：

```python
import sys

import torch

from phyai.engine import Engine, EngineArgs
from phyai.engine_config import DeviceConfig, EngineConfig, RuntimeConfig
from phyai.models.vpp2 import VPP2Args
from phyai.server.deployment import DeploymentConfig

engine = Engine(
    EngineArgs(
        plugin="vpp2",
        config=EngineConfig(device=DeviceConfig(params_dtype=torch.bfloat16),
                            runtime=RuntimeConfig(use_cuda_graph=False)),
        plugin_args=VPP2Args(checkpoint_dir=sys.argv[1], load_encoders=False,
                             use_cuda_graph=False),
    ),
    deployment=DeploymentConfig.external(),
)
try:
    print(engine.entry.model.config)
    print(engine.entry.load_reports["model"])
finally:
    engine.close()
```

日志里出现下面这行就说明 bundle 可用——键名两边完全对齐，配置也从 `action.pt` 里恢复出来了：

```text
VPP2 robodojo_joint2b_100k loaded; loaded=2319 | missing=0 | optional_missing=0 | unexpected=0
```

过程中会有若干条 `bfloat16 -> float32` 的 cast 警告，落在 `blocks.*.norm3` 和 `img_emb.proj.0/.4` 上。这是 PhyAI 自己把 LayerNorm 和图像投影首尾层声明成 fp32 后主动上转，不是导出的 dtype 有问题。

**vpp2 的完整推理** 需要 `shared_assets.wan_model_dir` 下的三个 encoder 文件就位：

```bash
python examples/vpp2/run_vpp2.py --checkpoint /abs/path/to/bundle \
    --image /path/to/view0.png /path/to/view1.png \
    --task "pick up the bowl" --proprio 0 0 0 0 0 0 0 0
```

动作保存到 `vpp2-output.pt`。

## 3. 部署成服务并调用

服务化目前只有 pi05 有现成的 adapter（`phyai.server.backends.pi05`）。dreamzero 和 vpp2 都还没有，要服务化得先在 PhyAI 侧实现对应的 adapter，在那之前请用第 2 步的单机方式。

**第一步：准备服务配置。** 复制示例，并把 `checkpoint_dir` 指向 bundle：

```bash
cp examples/pi05/server.yaml pi05.yaml
```

```yaml
plugin: pi05
plugin_args:
  checkpoint_dir: /abs/path/to/bundle     # 指向 LoongForge 导出的 bundle，必须是绝对路径
  inputs_image_shape: [[360, 360, 3], [360, 360, 3]]   # 客户端传入图像的尺寸
adapter:
  factory: phyai.server.backends.pi05:PI05Backend
  args:
    tokenizer_dir: /abs/path/to/tokenizer
    image_names: [main_images, wrist_images]   # 与客户端相机名一致
    state_dim: 8                               # 与机器人和训练数据一致
    action_dim: 7
```

`plugin_args` 里不要填 `config` 和 `weight_remap`。插件会读 bundle 里的 `config.json`，键名在导出时已经处理好。

**第二步：启动服务和 gateway。**

```bash
phyai server pi05.yaml --check                         # 只检查配置，不加载模型
phyai server pi05.yaml                                 # 启动模型服务，默认端口 50063
phyai-gateway --backend pi05 127.0.0.1:50063           # 另开终端启动 gateway
```

gateway 默认 gRPC 端口 `50111`、HTTP 端口 `30000`。等后端状态变为 `healthy` 后再发请求，可以用 `curl http://127.0.0.1:30000/v1/backends` 查看。

**第三步：客户端调用。** 用 LeRobot 客户端连接时，gateway 加 `--lerobot` 启动，机器人侧只需把 `--server_address` 改成 gateway 的地址：

```bash
phyai-gateway --lerobot --backend pi05 127.0.0.1:50063
python -m lerobot.async_inference.robot_client \
    --config_path=robot-client.yaml --server_address=<gateway_ip>:50111
```

客户端配置里的 `pretrained_name_or_path` 要和服务 YAML 的 `server.model_name` 一致。多副本、发送测试观测等更多用法见 [PhyAI 仓库](https://github.com/mingti-org/phyai)中的文档 `docs/zh/deployment/server-gateway.mdx`。

## 不用真实权重的冒烟验证

手头没有训练权重和上游资产时，可以把模型配置里的层数与宽度改小，建出壳子后随机填充，再走一遍上面两步。这样验证得到的是接口契约——清单解析、配置恢复、键名规范化、严格加载和零拷贝路径，数值本身没有意义。

vpp2 的做法是把 `video_dit_config` 和 `action_dit_config` 改小，用 `VPP2Model.from_pretrained` 建出 meta 壳、`model.materialize("cpu", cfg.dtype)` 落地后随机填充。一次缩小到 2 层的实测结果可以作为对照：导出侧 `written: 153`、`failed: ()`、`unmet: ('wan_shared_assets_present', 'G8_upstream_pinned')`；PhyAI 侧 `loaded=153 | missing=0 | unexpected=0`，缓存目录里只出现了 `action.pt` 大小的副本，视频权重确实没有被复制。

## 常见报错

| 报错或现象 | 原因与处理 |
| --- | --- |
| `Environment variable '...' not found` | 模型 YAML 读取的路径环境变量没设，按训练脚本补上 |
| 目标目录已有文件，导出报错 | 加 `overwrite=True`，或换一个空目录 |
| PhyAI 报 `checkpoint_dir` 路径错误 | 改用绝对路径 |
| pi05 报几何不匹配 | PhyAI 插件按 `pi05_base` 的尺寸实现，几何不能改 |
| pi05 报 `actions_are_absolute` | 训练用了 `delta_action_dims != 0`，PhyAI 侧只会输出绝对动作，没有把 state 加回去的环节，所以直接拒绝导出 |
| pi05 的 `unmet` 里有 `prompt_format_is_the_default` | prompt 由服务端 adapter 拼，不在 bundle 里；提示部署时让 tokenizer 复现同样的格式 |
| DreamZero 报 `G3_backbone_variant_supported` | PhyAI 只支持 `wan21_14b`，`wan22_5b` 导不出 |
| DreamZero 报 `single_embodiment` | PhyAI 只支持单 embodiment 的模型 |
| DreamZero 的 PhyAI 加载报 `unexpected` 且键名以 `._extra_state` 结尾 | TransformerEngine 的记账项；导出器已按后缀丢弃，出现说明 bundle 是旧版导出的，重导一次 |
| DreamZero 的示例报找不到 `experiment_cfg/metadata.json` | 归一化统计来自训练数据集，不在 bundle 里，从训练产出目录拷过来 |
| vpp2 报 `G3_training_stage_supported` | 只有 `action` 和 `joint` 两个训练阶段能导出 |
| vpp2 报 `G3_experts_share_attention_geometry` | 两个专家的头数、头宽、层数或 `text_dim` 不一致，PhyAI 的 `VPP2Config` 不接受 |
| vpp2 报 `G3_config_describes_the_built_model` | config 的几何和实际建出来的模型对不上，报错信息会指出是哪个字段 |
| vpp2 的 `unmet` 里有 `wan_shared_assets_present` | `model_id` 下找不到三个 Wan 权重文件；只影响 PhyAI 侧加载 encoder，不影响导出 |
| PhyAI 报 `Unknown VPP2 variant` | `VPP2Args.variant` 和 bundle 里 `config.json` 的键对不上，不传就用默认值 |
| PhyAI 报 `VPP2Args.config is required ...` | 动作检查点必须是带 `resolved_config` 的 `.pt`，导出器默认就是这个形式 |

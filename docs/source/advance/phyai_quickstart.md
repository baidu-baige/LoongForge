# Exporting LoongForge Models to PhyAI

Once a model trained with LoongForge is exported as a **bundle** directory, [PhyAI](https://github.com/mingti-org/phyai) can load it directly for inference. The two projects hand over only through the bundle files on disk; neither imports the other's code.

The workflow has three steps:

1. Export the trained model as a bundle in LoongForge.
2. Load the bundle in PhyAI to confirm it works.
3. Deploy it as a service with `phyai server`.

Three models can be exported today: `pi05`, `dreamzero` and `vpp2`. Each exporter lives at `loongforge/models/embodied/<model_type>/export_<model_type>.py`. The shared parts they rely on (layout, manifest, self-check report, key-name transform and config field-coverage assertion) live in `loongforge/models/embodied/export/`, whose `README.md` explains the three gate severities and how to write an exporter for a new model.

## 1. Export a bundle (LoongForge side)

Set up the environment from the LoongForge root. Set the same path environment variables as your training script, because the model YAML reads them:

```bash
cd /path/to/LoongForge
export PYTHONPATH=$(pwd)

# dreamzero
export WAN21_CKPT_DIR=/path/to/wan21                 # upstream directory with umT5 / CLIP / VAE / DiT

# vpp2
export VPP2_ASSETS_ROOT=/path/to/vpp2_assets         # root of Wan2.1-I2V-14B-480P and the other assets
export VPP2_VIDEO_CHECKPOINT=/path/to/trained.pt     # trained video-expert weights
```

The pi05 YAML reads no environment variables; the weight path is given in the script. If training saved a DCP checkpoint, merge it into a single file before exporting:

```bash
python tools/torch_dcp_convert/dcp_to_safetensors.py \
    --ckpt /path/to/output/steps_10000 --out /path/to/trained.pt --format pt
```

Save the script below as `export_bundle.py`, edit the three variables at the top, and run `python export_bundle.py`:

```python
import importlib

from omegaconf import OmegaConf

from loongforge.models.catalog import get_config_path
from loongforge.models.embodied.registry import build_model

MODEL_NAME = "pi05"                     # the --model-name used for training, e.g. dreamzero_full_wan21_14b, vpp2
CKPT = "/abs/path/to/trained_ckpt"      # trained weights; vpp2 reads environment variables, so leave it empty
BUNDLE = "/abs/path/to/bundle"          # output directory, must be an absolute path

# Config dataclass per model, the same one loongforge/training/torch_args.py picks for --model-name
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

# Build the config the way training does: dataclass defaults merged with the YAML model section
model_cfg = OmegaConf.merge(OmegaConf.structured(config_cls),
                            yaml_cfg.get("model", {}))
if model_type == "dreamzero":          # DreamZero loads weights from these two fields at build time
    model_cfg.dit_init_checkpoint_path = CKPT
    model_cfg.action_state_init_checkpoint_path = CKPT
model_cfg = OmegaConf.to_object(model_cfg)

# vpp2.yaml sets init_on_meta to false, so building strictly loads all weights
# from video_checkpoint_path, action_dit_pretrained_path and model_id
model = build_model(model_cfg).eval()
if model_type == "pi05":               # pi05 loads its safetensors after the build
    model.model.load_pretrained(CKPT)

exporter = importlib.import_module(
    f"loongforge.models.embodied.{model_type}.export_{model_type}")
report = exporter.export(model, model_cfg, BUNDLE,
                         max_shard_bytes=5 * 2**30, overwrite=True)
print("written:", report.written_keys, "failed:", report.failed, "unmet:", report.unmet)
```

How to read the result:

- `failed` is non-empty: the export failed and nothing was written to the directory. Fix what the error points at and export again.
- `unmet` is non-empty: the bundle is usable; an advisory was recorded, for example that no upstream weight version was pinned (`G8_upstream_pinned`).

### What a bundle looks like

pi05 and dreamzero use the standard layout, with one config and one set of weights:

```text
bundle/
  config.json            # model config read by the PhyAI plugin
  model.safetensors      # weights; sharded above 5 GiB, with model.safetensors.index.json
  arch_manifest.json     # model type, plugin name, load arguments
  capabilities.json      # support level
  export_report.json     # self-check results of this export
```

vpp2 uses the release layout: the two experts are stored separately, and `config.json` is a release manifest rather than a model config:

```text
bundle/
  config.json            # release manifest read by PhyAI, not a model config
  video/                 # video expert, safetensors with canonical key names; sharded above 5 GiB
  action.pt              # action expert + proprio projection, with the model config embedded
  arch_manifest.json     # model type, plugin name, load arguments
  capabilities.json      # support level
  export_report.json     # self-check results of this export
```

The vpp2 `config.json` looks like this. The `variants` key is the default of PhyAI's `VPP2Args.variant`, so the plugin only needs `checkpoint_dir`:

```json
{
  "variants": {
    "robodojo_joint2b_100k": {"video_checkpoint": "video", "action_checkpoint": "action.pt"}
  },
  "shared_assets": {"wan_model_dir": "/path/to/vpp2_assets/Wan2.1-I2V-14B-480P"}
}
```

Two more things to know about vpp2:

- **The bundle is not self-contained.** The three frozen towers (umT5, CLIP and VAE) are unmodified upstream Wan2.1 artefacts of more than ten GB. The export does not copy them; it writes the absolute path of `model_id` into `shared_assets.wan_model_dir`. When you move the bundle, that directory must stay reachable, otherwise loading the encoders on the PhyAI side fails.
- **The video weights use canonical key names.** This lets PhyAI mmap them with zero copies and skips tens of GB of cache copying on first load. The action weights, in turn, must be a `.pt`: when no `config` is passed explicitly, the plugin refuses a directory or `.safetensors` action checkpoint and recovers the config from the `.pt`'s `resolved_config.model` instead.

## 2. Verify the bundle in PhyAI

Set up the environment from the PhyAI root:

```bash
git clone https://github.com/mingti-org/phyai.git
cd phyai
uv sync && source .venv/bin/activate
```

**pi05 and dreamzero** use the bundled examples; point `--checkpoint` at the bundle directory:

```bash
# pi05: --raw runs inference on random inputs and needs no tokenizer
python examples/pi05/run_pi05.py --checkpoint /abs/path/to/bundle --raw

# dreamzero: needs the UMT5 tokenizer; actions are saved to action.npy
python examples/dreamzero/run_dreamzero.py --checkpoint /abs/path/to/bundle \
    --tokenizer /path/to/umt5-xxl
```

If it prints the latency or the actions, PhyAI loaded the bundle correctly. The inputs are random, so the action values themselves mean nothing.

Besides the bundle, the dreamzero example also reads `experiment_cfg/metadata.json` and `experiment_cfg/conf.yaml`. The former holds the normalisation statistics for actions and states, the latter the key names of each modality. Both are artefacts of the training dataset; the exporter only sees the model and its config and cannot produce them, so copy them from the training output directory into the bundle root. They are not needed if you only want to check that the plugin strictly loads the weights.

**vpp2: verify loading only.** This step does not need the three frozen towers, so it is a good way to confirm the bundle itself on a machine without the assets. Save the script below and run it with the bundle directory as the argument:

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

The bundle is usable when the log shows the line below: the key names match exactly on both sides, and the config was recovered from `action.pt`:

```text
VPP2 robodojo_joint2b_100k loaded; loaded=2319 | missing=0 | optional_missing=0 | unexpected=0
```

You will see several `bfloat16 -> float32` cast warnings on `blocks.*.norm3` and `img_emb.proj.0/.4`. PhyAI declares the LayerNorms and the first and last image-projection layers as fp32 and upcasts them on purpose; it does not indicate a dtype problem in the export.

**Full vpp2 inference** needs the three encoder files under `shared_assets.wan_model_dir`:

```bash
python examples/vpp2/run_vpp2.py --checkpoint /abs/path/to/bundle \
    --image /path/to/view0.png /path/to/view1.png \
    --task "pick up the bowl" --proprio 0 0 0 0 0 0 0 0
```

The actions are saved to `vpp2-output.pt`.

## 3. Deploy as a service and call it

Only pi05 has a ready-made serving adapter today (`phyai.server.backends.pi05`). Neither dreamzero nor vpp2 has one yet; serving them first requires implementing the adapter on the PhyAI side. Until then, use the single-machine path from step 2.

**Step 1: prepare the server config.** Copy the example and point `checkpoint_dir` at the bundle:

```bash
cp examples/pi05/server.yaml pi05.yaml
```

```yaml
plugin: pi05
plugin_args:
  checkpoint_dir: /abs/path/to/bundle     # the bundle exported by LoongForge, must be an absolute path
  inputs_image_shape: [[360, 360, 3], [360, 360, 3]]   # size of the images the client sends
adapter:
  factory: phyai.server.backends.pi05:PI05Backend
  args:
    tokenizer_dir: /abs/path/to/tokenizer
    image_names: [main_images, wrist_images]   # must match the client's camera names
    state_dim: 8                               # must match the robot and the training data
    action_dim: 7
```

Leave `config` and `weight_remap` out of `plugin_args`. The plugin reads `config.json` from the bundle, and the key names were already handled at export time.

**Step 2: start the server and the gateway.**

```bash
phyai server pi05.yaml --check                         # validate the config only, no model load
phyai server pi05.yaml                                 # start the model server, default port 50063
phyai-gateway --backend pi05 127.0.0.1:50063           # start the gateway in another terminal
```

The gateway listens on gRPC port `50111` and HTTP port `30000` by default. Wait until the backend reports `healthy` before sending requests; check with `curl http://127.0.0.1:30000/v1/backends`.

**Step 3: call it from a client.** To connect a LeRobot client, start the gateway with `--lerobot`; on the robot side, only `--server_address` needs to point at the gateway:

```bash
phyai-gateway --lerobot --backend pi05 127.0.0.1:50063
python -m lerobot.async_inference.robot_client \
    --config_path=robot-client.yaml --server_address=<gateway_ip>:50111
```

`pretrained_name_or_path` in the client config must equal `server.model_name` in the server YAML. For multiple replicas, sending test observations and more, see the server and gateway deployment guide in the [PhyAI repository](https://github.com/mingti-org/phyai).

## Smoke test without real weights

If you have no trained weights or upstream assets at hand, shrink the layer count and widths in the model config, build the shell, fill it with random values and run the two steps above. This verifies the interface contract (manifest parsing, config recovery, key-name canonicalisation, strict loading and the zero-copy path); the numbers themselves mean nothing.

For vpp2, shrink `video_dit_config` and `action_dit_config`, build a meta shell with `VPP2Model.from_pretrained`, materialise it with `model.materialize("cpu", cfg.dtype)` and fill it with random values. One measured run at 2 layers serves as a reference: on the export side `written: 153`, `failed: ()`, `unmet: ('wan_shared_assets_present', 'G8_upstream_pinned')`; on the PhyAI side `loaded=153 | missing=0 | unexpected=0`, and the cache directory held only a copy the size of `action.pt`, confirming the video weights were not copied.

## Troubleshooting

| Error or symptom | Cause and fix |
| --- | --- |
| `Environment variable '...' not found` | A path environment variable the model YAML reads is unset; set it as in the training script |
| Export fails because the target directory has files | Pass `overwrite=True`, or use an empty directory |
| PhyAI reports a bad `checkpoint_dir` path | Use an absolute path |
| pi05 reports a geometry mismatch | The PhyAI plugin implements the `pi05_base` sizes; the geometry cannot change |
| pi05 reports `actions_are_absolute` | Training used `delta_action_dims != 0`. PhyAI only emits absolute actions and has no step that adds the state back, so the export is refused |
| pi05 `unmet` contains `prompt_format_is_the_default` | The prompt is assembled by the server adapter, not stored in the bundle; make the tokenizer reproduce the same format at deployment |
| DreamZero reports `G3_backbone_variant_supported` | PhyAI supports only `wan21_14b`; `wan22_5b` cannot be exported |
| DreamZero reports `single_embodiment` | PhyAI supports only single-embodiment models |
| DreamZero load in PhyAI reports `unexpected` keys ending in `._extra_state` | TransformerEngine bookkeeping entries. The exporter drops them by suffix; seeing them means the bundle came from an older export, so export again |
| DreamZero example cannot find `experiment_cfg/metadata.json` | The normalisation statistics come from the training dataset and are not in the bundle; copy them from the training output directory |
| vpp2 reports `G3_training_stage_supported` | Only the `action` and `joint` training stages can be exported |
| vpp2 reports `G3_experts_share_attention_geometry` | The two experts differ in head count, head width, layer count or `text_dim`, which PhyAI's `VPP2Config` does not accept |
| vpp2 reports `G3_config_describes_the_built_model` | The config geometry does not match the built model; the error names the field |
| vpp2 `unmet` contains `wan_shared_assets_present` | The three Wan weight files are missing under `model_id`; this only affects loading the encoders in PhyAI, not the export |
| PhyAI reports `Unknown VPP2 variant` | `VPP2Args.variant` does not match the key in the bundle's `config.json`; omit it to use the default |
| PhyAI reports `VPP2Args.config is required ...` | The action checkpoint must be a `.pt` with `resolved_config`, which is what the exporter writes by default |

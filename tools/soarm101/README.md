# SO-ARM101: LoongForge inference with LeRobot control

English | [简体中文](README_ZH.md)

This tool connects LoongForge's inference service to LeRobot's SO-ARM101 rollout. LoongForge loads the model and returns actions over RPC. LeRobot reads camera frames and joint state, executes actions, and handles calibration and data collection. The Pick30 workflow is for picking up a cube with two cameras, not for deploying arbitrary checkpoints.

![SO-ARM101 picking up a cube](assets/pick30-demo.gif)

### How it works

LeRobot's built-in remote inference interface is not compatible with LoongForge RPC, so changing the server address is not enough. This tool adds a [LeRobot Policy plugin](src/lerobot_policy_loongforge/) that turns observations into LoongForge requests and returns the resulting actions to LeRobot for execution. It does not modify the robot driver, the control loop, or the service protocol.

```text
SO-ARM101 + cameras
      ↓ observations
Native LeRobot rollout (sync)
      ↓ select_action()
loongforge Policy plugin ← the bridge provided by this tool
      ↕ native LoongForge RPC
LoongForge inference service
```

## 1. Install the control client

Run all commands in this guide from the **LoongForge repository root**. The control client requires `uv` and Python 3.12 or 3.13. The example uses an existing Python 3.13 installation:

```bash
uv sync --project tools/soarm101 --extra control --python 3.13 --no-python-downloads
```

LeRobot is pinned to the commit in [pyproject.toml](pyproject.toml). LoongForge is installed in editable mode from the current checkout; see [compatibility.json](compatibility.json) for the compatibility baseline. Other dependencies are resolved within their declared version ranges, and the generated `uv.lock` is not committed. Installing the control client does not install models, download weights, or connect to the arm.

## 2. Prepare site and model configuration

Prepare your own configuration and artifacts; they are not shipped with the tool. The default site file is `outputs/soarm101/configs/site.yaml`; use `--site` to select another file. Populate its sections from these sources:

| Site fields | Source |
|---|---|
| `robot` | Use the device discovery and native calibration commands below for the serial port, follower ID, calibration directory, and cameras. Use the same `robot` settings for recording, then check camera names and dimensions in the dataset's `meta/info.json` features. `camera_order` must match the training view order; if omitted, the tool uses the order declared under `cameras`. |
| `model` | Use the installed checkpoint and training configuration for `name`, `install_dir`, `device: mps`, `checkpoint_sha256`, `action_dim`, and `action_horizon`. Use the training task text for `task` and check `fps` against `meta/info.json`. The Mac model directory needs the checkpoint, tokenizer, dataset statistics, `serve_source.yaml`, install manifests, and `runtime_deps`. |
| `service`, `limits` | Set `host: 127.0.0.1` and a free local port. Optionally set `connect_timeout_s`, `preview_timeout_s`, and `reset_timeout_s`; actual rollout inference has no reply deadline. Set joint action bounds and `max_relative_target` only after operator verification; calibration does not produce these safety settings. |

Relative `model.install_dir` and `robot.calibration_dir` paths resolve against the parent of the directory containing the site YAML. The bridge policy configuration is built from the site settings; there is no separately maintained policy JSON.

Use this site YAML structure. Replace every placeholder and add a `cameras` entry for each training view.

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

**CUDA:** Create a YAML using LoongForge's [native eval examples](../../examples/pi05/eval/configs/) as a reference. Fill `model` (including `model_type`) from the training configuration and `server` with the checkpoint, tokenizer, training dataset statistics, CUDA device, and port available in the container. For Pi0.5, set `use_bf16: false` to preserve native per-layer dtypes, and match the normalization settings in the checkpoint's `processor_config.json`. LeRobot calibration and recording do not generate this CUDA file.

Mac MPS currently has an installed-model loader for Pi0.5 only. CUDA selects models through the native LoongForge registry; checkpoints must satisfy the SO-ARM101 six-dimensional absolute joint-action contract. Other models have not been validated on hardware.

## 3. Start the inference service

Both environments use [`scripts/run/serve.py`](scripts/run/serve.py). Run the command for your setup. The service listens on loopback (`127.0.0.1`) only and does not open the serial port or cameras.

```bash
# Mac MPS: reads outputs/soarm101/configs/site.yaml by default
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/serve.py

# Linux / Pod CUDA: set CUDA_EVAL_CONFIG to your eval YAML; use the container's Python and native eval configuration
PYTHONPATH="$PWD" python3 -B \
  tools/soarm101/scripts/run/serve.py \
  --config "$CUDA_EVAL_CONFIG"
```

Wait for `PolicyServer listening` before continuing. Check the listening port from your configuration. On Mac, use `--site PATH` to select a custom site configuration. `--site` and `--config` are mutually exclusive. The Pod command starts a service inside the Pod; it does not make the service directly reachable from the Mac. The next section assumes the inference service and the robot are both local to the Mac.

## 4. Preview and run a physical rollout

Leave the inference service running and choose a command in a second terminal:

```bash
# Preview: read real camera frames and joint state and request one prediction
# without sending actions to the arm
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/rollout_so101.py shadow

# Physical rollout: runs the same preview, then starts only if you type MOVE
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/rollout_so101.py move
```

If the Mac service uses a custom site configuration, pass the same `--site PATH` to the rollout command. `shadow` accesses hardware; it is not an offline test. Do not proceed to `move` if the preview fails.

**Before typing `MOVE`:** Verify calibration, joint limits, a clear workspace, and an independent way to stop the arm. LeRobot's native robot connection writes motor settings and enables torque. Leaving limits unset does not verify the robot's physical range. `move` starts one rollout with no time limit and no automatic success detection. Press `Ctrl-C` to request a normal stop. **`Ctrl-C` is not an emergency stop** and may not interrupt a pending RPC.

## 5. Calibrate and record: where the settings come from

Use LeRobot to discover the serial ports and cameras. Reuse existing calibration when available; run `lerobot_calibrate` below only to create or update it. Calibration connects to the arm and writes calibration data interactively; stay at the robot. Set the shell variables to your actual serial port, device ID, and calibration directory before running the command.

```bash
tools/soarm101/.venv/bin/lerobot-find-port
tools/soarm101/.venv/bin/lerobot-find-cameras opencv
tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_calibrate \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" \
  --robot.id="$FOLLOWER_ID" --robot.calibration_dir="$FOLLOWER_CAL_DIR"
```

The follower calibration is written to `$FOLLOWER_CAL_DIR/$FOLLOWER_ID.json`. Use that same ID and directory under `robot` in the site YAML. For the leader use `--teleop.type=so101_leader` and the corresponding `--teleop.*` options.

LeRobot does not generate a recording YAML. Use `lerobot-record --help` to write your own: reuse the follower, calibration, and camera settings under `robot` (omit the bridge-only `camera_order`); put leader settings under `teleop`; set `repo_id`, `root`, `single_task`, frame rate, and episode count under `dataset`, with `push_to_hub: false` to keep data local. Set `RECORD_CONFIG` to that file and run:

```bash
tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_record \
  --config_path="$RECORD_CONFIG"
```

After recording, use `meta/info.json` under `dataset.root` to check frame rate, camera names, and dimensions. Keep the training view order and processor configuration with the checkpoint. The bridge does not train models.

## Layout and troubleshooting

- [`scripts/run/`](scripts/run/) contains the user-facing commands, [`src/lerobot_policy_loongforge/`](src/lerobot_policy_loongforge/) contains the bridge, and [`tests/`](tests/) contains regression tests.
- Models, configurations, calibration files, datasets, and reports are stored under `outputs/soarm101/` and are not installed with the bridge package.
- **Version or import mismatch:** Run `tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/check_environment.py --check-transport`.
- **Camera dimensions mismatch:** Check the indices in `site.yaml` against the actual resolutions and make sure the front and wrist cameras are not swapped. **Preview times out:** Check the service logs first to distinguish a service that is not ready, a connection failure, and slow inference. Do not use physical motion to troubleshoot the service.

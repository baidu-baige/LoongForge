# SO-ARM101: LoongForge inference with LeRobot control

English | [简体中文](README_ZH.md)

This tool connects LoongForge's Pi0.5 inference service to LeRobot's SO-ARM101 rollout. LoongForge loads the model and returns actions over RPC. LeRobot reads camera frames and joint state, executes actions, and handles calibration and data collection. The Pick30 workflow is for picking up a cube with two cameras, not for deploying arbitrary checkpoints.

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

## 2. Prepare the configuration and model

Provision the site files and model artifacts under `outputs/soarm101/` separately; they are not shipped with this tool.

| Setup | What to prepare |
|---|---|
| **Mac MPS inference and local control** | In `site.yaml`, check the `service` address, the model directory, digest, and task under `model`, the serial port, cameras, and calibration directory under `robot`, and the `limits` settings. Prepare the model directory separately with the checkpoint, tokenizer, dataset statistics, source configuration, install manifests, and required `runtime_deps`. Relative paths for `model.install_dir` and `robot.calibration_dir` are resolved against the parent of the directory containing the site YAML (`outputs/soarm101/` by default). |
| **Linux / Pod CUDA inference** | In a container with an existing LoongForge CUDA environment, edit `serve_pi05_pick30.yaml` so the checkpoint, tokenizer, dataset statistics, and CUDA device refer to resources available inside the container. This setup does not use the Mac `.venv` or model install directory. |

For a physical rollout on Mac, use a calibrated SO101 follower and match the checkpoint's two camera inputs (`front` and `wrist`) and six-axis joint order. Verify the camera indices and actual resolutions. Do not change resolutions or limits just to bypass an error.

## 3. Start the inference service

Both environments use [`scripts/run/serve.py`](scripts/run/serve.py). Run the command for your setup. The service listens on loopback (`127.0.0.1`) only and does not open the serial port or cameras.

```bash
# Mac MPS: reads outputs/soarm101/configs/site.yaml by default
tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/run/serve.py

# Linux / Pod CUDA: use the container's Python and native eval configuration
PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=0 python3 -B \
  tools/soarm101/scripts/run/serve.py \
  --config outputs/soarm101/configs/serve_pi05_pick30.yaml
```

Wait for `PolicyServer listening` before continuing. The examples use port `10094` on Mac and `10093` on CUDA. On Mac, use `--site PATH` to select a custom site configuration. `--site` and `--config` are mutually exclusive. The Pod command starts a service inside the Pod; it does not make the service directly reachable from the Mac. The next section assumes the inference service and the robot are both local to the Mac.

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

## 5. Calibrate and record demonstrations

Use LeRobot's native commands for calibration and recording. Before recalibrating, check the available arguments: use `--teleop.*` for the leader and `--robot.*` for the follower. Make sure the calibration files are saved where the recording or rollout configuration expects them.

```bash
tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_calibrate --help
```

Before recording, check the leader and follower ports, IDs, calibration directories, and camera settings. Keep `dataset.push_to_hub: false` to save data locally only:

```bash
HF_LEROBOT_HOME="$PWD/outputs/soarm101/datasets" \
  tools/soarm101/.venv/bin/python -IB -m lerobot.scripts.lerobot_record \
  --config_path=outputs/soarm101/configs/record_cube_pick30.yaml
```

To record a single trial, use `record_cube_smoke.json` in the same directory. For manually segmented recording, use `record_cube_manual.yaml`. The bridge does not train models.

## Layout and troubleshooting

- [`scripts/run/`](scripts/run/) contains the user-facing commands, [`src/lerobot_policy_loongforge/`](src/lerobot_policy_loongforge/) contains the bridge, and [`tests/`](tests/) contains regression tests.
- Models, configurations, calibration files, datasets, and reports are stored under `outputs/soarm101/` and are not installed with the bridge package.
- **Version or import mismatch:** Run `tools/soarm101/.venv/bin/python -IB tools/soarm101/scripts/check_environment.py --check-transport`.
- **Camera dimensions mismatch:** Check the indices in `site.yaml` against the actual resolutions and make sure the front and wrist cameras are not swapped. **Preview times out:** Check the service logs first to distinguish a service that is not ready, a connection failure, and slow inference. Do not use physical motion to troubleshoot the service.

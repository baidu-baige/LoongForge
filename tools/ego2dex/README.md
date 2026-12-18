# ego2robot: egocentric human video to Panda + dexterous hand data

[中文](README_ZH.md)

ego2robot converts first-person bimanual manipulation videos into robot
training data. The human hands are removed from the video, a Panda dual arm
with a dexterous hand replays the motion in MuJoCo, the robot is composited
onto the cleaned background, and the result is written as a LeRobot v3.0
dataset.

Supported hands: `allegro`, `leap`, `wuji`, `inspire`, `shadow`, `svh`,
`ability`, `dexhand021` and `sharpa`. The Panda parallel gripper and the
other arm morphologies of the earlier release remain available through
`--robot_type` with the default `--end_effector parallel_gripper`.

## Pipeline

```
load      read and resample the zarr episode
align     build the 18-D state and smoothed actions
mask      SAM3 temporal segmentation of hands, forearms and body
inpaint   ProPainter removes the hands to give a clean background
[depth]   Depth Anything 3 scene depth (optional, --with_depth)
retarget  Panda base placement, arm IK, hand retargeting, rendering, acceptance
lerobot   LeRobot v3.0 dataset (H.264)
validate  dataset checks
demo      side-by-side preview video
```

For dexterous hands, `retarget` writes the same video and trajectory files for
a completed solve regardless of the quality verdict. `run-all` includes both
accepted and rejected episodes in the standard `07_lerobot` dataset. Each
episode keeps its own acceptance fields, and `acceptance.json` summarizes the
verdicts. Export still requires a complete trajectory and matching video frames.

## Installation

The reference environment is the NVIDIA PyTorch 25.06 container (Ubuntu 24.04,
Python 3.12, CUDA 12.9):

```bash
docker build -t ego2robot -f docker/Dockerfile .
docker run --gpus all -it -v $PWD:/workspace/ego2robot ego2robot
```

Outside the container, install torch and torchvision for your CUDA version,
then:

```bash
pip install -r requirements.txt
pip install --no-deps lerobot==0.5.0   # lerobot declares numpy>=2; the pinned stack uses 1.26.4
```

### Robot models

Robot models are not stored in this repository. Download them at pinned
commits and build the normalized MuJoCo models (needs `git` and network
access, about 1 GB):

```bash
python tools/fetch_hand_assets.py          # writes hand_assets/
```

This provides the Panda arm (mujoco_menagerie) and 8 hands. Generated files
contain absolute paths; re-run the script after moving the directory.
The gripper robots (jaco, sawyer, SO-ARM101) reuse the models in
`tools/ego2gripper/models`.

**Sharpa** is not downloaded by the script. Obtain the official Do-As-I-Do
release (<https://github.com/malik-group/do-as-i-do>, commit `824591b8`) and
point the pipeline at it:

```bash
export EGO2ROBOT_SHARPA_UPSTREAM=/path/to/do-as-i-do
export PYTHONPATH=$EGO2ROBOT_SHARPA_UPSTREAM/retargeting:$PYTHONPATH
```

### Perception models (full pipeline only)

The bundled example starts after these steps, so it does not need them.

| Step | Project (tested commit) | Setting |
|---|---|---|
| mask | facebookresearch/sam3 (`f1647e8d`) + checkpoint | `pip install -e sam3`; `--sam3_checkpoint` or `EGO2ROBOT_SAM3_CKPT` |
| inpaint | sczhou/ProPainter (`32678252`) + weights | `EGO2ROBOT_PROPAINTER_DIR` (default `third_party/ProPainter`) |
| depth | ByteDance-Seed/depth-anything-3 (`3d835ec1`) + DA3-BASE weights | `pip install -e depth-anything-3`; `--model_id` or `EGO2ROBOT_DA3_MODEL_DIR` |

## Example: case_01

`examples/case_01/` is one 183-frame pick-and-place episode (640x480): the raw
zarr episode in `input/`, the outputs of the load, align, mask and inpaint
steps, and an arm seed. Retarget it onto one hand:

```bash
bash tools/ego2dex/examples/run_case_01.sh allegro   # output: tools/ego2dex/examples/output/case_01_allegro/
```

Main outputs in the result directory:

| File | Content |
|---|---|
| `robot_on_bg.mp4` | robot composited onto the inpainted background |
| `contact_sheet.jpg`, `review_*.jpg` | still frames for review |
| `independent_validation.json` | acceptance result and error metrics |
| `trajectory.npz`, `scene.xml` | solved joint trajectory and MuJoCo scene |
| `motor_actions.npz` | per-frame motor commands of the hand |

The example sets `EGO2ROBOT_ARM_INITIALIZER=examples/case_01/arm_seed`, an
accepted Sharpa arm trajectory for this episode. The seed is a starting
point for the current solver. Set the variable to an empty string to solve
from the initial pose instead.

## New episodes

Input is a directory of EgoVerse-style zarr v3 episodes (images, 21-point
hand tracks, head pose, camera intrinsics); `examples/case_01/input` is one.
Run Sharpa first, then reuse its arm trajectory as the seed for the other
hands. Use one `--output_dir` per hand, because the state dimension of the
dataset differs between hands:

```bash
python cli.py run-all --robot_type panda --end_effector sharpa \
  --input_dir examples/case_01/input --output_dir out_sharpa \
  --sam3_checkpoint <sam3.pt> --device cuda:0

export EGO2ROBOT_ARM_INITIALIZER=out_sharpa/06_retarget_sharpa/_render
python cli.py run-all --robot_type panda --end_effector allegro \
  --input_dir examples/case_01/input --output_dir out_allegro \
  --sam3_checkpoint <sam3.pt> --device cuda:0
```

The seed directory may hold one result or one subdirectory per episode. An
accepted Sharpa result contains `arm_seed.npz` (static base poses and arm
joints), so the Sharpa meshes are not needed when it is reused. Only results
that passed acceptance are used; hands and all task, contact and view checks
are solved again. Without a seed the arm solve starts from the initial pose.

Results are written to `<output_dir>/06_retarget_<hand>/_render/<ep>/` and the
dataset to `<output_dir>/07_lerobot/`. `--episodes <ep>` restricts a run to
selected episodes. The dataset follows `--target_fps` and `run-all` checks it
(`validate`) once it is written. The episodes table records the rotation
policy and both acceptance results in `acceptance/*` columns (for example
`acceptance/original_passed`, `acceptance/stable_passed`,
`acceptance/repaired_frames`), so a dataset shows whether an episode passed
against its original rotations or only after repair.

Useful `run-all` options for the hands: `--acceptance_profile`
(`mild` default, `strict`, `loose_b`), `--hand_initializer` (`off`,
`v28`, `v28-v29`), `--hand_rotation_policy` (`stabilize` default,
`original`), `--hand_depth_mode` (`alpha` default, `depth-aware`).

The hand initializer is an optional recovery used only after the normal hand
solve is rejected. `v28` keeps the current finger posture and searches a new
arm/base initialization. `v28-v29` also tries a collision-aware initialization
of the arm, base and hand motors. Both can add substantial solve time. Neither
relaxes acceptance checks. The optimized launcher leaves this recovery off by
default.
Individual steps can be run with `python cli.py <step> --help`
(`load`, `align`, `mask`, `inpaint`, `depth`, `retarget`, `lerobot`,
`validate`, `demo`, `export`).

### Optimized runs

Run this from the LoongForge repository root after installing the dependencies
and fetching the hand and perception models described above:

```bash
bash tools/ego2dex/run_optimized.sh \
  --input_dir /path/to/zarr-episodes --output_dir ./ability-output \
  --end_effector ability --sam3_checkpoint /path/to/sam3.pt --device cuda:0
```

The launcher configures Panda and hand solver workers for all nine hand models.
With one selected episode, Panda arms, alpha compositing, a fresh output folder,
and shared caching off, it runs SAM3 and ProPainter while Panda IK runs. If the
first Panda trajectory fails its check, the hand solver can try that trajectory
while preprocessing finishes. The hand candidate must pass the same final
acceptance checks. Otherwise the pipeline runs complete Panda recovery.

After Panda runs out of candidates, the pipeline skips a second hand solve
only if the rebuilt solver inputs and completed rejected result match. It runs
independent checks again on that result. An incompatible seed or incomplete
trial triggers another solve. A completed run writes `acceptance.json` with
`accepted`, `review`, or `rejected` for each exported episode.

The default launcher disables the optional extra hand-pose recovery attempts
described above. To compare with these pipeline optimizations disabled, pass
`--no-seed-first --no-parallel-front --no-overlap-hand --no-reuse-rejected-hand`.

For repeated runs on the same input, `--shared-cache front` reuses readout,
alignment, segmentation and inpainting. `--shared-cache all` also reuses Panda IK.
Use a fresh output folder per run. `EGO2ROBOT_SHARED_CACHE_DIR` selects an
independent cache directory, defaulting to `~/.cache/ego2dex`. Shared caching
and batch runs use the regular stage order and retain solver parallelism.
Each hand still solves and validates its own trajectory.

Panda base placement observes the same left/right geometry constraints for all
nine hands. Palm-direction checks use each model's own anatomical frame. A
new initial pose is evaluated if a majority of the valid sampled frames show a
reversed palm. Sharpa keeps its native solver and validation and shares geometry and video checks for both
rotation references. Ordered frame evaluation can use more workers through
`EGO2ROBOT_SHARPA_FRAME_WORKERS`. It defaults to one because two workers were
slower on the tested 87-frame episode.

### Video without hand tracks (Path B)

`python cli.py path-b` turns a plain video into an EgoVerse-style episode with
WiLoR hand reconstruction and optional Dyn-HaMR refinement. It needs the WiLoR
source (`--wilor_repo`), its checkpoint and detector, and the MANO right-hand
model (`--mano_dir` or `EGO2ROBOT_MANO_DIR`). See `python cli.py path-b --help`.

## Environment variables

| Variable | Purpose |
|---|---|
| `EGO2ROBOT_HAND_ASSETS` | normalized hand models (default `hand_assets/normalized`) |
| `EGO2ROBOT_MENAGERIE_DIR` | mujoco_menagerie checkout (default `hand_assets/vendor/mujoco_menagerie`) |
| `EGO2ROBOT_SHARPA_UPSTREAM` | official Do-As-I-Do checkout for Sharpa |
| `EGO2ROBOT_ARM_INITIALIZER` | arm seed directory (see above) |
| `EGO2ROBOT_ELASTIC_WORKERS` | parallel workers for registered hand frame evaluation (1 for the direct CLI, 2 in the optimized launcher) |
| `EGO2ROBOT_ACCEPTANCE_PROFILE`, `EGO2ROBOT_HAND_INITIALIZER` | defaults for the options of the same name |
| `EGO2ROBOT_SAM3_CKPT`, `EGO2ROBOT_PROPAINTER_DIR`, `EGO2ROBOT_PROPAINTER_STAGE_ROOT`, `EGO2ROBOT_DA3_MODEL_DIR` | perception models |
| `MUJOCO_GL` | `osmesa` (default in the container) or `egl` |

The solver settings used for the published results are in
`steps/config.py` (`HAND_SOLVER_DEFAULTS`); each can be overridden through
its environment variable.

## Notes

- Rendering: results were verified with OSMesa. EGL is faster, but on some
  GPUs it produced corrupted frames. Compare a few frames against OSMesa before
  switching.
- Solve time is minutes to hours per episode and hand, depending on the
  episode length and the CPU. Set `EGO2ROBOT_ELASTIC_WORKERS` to use more cores
  for the registered hands.
- Episodes without camera intrinsics borrow them from another episode in the
  same directory.
- If the mask step fails inside triton with a `UnicodeDecodeError`, the
  host's `ldconfig -p` output contains non-UTF-8 bytes. Put a wrapper first on
  `PATH` (or bind it over `/sbin/ldconfig` in the container) that filters it:
  `/sbin/ldconfig.real "$@" | LC_ALL=C tr -cd '\11\12\15\40-\176'`.
- The hand models come from public descriptions and have not been checked
  against hardware calibration.

## License

Apache-2.0, see `LICENSE`. Robot models, perception models and Python packages
keep their own licenses; see `THIRD_PARTY_NOTICES.md`. ProPainter is licensed
for non-commercial use only.

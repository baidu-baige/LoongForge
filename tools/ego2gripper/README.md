# ego2gripper — EgoVerse to 16 Dual-Arm Morphologies LeRobot Dataset Pipeline

Convert first-person (ego) bimanual manipulation videos into **LeRobot v3.0 training data for 16 dual-arm robot morphologies**. Each morphology uses its own MuJoCo model, joint layout, end-effector/TCP calibration, and gripper mapping, following the retargeting approach from Qwen-RobotManip (Eq. 1/2/3).

The core flow is: what the human does, the robot replays the same motion in MuJoCo, the robot is composited into the real background after the human hands are removed, and a LeRobot dataset is written.

## Release Notes

The 2026-12-17 release `optim-gripper-20261217-view-reuse-frontend-cache` adds two optimizations on top of the unified enhanced pipeline. Both are enabled by default and cover all 16 morphologies.

| Optimization | Description | Measured effect |
|---|---|---|
| Camera geometry reuse | Robot mesh projections are shared within the same frame and the same pose evaluation. Workspace occlusion and gripper occlusion calculations reuse the same projection. | Across 16 morphologies and 48 paired full clips, cumulative wall time dropped 8.0%. The arm and static-base solve stage dropped 9.2%. All 48 exported joint trajectories match bit for bit. |
| Shared frontend cache | Loading, alignment, SAM3 masks, ProPainter background completion, and locally identifiable DA3 depth are cached per stage and per episode and reused across morphologies. | Repeated frontend work on a 445-frame clip dropped from about 393 seconds to 14.7 seconds, a reduction of about 96%. |

Both optimizations generate cache keys from input content, parameters, camera calibration, models, and related code. Cache hits re-verify artifact content. Concurrent jobs that share a cache key build it exactly once. Arm solving, rendering, acceptance, and export still run for every job.

The shared Sharpa compatibility path keeps only the mapping implementations used by the current callers: `coupled_mapping.py`, `coupled_mapping_v6.py`, `coupled_mapping_v17.py`, `coupled_mapping_v22.py`, `coupled_mapping_v53.py`, and `coupled_mapping_v54.py`. Older unreferenced mapping revisions are omitted.

## Pipeline

```text
load (read/clean/resample zarr data)
  -> align (build 16-D state + smooth actions)
  -> mask (SAM3 temporal segmentation of visible body, hands, and forearms)
  -> inpaint (ProPainter removes hands to produce a clean background)
  [-> depth (Depth Anything 3 scene depth)]        # optional: run-all --with_depth
  -> retarget (dual-base search + morphology-aware IK + depth-aware/alpha compositing)
  -> lerobot (write LeRobot v3.0 dataset, H.264)
  -> demo (composited video and contact sheet)
```

## Directory Layout

```text
ego2gripper/
├── cli.py                  # Unified entry point: python cli.py <subcommand>
├── gripper_cli.py          # Gripper cache entry; supports Orientation17 cache and run-all
├── pipeline.py             # run-all orchestration (fixed 01_load..08_demo subdirectories)
├── requirements.txt        # Core dependencies
├── models/                 # Local Jaco, Sawyer gripper, and SO-ARM101 assets
├── steps/
│   ├── config.py           # Centralized paths; EGO2ROBOT_* environment overrides
│   ├── loader.py           # Step 1 data loading/cleaning
│   ├── path_b.py           # Path B: pure video -> WiLoR/DynHaMR -> EgoVerse-like Zarr
│   ├── action_alignment.py # Step 2 action construction
│   ├── hand_mask.py        # Step 3 SAM3 body/hand/forearm temporal segmentation
│   ├── inpaint.py          # Step 4 ProPainter background completion
│   ├── depth_estimate.py   # Step 5 optional DA3 depth estimation
│   ├── gauss_recon.py      # Preserved upstream DVLT module
│   ├── gauss/              # DVLT inference, SLAM projection, and export
│   ├── camera_geometry.py  # Camera geometry utilities
│   ├── camera_motion.py    # Camera motion estimation
│   ├── camera_selfcal.py   # Camera self-calibration
│   ├── frontend.py         # Frontend orchestration with optional shared caching
│   ├── frontend_cache.py   # Content-checked frontend cache implementation
│   ├── robot_registry.py   # Registry of 16 morphologies and MJCF/gripper combinations
│   ├── robot_retarget.py   # Step 6 compatibility facade and CLI entry point
│   ├── retarget/           # Step 6 target, IK, base-search, collision, and render modules
│   ├── end_effectors/      # Shared gripper solve, recovery, render, and validation for all arms
│   ├── hands/              # Shared arm, hand, and camera helper modules
│   ├── sharpa/             # Shared TCP, collision, camera, and kinematics modules
│   ├── recovery17/         # Recovery-related modules
│   ├── lerobot_writer.py   # Step 7 LeRobot v3.0 dataset writer
│   ├── export_hdf5.py      # Step 7b optional HDF5 exporter
│   └── validate.py         # Health checks
└── tests/                  # Camera, Path B, and DynHaMR tests
```

## Supported Morphologies

All 16 morphologies share `steps.end_effectors.runner.run_case`. Select one with `--robot_type`.

```text
panda, xarm7, arx_l5, piper, yam, fr3, ur5e, ur10e,
kinova_gen3, sawyer, iiwa, jaco, viperx, widowx, aloha_agilex, so_arm101
```

`steps/robot_registry.py` stores morphology parameters. `steps/end_effectors/morphology.py` provides the native model, TCP, gripper coupling, degrees of freedom, and capabilities. `steps/end_effectors/panda_gripper.py` is a read-only compatibility facade for older scripts; it delegates to the shared backend and contains no independent numerical implementation.

## Default Configuration

| Item | Default |
|---|---|
| Acceptance profile | `balanced`, the only supported profile |
| TCP position | ≤ 10 mm |
| TCP rotation | ≤ 0.30 rad |
| Work-region occlusion | Mean ≤ 10%, max ≤ 50% |
| Hand-proximal occlusion | Mean ≤ 10% |
| Arm image fraction | Max ≤ 70% |
| Iteration budget | 24 |
| Recovery attempts | 4 |
| Pixel repair trials | Up to 20 |
| Candidate parallelism | 8 processes |
| Base-search parallelism | 4 processes |
| Frame-block evaluation | 2 processes |
| Base-side constraint | At least 9 cm from the centerline on each side |
| Rotation polish | Up to 6 SQP iterations, then 1 projection step if needed |
| Frontend cache | Enabled by default |

Native collisions, joint limits, finger coupling, rigid mounts, configured speed caps, the original camera, timestamps, and video completeness are all part of acceptance. Complete results that fail quality are still written to LeRobot with quality labels. Engineering completeness and quality acceptance are tracked separately.

## Usage

### Run the full pipeline from raw Zarr

```bash
python gripper_cli.py run-all \
  --input_dir <egoverse_zarr_dir> \
  --output_dir <output_root> \
  --robot-type panda \
  --episodes <ep1> <ep2>
```

Common optional flags include `--with_depth`, `--depth_mode alpha`, `--skip_depth`, `--gripper-optimize-jaws`, `--gripper-recovery-attempts`, `--gripper-max-iterations`, and `--gripper-pixel-repair-trials`.

### Run from an existing Orientation17 cache

```bash
python gripper_cli.py \
  --orientation-cache <cache_root> \
  --reference-dir <reference_root> \
  --robot-type panda \
  --output-dir <output_dir>
```

`--rotation-policy` accepts `original` and `stabilize`, with `stabilize` as the default. `--review-profile` currently supports only `balanced`.

### Frontend cache control

The cache defaults to `$XDG_CACHE_HOME/ego2gripper/gripper_frontend_v1`, or `~/.cache/ego2gripper/gripper_frontend_v1` if XDG is unset. `EGO2ROBOT_FRONTEND_SHARED_ROOT` selects its parent directory. `EGO2ROBOT_FRONTEND_CACHE` or `--frontend-cache` selects the directory directly, with the command-line option taking precedence.

```bash
# Use a separate cache directory
python gripper_cli.py run-all --frontend-cache /path/to/cache \
  --input_dir <zarr> --output_dir <output_root> --robot-type panda

# Disable caching
python gripper_cli.py run-all --no-frontend-cache \
  --input_dir <zarr> --output_dir <output_root> --robot-type panda
```

`EGO2ROBOT_FRONTEND_CACHE` sets the cache root. Input, output, and cache directories should be separate. Use a fresh output directory for every run.

## Acceptance and Output

After rendering, the model is reloaded and independently validated against both the original target and the current target. `independent_validation.json` gives the final verdict, and `original_reference_validation.json` gives the original-target verdict.

The `checks` block covers base sides, TCP position, TCP rotation, original-orientation angle, joint limits, speed caps, coupling, rigid mount, native arm collisions, all-frame pixels, and video completeness.

Per-episode quality labels are stored under `07_lerobot/meta/gripper_quality/`.

| Field | Meaning |
|---|---|
| `quality_passed` | Whether the final independent acceptance passed |
| `failed_checks` | Individual checks that did not pass |
| `visual_review_pending` | Whether manual visual review is still pending |
| `included_despite_quality_failure` | Whether the episode was exported despite a quality failure |
| `export_policy` | Export policy, currently `all_completed` |

## Optimizations

### Camera geometry reuse

`steps/end_effectors/view.py` and `view_base.py` share robot mesh projections within the same frame and the same pose evaluation. Workspace occlusion and gripper occlusion calculations reuse the same projection. Camera frustum bounds and workspace outlines are reused across the same target sequence. Projections are recomputed after every pose change, so geometric constraints and Jacobians remain identical to the original implementation.

This change was validated on 16 morphologies and 48 paired full clips. Cumulative wall time dropped from 303.40 minutes to 279.16 minutes.

### Frontend cache

`steps/frontend.py` orchestrates the frontend stages. The cache key covers raw input content, frame range, timing information, camera calibration, processing parameters, models, and related code. Each stage verifies its artifacts before publishing to the cache. Concurrent jobs use file locks so that a given key is built exactly once. On a cache hit, the result is copied into the job output directory.

`frontend_cache.json` in the job output records hits, builds, and wall time for each stage.

## Known Limitations

- Upstream DVLT Gaussian reconstruction and related camera modules are retained as source files. The gripper `run-all` entrypoint does not expose `--with_gauss` or the `gauss-recon` subcommand.
- All 16 morphologies were verified for engineering compatibility and complete export. Real quality outcomes depend on each sample and its own independent report.
- SO-ARM101 still exceeds position and rotation limits on some samples, and those rejections remain labeled in the reports.
- The base is static for the whole clip. Real mounting surfaces have not been validated.
- Configured speed, contact, dynamics, hardware execution, and training effects have not been certified.
- EGL can produce large black gaps on newer MuJoCo versions. Use `MUJOCO_GL=osmesa` on GPU machines.
- With `--with_depth`, DA3 estimates scene depth from the inpainted background while retargeting renders robot depth. Pixels are replaced only where the robot is closer to the camera than the background. Use `--skip_depth` or `--depth_mode alpha` to fall back to the original mask/alpha compositing.
- Video playback and MD5 checks have been verified on 30 fps, 10-second clips.

## External References

- EgoVerse: `EgoVerse` on Hugging Face or an internal mirror
- LeRobot v3.0: <https://github.com/huggingface/lerobot>

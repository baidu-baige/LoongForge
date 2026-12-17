# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""
run-all orchestration: call each step's run(args) in order, automatically feed
one step's output directory into the next, and store intermediate artifacts in
fixed subdirectories under --output_dir.

Pipeline (--with_depth inserts depth after inpaint for z-buffer compositing):
    load -> align -> mask -> inpaint [-> depth] -> retarget -> lerobot -> demo

Fixed subdirectory names:
    01_load/   02_align/   03_mask/   04_inpaint/
    05_depth/ (optional)   06_retarget/   07_lerobot/   08_demo/

Individual commands (load/align/mask/inpaint/depth/retarget/lerobot/validate/demo
in cli.py) still require all input and output paths explicitly. This supports
isolated debugging and nonstandard directory layouts. run-all is simply a fixed
orchestration of those individual run() functions.

Usage:
    python cli.py run-all --input_dir <zarr-dir> --output_dir <output-root> [--episodes ...]
    python cli.py run-all --input_dir <zarr-dir> --output_dir <output-root> --with_depth
"""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from steps import robot_retarget
from steps.frontend import prepare_frontend
from steps.robot_registry import ROBOT_SPECS


def build_arg_parser():
    """Build the argument parser for the run-all subcommand."""
    ap = argparse.ArgumentParser(
        description="run-all: convert EgoVerse zarr to a LeRobot v3.0 dataset and result preview in one command"
    )
    ap.add_argument("--input_dir", required=True, help="Raw EgoVerse zarr directory (for example, bimanual_sample/)")
    ap.add_argument(
        "--output_dir",
        required=True,
        help="Output root containing intermediate artifacts in fixed subdirectories",
    )
    ap.add_argument("--episodes", nargs="*", default=None, help="Episode directory names to process (default: all)")
    cache = ap.add_mutually_exclusive_group()
    cache.add_argument(
        "--frontend-cache",
        "--frontend_cache",
        type=Path,
        help="Override the shared, content-checked frontend cache directory",
    )
    cache.add_argument(
        "--no-frontend-cache",
        "--no_frontend_cache",
        dest="frontend_cache",
        action="store_const",
        const=None,
        help="Run all frontend stages without reading or writing the cache",
    )
    default_cache = (
        Path(os.environ["EGO2ROBOT_FRONTEND_SHARED_ROOT"]) / "frontend_cache_v1"
        if os.environ.get("EGO2ROBOT_FRONTEND_SHARED_ROOT")
        else Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ego2robot" / "gripper_frontend_v1"
    )
    ap.set_defaults(frontend_cache=Path(os.environ.get("EGO2ROBOT_FRONTEND_CACHE") or default_cache))
    ap.add_argument("--end_effector", "--end-effector", choices=("parallel_gripper",), default="parallel_gripper")
    ap.add_argument(
        "--motion_backend",
        "--motion-backend",
        choices=("shared",),
        default="shared",
        help="Parallel-gripper optimization backend; shared enables the morphology-aware continuous/base/pose optimizer",
    )
    ap.add_argument(
        "--hand_rotation_policy",
        "--hand-rotation-policy",
        choices=("original", "stabilize"),
        default="stabilize",
        help="Registered hands: stabilize source orientation jumps while retaining original-reference audits",
    )
    ap.add_argument(
        "--gripper_review_profile",
        "--gripper-review-profile",
        "--review-profile",
        choices=("balanced",),
        default="balanced",
    )
    ap.add_argument(
        "--gripper_recovery_attempts", "--gripper-recovery-attempts", "--recovery-attempts", type=int, default=4
    )
    ap.add_argument("--gripper_max_iterations", "--gripper-max-iterations", "--max-iterations", type=int, default=24)
    ap.add_argument(
        "--gripper_pixel_repair_trials", "--gripper-pixel-repair-trials", "--pixel-repair-trials", type=int, default=20
    )
    ap.add_argument("--gripper_optimize_jaws", "--gripper-optimize-jaws", "--optimize-jaws", action="store_true")
    ap.add_argument("--hand_depth_mode", choices=("alpha", "depth-aware"), default="alpha")
    ap.add_argument(
        "--robot_type",
        "--robot-type",
        choices=tuple(sorted(ROBOT_SPECS)),
        default="panda",
        help="Target dual-arm morphology (default: panda)",
    )
    ap.add_argument("--target_smooth_window", type=int, default=11)
    ap.add_argument("--target_smooth_polyorder", type=int, default=3)
    ap.add_argument("--target_orientation_sigma", type=float, default=6.0)

    # Expose the few required downstream options that cannot use convenient
    # defaults at the run-all level. Other tunable options retain each step's
    # defaults, matching the individual commands.
    ap.add_argument("--target_fps", type=float, default=30.0, help="Step 1 target FPS")
    ap.add_argument("--action_skip", type=int, default=5, help="Step 2 action lookahead steps")
    ap.add_argument("--sam3_checkpoint", default=None, help="Step 3 SAM3 checkpoint (or set EGO2ROBOT_SAM3_CKPT)")
    ap.add_argument("--device", default="cuda:0", help="Step 3 inference device")
    ap.add_argument("--body_prompt", default="person", help="SAM3 text prompt for visible human body")
    ap.add_argument(
        "--mask_mode",
        choices=("both", "person", "arms"),
        default="both",
        help="SAM3 tracks: both, person text only, or arm boxes only",
    )
    ap.add_argument("--no_body", action="store_true", help="Deprecated alias for --mask_mode arms")
    ap.add_argument(
        "--with_depth",
        action="store_true",
        help=(
            "Insert DA3 depth estimation after inpaint and write 05_depth/; "
            "requires the official depth-anything-3 package"
        ),
    )
    ap.add_argument(
        "--depth_mode",
        choices=("depth-aware", "alpha"),
        default="depth-aware",
        help="depth-aware uses scene/robot depth for occlusion; alpha uses the original mask composite",
    )
    ap.add_argument(
        "--depth_epsilon",
        type=float,
        default=0.02,
        help="Depth occlusion margin in meters; the robot must be closer than the background by this amount",
    )
    ap.add_argument(
        "--depth_temporal_window", type=int, default=5, help="Positive odd temporal median window for depth compositing"
    )
    ap.add_argument(
        "--depth_transition_width",
        type=float,
        default=0.04,
        help="Smooth depth-occlusion transition half-width in meters",
    )
    ap.add_argument("--skip_depth", action="store_true", help="Skip depth estimation and use alpha compositing")
    return ap


def run(args):
    """Run load->align->mask->inpaint[->depth]->retarget->lerobot->demo."""
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    raw_fps = float(getattr(args, "target_fps", 30.0))
    if raw_fps <= 0:
        raise ValueError(f"target_fps must be positive, got {raw_fps}")
    # ProPainter's --save_fps only accepts an integer. Use one normalized rate
    # for state resampling, intermediate videos, LeRobot timestamps, and demo.
    pipeline_fps = max(1, int(round(raw_fps)))

    requested_with_depth = bool(getattr(args, "with_depth", False))
    requested_depth_mode = getattr(args, "depth_mode", "depth-aware")
    skip_depth = bool(getattr(args, "skip_depth", False))
    # Depth is both estimated and consumed only in depth-aware mode.  The
    # explicit alpha/skip switches keep the previous mask-only pipeline intact.
    with_depth = requested_with_depth and requested_depth_mode == "depth-aware" and not skip_depth
    effective_depth_mode = "depth-aware" if with_depth else "alpha"
    dir_align = root / "02_align"
    dir_mask = root / "03_mask"
    dir_inpaint = root / "04_inpaint"
    dir_depth = root / "05_depth"
    dir_retarget = root / "06_retarget"
    dir_lerobot = root / "07_lerobot"
    dir_demo = root / "08_demo"
    n_steps = 8

    prepared_episodes = prepare_frontend(args, root, pipeline_fps, with_depth)
    episodes = args.episodes if prepared_episodes is None else prepared_episodes
    if prepared_episodes == []:
        raise ValueError("No aligned episodes are available for retargeting")

    print("\n" + "=" * 60)
    print(f"[6/{n_steps}] Retarget: {args.robot_type} dual-arm retargeting + rendering + composite")
    print("=" * 60)
    robot_retarget.run(
        SimpleNamespace(
            robot_type=args.robot_type,
            end_effector="parallel_gripper",
            motion_backend="shared",
            zarr_dir=args.input_dir,
            bg_dir=str(dir_inpaint),
            mask_dir=str(dir_mask),
            state_dir=str(dir_align),
            output_dir=str(dir_retarget),
            episodes=episodes,
            fps=pipeline_fps,
            scene_depth_dir=str(dir_depth) if with_depth else None,
            depth_mode=effective_depth_mode,
            depth_epsilon=args.depth_epsilon,
            depth_temporal_window=args.depth_temporal_window,
            depth_transition_width=args.depth_transition_width,
            hand_rotation_policy=args.hand_rotation_policy,
            gripper_review_profile=args.gripper_review_profile,
            gripper_recovery_attempts=args.gripper_recovery_attempts,
            gripper_max_iterations=args.gripper_max_iterations,
            gripper_pixel_repair_trials=args.gripper_pixel_repair_trials,
            gripper_optimize_jaws=args.gripper_optimize_jaws,
            target_smooth_window=args.target_smooth_window,
            target_smooth_polyorder=args.target_smooth_polyorder,
            target_orientation_sigma=args.target_orientation_sigma,
        )
    )

    print("\n" + "=" * 60)
    print(f"[7/{n_steps}] LeRobot: native independent commands and quality labels")
    from steps.end_effectors.dataset import write_dataset

    dataset_writer = write_dataset
    dataset_writer(
        SimpleNamespace(
            ik_dir=str(dir_retarget),
            state_dir=str(dir_align),
            bg_video_dir=str(dir_retarget),
            output_dir=str(dir_lerobot),
            tmp_dir=str(dir_lerobot / "_tmp_av1"),
            episodes=episodes,
            fps=pipeline_fps,
        )
    )

    print("\n" + "=" * 60)
    print(f"[8/{n_steps}] Demo: result video and contact sheet")
    from steps.end_effectors.demo import run as write_demo

    write_demo(SimpleNamespace(ik_dir=str(dir_retarget), output_dir=str(dir_demo), episodes=episodes))

    print("\n" + "=" * 60)
    print(f"run-all complete. LeRobot dataset -> {dir_lerobot}")
    print(f"                  Result preview -> {dir_demo}")
    print("=" * 60)


def main():
    """Entry point for the run-all command."""
    args = build_arg_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()

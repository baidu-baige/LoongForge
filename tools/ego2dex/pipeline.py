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

from steps import (
    loader,
    action_alignment,
    hand_mask,
    inpaint,
    depth_estimate,
    robot_retarget,
    lerobot_writer,
    validate,
    demo_grid,
)
from steps.robot_registry import ROBOT_SPECS


def build_arg_parser():
    """Build the argument parser for the run-all subcommand."""
    ap = argparse.ArgumentParser(
        description="run-all: convert EgoVerse zarr to a LeRobot v3.0 dataset and 3x3 demo in one command"
    )
    ap.add_argument("--input_dir", required=True, help="Raw EgoVerse zarr directory (for example, bimanual_sample/)")
    ap.add_argument(
        "--output_dir",
        required=True,
        help="Output root containing intermediate artifacts in fixed subdirectories",
    )
    ap.add_argument("--episodes", nargs="*", default=None, help="Episode directory names to process (default: all)")
    ap.add_argument(
        "--end_effector",
        "--end-effector",
        choices=(
            "parallel_gripper",
            "sharpa",
            "allegro",
            "leap",
            "wuji",
            "inspire",
            "shadow",
            "svh",
            "ability",
            "dexhand021",
        ),
        default="parallel_gripper",
    )
    ap.add_argument(
        "--hand_rotation_policy",
        "--hand-rotation-policy",
        choices=("original", "stabilize"),
        default="stabilize",
        help="Registered hands: stabilize source orientation jumps while retaining original-reference audits",
    )
    ap.add_argument(
        "--acceptance_profile",
        "--acceptance-profile",
        choices=("mild", "strict", "loose_b"),
        default=os.environ.get("EGO2ROBOT_ACCEPTANCE_PROFILE", "mild"),
        help="Registered hands acceptance: mild=10mm/0.25rad/8%%-35%%-8%% occlusion; strict retains 5mm/0.15rad/5%%-25%%-5%%",
    )
    ap.add_argument(
        "--hand_initializer",
        "--hand-initializer",
        choices=("v28-v29", "v28", "off"),
        default=os.environ.get("EGO2ROBOT_HAND_INITIALIZER", "v28-v29"),
        help="Registered hands: v28 arm-only recovery followed by collision-aware v29 recovery; v28 selects only v28, off disables both",
    )
    ap.add_argument("--hand_depth_mode", choices=("alpha", "depth-aware"), default="alpha")
    ap.add_argument(
        "--robot_type",
        choices=tuple(sorted(ROBOT_SPECS)),
        default="panda",
        help="Target dual-arm morphology (default: panda)",
    )
    ap.add_argument(
        "--ik_solver",
        choices=("dls", "mink"),
        default="mink",
        help="IK solver; mink uses differential QP (default), while dls uses the MuJoCo Jacobian",
    )
    ap.add_argument(
        "--base_search_mode",
        choices=("original", "balanced", "slow", "fast"),
        # default="original",
        default="balanced",
        help="Base-pose search mode (default: balanced)",
    )
    ap.add_argument(
        "--enable_base_orientation_search",
        action="store_true",
        help="Use the exhaustive paper pitch/yaw/roll grid.",
    )
    ap.add_argument(
        "--trajectory_orientation_base_search",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=("Search six bounded base orientations using whole-trajectory pose reachability (default: disabled)."),
    )
    ap.add_argument(
        "--base_pullback",
        type=float,
        default=0.0,
        help="Move both arm mounts backward from the head gaze direction, in meters (default: disabled)",
    )
    ap.add_argument(
        "--max_jump_rad",
        type=float,
        default=0.0,
        help="Maximum per-frame joint displacement during IK postprocessing, in radians (0 disables it)",
    )
    ap.add_argument(
        "--motion_continuity",
        "--motion-continuity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reconstruct continuous collision-aware arm trajectories (default enabled)",
    )
    ap.add_argument(
        "--global_posture",
        "--global-posture",
        action="store_true",
        help="Experimental whole-trajectory posture refinement",
    )
    ap.add_argument(
        "--joint_pose",
        "--joint-pose",
        action="store_true",
        help="Experimental Panda joint base and whole-episode jaw symmetry selection",
    )
    ap.add_argument(
        "--motion_max_velocity", type=float, default=3.0, help="Arm joint velocity bound in rad/s for retargeting"
    )
    ap.add_argument(
        "--motion_position_tolerance",
        type=float,
        default=0.005,
        help="Maximum continuous-trajectory target error in metres",
    )
    ap.add_argument(
        "--mink_continuity_max_step",
        type=float,
        default=0.35,
        help=(
            "Mink maximum joint displacement from the previous frame during one solve, "
            "in radians (0 disables the hard bound)"
        ),
    )
    ap.add_argument(
        "--mink_continuity_cost",
        type=float,
        default=0.2,
        help="Mink soft posture cost toward the previous frame (0 disables it)",
    )
    ap.add_argument(
        "--target_smooth_window",
        type=int,
        default=11,
        help="Savitzky-Golay window for retarget targets (0 disables smoothing)",
    )
    ap.add_argument(
        "--target_smooth_polyorder", type=int, default=3, help="Savitzky-Golay polynomial order for retarget targets"
    )
    ap.add_argument(
        "--target_orientation_sigma",
        type=float,
        default=6.0,
        help="Gaussian quaternion smoothing sigma in frames (0 disables it)",
    )
    ap.add_argument(
        "--no_trajectory_refine", action="store_true", help="Disable whole-episode refinement after frame-wise Mink IK"
    )
    ap.add_argument("--trajectory_refine_position_weight", type=float, default=1.0)
    ap.add_argument("--trajectory_refine_orientation_weight", type=float, default=0.05)
    ap.add_argument("--trajectory_refine_velocity_weight", type=float, default=0.2)
    ap.add_argument("--trajectory_refine_acceleration_weight", type=float, default=1.0)
    ap.add_argument("--trajectory_refine_home_weight", type=float, default=0.002)
    ap.add_argument("--trajectory_refine_joint_margin_weight", type=float, default=0.05)
    ap.add_argument("--trajectory_refine_joint_margin_fraction", type=float, default=0.10)
    ap.add_argument("--trajectory_refine_collision_weight", type=float, default=4.0)
    ap.add_argument("--trajectory_refine_collision_safe_distance", type=float, default=0.015)
    ap.add_argument(
        "--trajectory_refine_position_tolerance",
        type=float,
        default=0.005,
        help="Hard per-frame TCP position tolerance in meters",
    )
    ap.add_argument("--trajectory_refine_max_nfev", type=int, default=20)
    ap.add_argument(
        "--primary_trajectory_opt",
        action="store_true",
        help=(
            "Gray-scale switch (Scope C): make whole-trajectory optimization "
            "the primary producer of the retarget trajectory (analytic "
            "Jacobian; frame-wise Mink pass becomes a branch initializer). "
            "Disabled by default."
        ),
    )
    ap.add_argument(
        "--trajectory_refine_primary_max_nfev",
        type=int,
        default=100,
        help="least_squares max_nfev used when --primary_trajectory_opt is set",
    )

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
    ap.add_argument(
        "--depth_align", action="store_true", help="Experimental hand-keypoint alignment for DA3 depth (off by default)"
    )
    ap.add_argument(
        "--skip_depth",
        action="store_true",
        help="Skip depth estimation and force alpha compositing (fallback for --with_depth)",
    )
    ap.add_argument(
        "--no_scene_support",
        action="store_true",
        help=(
            "Keep depth-aware compositing but stop base search from snapping "
            "the mount to the estimated scene support surface. Use this when "
            "the metric depth and the hand-target reconstruction are on "
            "inconsistent scales (e.g. the monocular Path B pipeline)."
        ),
    )
    ap.add_argument(
        "--shared-cache",
        "--shared_cache",
        choices=("all", "front", "off"),
        default=os.getenv("EGO2ROBOT_SHARED_CACHE", "off"),
        help="Reuse shared preprocessing or Panda results for compatible alpha hand runs.",
    )
    ap.add_argument(
        "--seed-first",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("EGO2ROBOT_SEED_FIRST", "0") == "1",
        help="Try an unaccepted Panda seed for a single Ability episode before recovery",
    )
    ap.add_argument("--parallel-front", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--overlap-hand",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overlap registered-hand geometry solve with the alpha frontend when Panda recovery is deferred",
    )
    ap.add_argument(
        "--reuse-rejected-hand",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Revalidate and reuse an identical rejected hand solve",
    )
    return ap


def run(args):
    """Run load->align->mask->inpaint[->depth]->retarget->lerobot->demo."""
    os.environ["EGO2ROBOT_ACCEPTANCE_PROFILE"] = getattr(
        args, "acceptance_profile", os.environ.get("EGO2ROBOT_ACCEPTANCE_PROFILE", "mild")
    )
    os.environ["EGO2ROBOT_HAND_INITIALIZER"] = getattr(
        args, "hand_initializer", os.environ.get("EGO2ROBOT_HAND_INITIALIZER", "v28-v29")
    )
    from steps.config import apply_hand_solver_defaults

    apply_hand_solver_defaults()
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
    dir_load = root / "01_load"
    dir_align = root / "02_align"
    dir_mask = root / "03_mask"
    dir_inpaint = root / "04_inpaint"
    dir_depth = root / "05_depth"
    dir_retarget = root / "06_retarget"
    dir_lerobot = root / "07_lerobot"
    dir_demo = root / "08_demo"
    n_steps = 8

    from steps.shared_cache import SharedRun

    shared = SharedRun(args, root, with_depth)
    upstream = []
    upstream.append(
        (
            "01_load",
            loader,
            SimpleNamespace(
                input_dir=args.input_dir,
                output_dir=str(dir_load),
                target_fps=pipeline_fps,
            ),
        )
    )
    upstream.append(
        (
            "02_align",
            action_alignment,
            SimpleNamespace(
                input_dir=str(dir_load),
                output_dir=str(dir_align),
                skip=args.action_skip,
                no_smooth=False,
                smooth_window=11,
            ),
        )
    )
    upstream.append(
        (
            "03_mask",
            hand_mask,
            SimpleNamespace(
                zarr_dir=args.input_dir,
                output_dir=str(dir_mask),
                sam3_checkpoint=args.sam3_checkpoint,
                device=args.device,
                fps=pipeline_fps,
                dilation_px=0,
                body_prompt=args.body_prompt,
                mask_mode=args.mask_mode,
                no_body=args.no_body,
                episodes=args.episodes,
                max_frames=None,
            ),
        )
    )
    upstream.append(
        (
            "04_inpaint",
            inpaint,
            SimpleNamespace(
                zarr_dir=args.input_dir,
                mask_dir=str(dir_mask),
                output_dir=str(dir_inpaint),
                episodes=args.episodes,
                mask_dilation=4,
                fps=pipeline_fps,
                save_frames=False,
                max_frames=0,
                fp16=True,
                ref_stride=10,
                neighbor_length=10,
                subvideo_length=80,
                raft_iter=20,
            ),
        )
    )
    if with_depth:
        upstream.append(
            (
                "05_depth",
                depth_estimate,
                SimpleNamespace(
                    input_dir=str(dir_inpaint),
                    output_dir=str(dir_depth),
                    model_id=None,
                    backend="auto",
                    device=args.device,
                    batch=4,
                    dtype="fp16",
                    process_res=504,
                    episodes=args.episodes,
                ),
            )
        )
    panda_stage = (
        "06_retarget",
        robot_retarget,
        SimpleNamespace(
            zarr_dir=args.input_dir,
            enforce_base_sides=getattr(args, "end_effector", "parallel_gripper") != "parallel_gripper",
            bg_dir=str(dir_inpaint),
            mask_dir=str(dir_mask),
            state_dir=str(dir_align),
            output_dir=str(dir_retarget),
            scene_depth_dir=str(dir_depth) if with_depth else None,
            depth_mode=effective_depth_mode,
            depth_epsilon=float(getattr(args, "depth_epsilon", 0.02)),
            depth_temporal_window=int(getattr(args, "depth_temporal_window", 5)),
            depth_transition_width=float(getattr(args, "depth_transition_width", 0.04)),
            human_hand_mask_dilation=8,
            depth_align=getattr(args, "depth_align", False),
            robot_type=args.robot_type,
            base_search_mode=args.base_search_mode,
            enable_base_orientation_search=getattr(args, "enable_base_orientation_search", False),
            trajectory_orientation_base_search=getattr(args, "trajectory_orientation_base_search", False),
            ik_solver=getattr(args, "ik_solver", "mink"),
            base_pullback=getattr(args, "base_pullback", 0.0),
            max_jump_rad=getattr(args, "max_jump_rad", 0.0),
            motion_continuity=getattr(args, "motion_continuity", True),
            global_posture=getattr(args, "global_posture", False),
            # The dexterous-hand runners start from the joint-pose seed of this step.
            joint_pose=getattr(args, "joint_pose", False)
            or getattr(args, "end_effector", "parallel_gripper") != "parallel_gripper",
            motion_max_velocity=getattr(args, "motion_max_velocity", 3.0),
            motion_position_tolerance=getattr(args, "motion_position_tolerance", 0.005),
            mink_continuity_max_step=getattr(args, "mink_continuity_max_step", 0.35),
            mink_continuity_cost=getattr(args, "mink_continuity_cost", 0.2),
            target_smooth_window=getattr(args, "target_smooth_window", 11),
            target_smooth_polyorder=getattr(args, "target_smooth_polyorder", 3),
            target_orientation_sigma=getattr(args, "target_orientation_sigma", 6.0),
            no_trajectory_refine=getattr(args, "no_trajectory_refine", False),
            trajectory_refine_position_weight=getattr(args, "trajectory_refine_position_weight", 1.0),
            trajectory_refine_orientation_weight=getattr(args, "trajectory_refine_orientation_weight", 0.05),
            trajectory_refine_velocity_weight=getattr(args, "trajectory_refine_velocity_weight", 0.2),
            trajectory_refine_acceleration_weight=getattr(args, "trajectory_refine_acceleration_weight", 1.0),
            trajectory_refine_home_weight=getattr(args, "trajectory_refine_home_weight", 0.002),
            trajectory_refine_joint_margin_weight=getattr(args, "trajectory_refine_joint_margin_weight", 0.05),
            trajectory_refine_joint_margin_fraction=getattr(args, "trajectory_refine_joint_margin_fraction", 0.10),
            trajectory_refine_collision_weight=getattr(args, "trajectory_refine_collision_weight", 4.0),
            trajectory_refine_collision_safe_distance=getattr(args, "trajectory_refine_collision_safe_distance", 0.015),
            trajectory_refine_position_tolerance=getattr(args, "trajectory_refine_position_tolerance", 0.005),
            trajectory_refine_max_nfev=getattr(args, "trajectory_refine_max_nfev", 20),
            primary_trajectory_opt=getattr(args, "primary_trajectory_opt", False),
            trajectory_refine_primary_max_nfev=getattr(args, "trajectory_refine_primary_max_nfev", 100),
            no_scene_support=getattr(args, "no_scene_support", False),
            fps=pipeline_fps,
            feather=5,
            fy=None,  # Derive from each episode's intrinsics; fall back to 490.1961.
            height=360,
            debug=False,
            episodes=args.episodes,
        ),
    )
    from steps import seed_first

    panda_stage[2].defer_recovery = seed_first.eligible(args, root, with_depth)
    from steps import parallel_front

    early_output = None
    if args.end_effector == "sharpa":
        from steps.sharpa.runner import replace_pipeline_outputs
    elif args.end_effector != "parallel_gripper":
        from steps.hands.runner import replace_pipeline_outputs

    def early_hand():
        nonlocal early_output
        early_output = seed_first.run_hand(args, root, panda_stage, shared, replace_pipeline_outputs)

    overlap = getattr(args, "overlap_hand", False) and panda_stage[2].defer_recovery
    if not parallel_front.run(shared, upstream, panda_stage, early_hand if overlap else None):
        shared.execute(upstream, panda_stage)

    print("\n" + "=" * 60)
    if getattr(args, "end_effector", "parallel_gripper") != "parallel_gripper":
        if args.robot_type != "panda":
            raise ValueError("Dexterous hands currently support Panda")
        if early_output is not None:
            dir_retarget = early_output
        elif panda_stage[2].defer_recovery:
            dir_retarget = seed_first.run_hand(args, root, panda_stage, shared, replace_pipeline_outputs)
        else:
            with shared.stage("06_retarget_" + args.end_effector):
                dir_retarget = replace_pipeline_outputs(args, root, dir_retarget)
    export_episodes = args.episodes
    if args.end_effector != "parallel_gripper" and not export_episodes:
        export_episodes = lerobot_writer.discover_episodes(dir_retarget, dir_align)
    print(f"[7/{n_steps}] LeRobot: LeRobot v3.0 Dataset Writer")
    print("=" * 60)
    with shared.stage("07_lerobot"):
        lerobot_writer.run(
            SimpleNamespace(
                ik_dir=str(dir_retarget),
                state_dir=str(dir_align),
                bg_video_dir=str(dir_retarget),
                output_dir=str(dir_lerobot),
                tmp_dir=str(dir_lerobot / "_tmp_av1"),
                episodes=export_episodes,
                fps=pipeline_fps,
            )
        )

    print("\n" + "=" * 60)
    print("Validate: LeRobot dataset (video/data alignment and loader)")
    print("=" * 60)
    # Exits with status 1 at the first failed check.
    validate.run(
        SimpleNamespace(
            dataset_dir=str(dir_lerobot),
            expect_episodes=None,
            expect_frames=None,
            skip_loader_check=False,
            depth_dir=None,
        )
    )

    print("\n" + "=" * 60)
    if args.end_effector != "parallel_gripper":
        from steps.rejected_trial import write_acceptance_summary

        write_acceptance_summary(root, dir_retarget, export_episodes)
        print(f"Orientation {args.end_effector} result videos: {dir_retarget}")
        return
    print(f"[8/{n_steps}] Demo: 3x3 split-screen video")
    print("=" * 60)
    demo_grid.run(
        SimpleNamespace(
            zarr_dir=args.input_dir,
            mask_dir=str(dir_mask),
            inpaint_dir=str(dir_inpaint),
            ik_dir=str(dir_retarget),
            depth_dir=str(dir_depth) if with_depth else None,
            output_dir=str(dir_demo),
            episodes=args.episodes,
            fps=pipeline_fps,
        )
    )

    print("\n" + "=" * 60)
    print(f"run-all complete. LeRobot dataset -> {dir_lerobot}")
    print(f"                  Split-screen demo video -> {dir_demo}")
    print("=" * 60)


def main():
    """Entry point for the run-all command."""
    args = build_arg_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()

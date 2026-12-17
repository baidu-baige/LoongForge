# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Command-line entry points for dual-arm retargeting."""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

try:
    from ..robot_registry import ROBOT_SPECS, get_robot_spec
except ImportError:
    from robot_registry import ROBOT_SPECS, get_robot_spec

from .episode import process_episode
from .ik import MINK_CONTINUITY_COST, MINK_CONTINUITY_MAX_STEP


def build_arg_parser():
    """Build the morphology-aware retarget argument parser."""
    ap = argparse.ArgumentParser(description="Step 6: dual-arm morphology retargeting + rendering")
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
    ap.add_argument("--orientation_cache", type=Path)
    ap.add_argument("--hand_reference_dir", type=Path)
    ap.add_argument(
        "--acceptance_profile",
        "--acceptance-profile",
        choices=("mild", "strict", "loose_b"),
        default=os.environ.get("EGO2ROBOT_ACCEPTANCE_PROFILE", "mild"),
        help="Registered hands acceptance: mild=10mm/0.25rad/8%%-35%%-8%% occlusion; strict retains 5mm/0.15rad/5%%-25%%-5%%; loose_b=20mm/0.6rad/25mm layout/8%%-60%%-8%%",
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
        "--render_rejected_preview",
        action="store_true",
        help="Render an explicitly unaccepted native Orientation seed; original rejection remains",
    )
    ap.add_argument(
        "--robot_type",
        choices=tuple(sorted(ROBOT_SPECS)),
        default="panda",
        help="target dual-arm morphology (default: panda)",
    )
    ap.add_argument("--zarr_dir", required=True)
    ap.add_argument("--bg_dir", required=True, help="Step 4 inpaint output directory containing {ep}/bg.mp4")
    ap.add_argument(
        "--mask_dir",
        default=None,
        help=("Step 3 mask directory containing {ep}/hand_arm_masks.npz; required by depth-aware gripper compositing"),
    )
    ap.add_argument(
        "--state_dir",
        required=True,
        help="Use the valid-frame prefix length from state; values come from world-frame zarr",
    )
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--feather", type=int, default=5)
    ap.add_argument(
        "--scene_depth_dir", default=None, help="Depth step output directory containing {ep}/scene_depth.npz"
    )
    ap.add_argument("--depth_epsilon", type=float, default=0.02)
    ap.add_argument(
        "--depth_temporal_window",
        type=int,
        default=5,
        help=(
            "Positive odd window used to median-filter scene depth across "
            "frames before occlusion testing (default: 5; 1 disables)"
        ),
    )
    ap.add_argument(
        "--depth_transition_width",
        type=float,
        default=0.04,
        help=(
            "Half-width in meters of the smooth depth-occlusion transition (default: 0.04; 0 restores a hard threshold)"
        ),
    )
    ap.add_argument(
        "--human_hand_mask_dilation",
        type=int,
        default=8,
        help=("Dilation radius in pixels for the original human hand/arm boundary protection mask (default: 8)"),
    )
    ap.add_argument("--depth_mode", choices=("depth-aware", "alpha"), default="depth-aware")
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
        "--depth_align",
        action="store_true",
        help=(
            "Experimental: fit DA3 depth to hand-keypoint world depth. "
            "Disabled by default because the depth image is estimated after "
            "hand removal, so its sampled surface is usually the background, "
            "not the original hand surface."
        ),
    )
    ap.add_argument("--no_depth_align", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument(
        "--ik_solver",
        choices=("dls", "mink"),
        default="mink",
        help=(
            "Trajectory and base-search IK backend: mink uses differential "
            "QP IK; dls uses the original MuJoCo Jacobian solver."
        ),
    )
    ap.add_argument(
        "--base_search_mode",
        choices=("original", "balanced", "slow", "fast"),
        default="balanced",
        help=(
            "Base Pose Search strategy: balanced is the default multi-orientation "
            "strategy; fast uses a single-orientation screen; slow uses a more exhaustive strategy; "
            "original restores the hand-anchored fixed-orientation search."
        ),
    )
    ap.add_argument(
        "--enable_base_orientation_search",
        action="store_true",
        help=(
            "Use the exhaustive paper pitch/yaw/roll grid instead of the default bounded trajectory-orientation search."
        ),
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
        help="Move both arm mounts opposite the head viewing direction in meters (disabled by default)",
    )
    ap.add_argument(
        "--fy",
        type=float,
        default=None,
        help="Camera vertical focal length in pixels; inferred from dataset intrinsics by default, "
        "falling back to 490.1961",
    )
    ap.add_argument(
        "--max_jump_rad",
        type=float,
        default=0.0,
        help="Maximum per-frame IK joint displacement in radians; 0 disables clamping",
    )
    ap.add_argument(
        "--mink_continuity_max_step",
        type=float,
        default=MINK_CONTINUITY_MAX_STEP,
        help=(
            "Mink maximum joint displacement from the previous "
            "frame during one solve, in radians (0 disables the "
            "hard continuity bound)"
        ),
    )
    ap.add_argument(
        "--mink_continuity_cost",
        type=float,
        default=MINK_CONTINUITY_COST,
        help="Mink soft posture cost toward the previous frame (0 disables it)",
    )
    ap.add_argument(
        "--target_smooth_window",
        type=int,
        default=11,
        help="Savitzky-Golay window for Eq.1 positions/widths (0 disables smoothing)",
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
        "--no_trajectory_refine",
        action="store_true",
        help="Disable whole-episode refinement after the frame-wise Mink IK pass",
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
            "the primary producer of the final trajectory, using an analytic "
            "MuJoCo Jacobian and demoting the frame-wise Mink pass to a "
            "feasible-branch initializer. Disabled by default."
        ),
    )
    ap.add_argument(
        "--trajectory_refine_primary_max_nfev",
        type=int,
        default=100,
        help=("least_squares max_nfev used when --primary_trajectory_opt is set (default: 100)"),
    )
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument(
        "--motion_continuity",
        "--motion-continuity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reconstruct continuous collision-aware arm trajectories (default enabled)",
    )
    ap.add_argument(
        "--motion_max_velocity",
        type=float,
        default=3.0,
        help="Arm joint velocity bound in rad/s; a retargeting bound, not hardware certification",
    )
    ap.add_argument(
        "--motion_position_tolerance",
        type=float,
        default=0.005,
        help="Maximum target position error for accepting a continuous trajectory (metres)",
    )
    ap.add_argument("--episodes", nargs="*")
    ap.add_argument(
        "--global_posture",
        "--global-posture",
        action="store_true",
        help="Experimental whole-trajectory posture refinement with nonregression checks",
    )
    ap.add_argument(
        "--joint_pose",
        "--joint-pose",
        action="store_true",
        help="Experimental Panda joint base and whole-episode jaw symmetry selection",
    )
    return ap


def run(args):
    """Process all episodes for one selected morphology."""
    os.environ["EGO2ROBOT_ACCEPTANCE_PROFILE"] = getattr(
        args, "acceptance_profile", os.environ.get("EGO2ROBOT_ACCEPTANCE_PROFILE", "mild")
    )
    os.environ["EGO2ROBOT_HAND_INITIALIZER"] = getattr(
        args, "hand_initializer", os.environ.get("EGO2ROBOT_HAND_INITIALIZER", "v28-v29")
    )
    from steps.config import apply_hand_solver_defaults

    apply_hand_solver_defaults()
    if getattr(args, "end_effector", "parallel_gripper") == "sharpa":
        from steps.sharpa.runner import run_cached

        return run_cached(args)
    from steps.hands.registry import NAMES

    if getattr(args, "end_effector", "parallel_gripper") in NAMES:
        from steps.hands.runner import run_cached

        return run_cached(args)
    spec = get_robot_spec(getattr(args, "robot_type", "panda"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state_files = sorted(glob.glob(os.path.join(args.state_dir, "*.npz")))
    if args.episodes:
        state_files = [f for f in state_files if Path(f).stem in args.episodes]
    print(f"Robot morphology: {spec.name} ({spec.state_dim} state dims, reach={spec.reach:.3f}m)")
    print(f"Processing {len(state_files)} episodes\n")

    summary = []
    for i, sf in enumerate(state_files):
        ep = Path(sf).stem
        bg = Path(args.bg_dir) / ep / "bg.mp4"
        if not getattr(args, "parallel_shape", None) and not bg.exists():
            print(f"[{i + 1}/{len(state_files)}] {ep} — SKIP (no bg.mp4)")
            continue
        print(f"[{i + 1}/{len(state_files)}] {ep}")
        st = np.load(sf, allow_pickle=True)
        state = st["state"]
        try:
            depth_path = Path(args.scene_depth_dir) / ep / "scene_depth.npz" if args.scene_depth_dir else None
            res = process_episode(
                ep,
                args.zarr_dir,
                str(bg),
                state,
                out_dir,
                args.fps,
                args.feather,
                args.fy,
                args.height,
                args.debug,
                mask_dir=getattr(args, "mask_dir", None),
                human_hand_mask_dilation=getattr(args, "human_hand_mask_dilation", 8),
                scene_depth_path=str(depth_path) if depth_path else None,
                depth_epsilon=args.depth_epsilon,
                depth_temporal_window=getattr(args, "depth_temporal_window", 5),
                depth_transition_width=getattr(args, "depth_transition_width", 0.04),
                depth_mode=args.depth_mode,
                base_search_mode=getattr(args, "base_search_mode", "balanced"),
                enable_base_orientation_search=getattr(args, "enable_base_orientation_search", False),
                trajectory_orientation_base_search=getattr(args, "trajectory_orientation_base_search", False),
                ik_solver=getattr(args, "ik_solver", "mink"),
                enforce_base_sides=getattr(args, "enforce_base_sides", False),
                base_pullback=getattr(args, "base_pullback", 0.0),
                max_jump_rad=getattr(args, "max_jump_rad", 0.0),
                mink_continuity_max_step=getattr(args, "mink_continuity_max_step", MINK_CONTINUITY_MAX_STEP),
                mink_continuity_cost=getattr(args, "mink_continuity_cost", MINK_CONTINUITY_COST),
                target_smooth_window=getattr(args, "target_smooth_window", 11),
                target_smooth_polyorder=getattr(args, "target_smooth_polyorder", 3),
                target_orientation_sigma=getattr(args, "target_orientation_sigma", 6.0),
                trajectory_refine=not getattr(args, "no_trajectory_refine", False),
                trajectory_refine_position_weight=getattr(args, "trajectory_refine_position_weight", 1.0),
                trajectory_refine_orientation_weight=getattr(args, "trajectory_refine_orientation_weight", 0.05),
                trajectory_refine_velocity_weight=getattr(args, "trajectory_refine_velocity_weight", 0.2),
                trajectory_refine_acceleration_weight=getattr(args, "trajectory_refine_acceleration_weight", 1.0),
                trajectory_refine_home_weight=getattr(args, "trajectory_refine_home_weight", 0.002),
                trajectory_refine_joint_margin_weight=getattr(args, "trajectory_refine_joint_margin_weight", 0.05),
                trajectory_refine_joint_margin_fraction=getattr(args, "trajectory_refine_joint_margin_fraction", 0.10),
                trajectory_refine_collision_weight=getattr(args, "trajectory_refine_collision_weight", 4.0),
                trajectory_refine_collision_safe_distance=getattr(
                    args, "trajectory_refine_collision_safe_distance", 0.015
                ),
                trajectory_refine_position_tolerance=getattr(args, "trajectory_refine_position_tolerance", 0.005),
                trajectory_refine_max_nfev=getattr(args, "trajectory_refine_max_nfev", 20),
                primary_trajectory_opt=getattr(args, "primary_trajectory_opt", False),
                trajectory_refine_primary_max_nfev=getattr(args, "trajectory_refine_primary_max_nfev", 100),
                use_scene_support=not getattr(args, "no_scene_support", False),
                depth_align=(getattr(args, "depth_align", False) and not getattr(args, "no_depth_align", False)),
                spec=spec,
                motion_continuity=getattr(args, "motion_continuity", True),
                motion_max_velocity=getattr(args, "motion_max_velocity", 3.0),
                motion_position_tolerance=getattr(args, "motion_position_tolerance", 0.005),
                global_posture=getattr(args, "global_posture", False),
                joint_pose=getattr(args, "joint_pose", False),
                parallel_shape=getattr(args, "parallel_shape", None),
                before_render=getattr(args, "before_render", None),
                defer_recovery=getattr(args, "defer_recovery", False),
            )
            row = {"episode": ep, "robot_type": spec.name, "output": res}
            if res == {"status": "recovery_deferred"}:
                row["output"] = None
                row["status"] = "recovery_deferred"
            summary.append(row)
        except Exception as e:
            import traceback

            traceback.print_exc()
            if args.depth_mode == "depth-aware":
                raise
            summary.append({"episode": ep, "output": None, "error": str(e)})

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. {len([s for s in summary if s['output']])} episodes produced.")


def main():
    """Entry point for the retarget command."""
    args = build_arg_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()

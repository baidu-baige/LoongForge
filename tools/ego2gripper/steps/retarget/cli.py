# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""One public enhanced retarget entrypoint for every registered robot."""

import argparse
from pathlib import Path
from steps.robot_registry import ROBOT_SPECS


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Enhanced dual-arm native-gripper optimization, recovery and review")
    parser.add_argument("--robot_type", "--robot-type", choices=tuple(sorted(ROBOT_SPECS)), default="panda")
    parser.add_argument("--end_effector", "--end-effector", choices=("parallel_gripper",), default="parallel_gripper")
    parser.add_argument(
        "--motion_backend",
        "--motion-backend",
        choices=("shared",),
        default="shared",
        help="Compatibility name for the single unified enhanced implementation",
    )
    parser.add_argument(
        "--gripper_review_profile",
        "--gripper-review-profile",
        "--review-profile",
        choices=("balanced",),
        default="balanced",
    )
    parser.add_argument(
        "--gripper_recovery_attempts", "--gripper-recovery-attempts", "--recovery-attempts", type=int, default=4
    )
    parser.add_argument(
        "--gripper_max_iterations", "--gripper-max-iterations", "--max-iterations", type=int, default=24
    )
    parser.add_argument(
        "--gripper_pixel_repair_trials", "--gripper-pixel-repair-trials", "--pixel-repair-trials", type=int, default=20
    )
    parser.add_argument("--gripper_optimize_jaws", "--gripper-optimize-jaws", "--optimize-jaws", action="store_true")
    parser.add_argument(
        "--hand_rotation_policy",
        "--hand-rotation-policy",
        "--rotation-policy",
        choices=("original", "stabilize"),
        default="stabilize",
    )
    parser.add_argument("--orientation_cache", "--orientation-cache", type=Path)
    parser.add_argument("--hand_reference_dir", "--reference-dir", type=Path)
    parser.add_argument("--zarr_dir")
    parser.add_argument("--bg_dir")
    parser.add_argument("--mask_dir")
    parser.add_argument("--state_dir")
    parser.add_argument("--output_dir", "--output-dir", required=True)
    parser.add_argument("--episodes", nargs="*")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--scene_depth_dir")
    parser.add_argument("--depth_mode", choices=("alpha", "depth-aware"), default="alpha")
    parser.add_argument("--depth_epsilon", type=float, default=0.02)
    parser.add_argument("--depth_temporal_window", type=int, default=5)
    parser.add_argument("--depth_transition_width", type=float, default=0.04)
    parser.add_argument("--target_smooth_window", type=int, default=11)
    parser.add_argument("--target_smooth_polyorder", type=int, default=3)
    parser.add_argument("--target_orientation_sigma", type=float, default=6.0)
    return parser


def run(args):
    """Dispatch by input format, never by robot morphology."""
    from steps.end_effectors.runner import run_cached, run_prepared

    if getattr(args, "orientation_cache", None) is not None:
        if getattr(args, "hand_reference_dir", None) is None:
            raise ValueError("Cached input requires --reference-dir")
        return run_cached(args)
    missing = [name for name in ("zarr_dir", "bg_dir", "state_dir") if not getattr(args, name, None)]
    if missing:
        raise ValueError("Prepared annotated input requires " + ", ".join("--" + n for n in missing))
    return run_prepared(args)


def main():
    return run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()

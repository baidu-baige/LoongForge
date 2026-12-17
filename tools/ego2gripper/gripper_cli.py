# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""One enhanced native-gripper pipeline; --robot_type selects morphology data.

All registered arms, including Panda, use the same optimizer, recovery,
calibrated raster review, independent reload and dataset export.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace


def _option_value(argv, names, default=None):
    """Return a CLI option value, accepting both ``--x y`` and ``--x=y``."""
    names = tuple(names)
    for index, value in enumerate(argv):
        if value in names and index + 1 < len(argv):
            return argv[index + 1]
        for name in names:
            prefix = name + "="
            if value.startswith(prefix):
                return value[len(prefix) :]
    return default


def _has_option(argv, names):
    """Return whether any spelling of an option is present."""
    names = tuple(names)
    return any(value in names or any(value.startswith(name + "=") for name in names) for value in argv)


def _registered_robot_names():
    from steps.robot_registry import ROBOT_SPECS

    return ROBOT_SPECS


def _run_all(argv):
    """Forward the complete pipeline to the common enhanced backend."""
    robot_type = _option_value(argv, ("--robot_type", "--robot-type"), "panda")
    robots = _registered_robot_names()
    if robot_type not in robots:
        supported = ", ".join(sorted(robots))
        raise ValueError(f"unsupported robot_type={robot_type!r}; supported: {supported}")

    end_effector = _option_value(argv, ("--end_effector", "--end-effector"))
    if end_effector is not None and end_effector != "parallel_gripper":
        raise ValueError("ego2gripper supports only --end_effector parallel_gripper")

    forwarded = list(argv)
    if not _has_option(forwarded, ("--end_effector", "--end-effector")):
        forwarded.extend(("--end_effector", "parallel_gripper"))
    if not _has_option(forwarded, ("--motion_backend", "--motion-backend")):
        forwarded.extend(
            (
                "--motion_backend",
                "shared",
            )
        )

    sys.argv = [sys.argv[0], *forwarded]
    import pipeline

    return pipeline.main()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "run-all":
        return _run_all(sys.argv[2:])

    robots = _registered_robot_names()
    parser = argparse.ArgumentParser(
        description=(
            "Orientation17 parallel-gripper pipeline. Cached orientation17 "
            "inputs use the same enhanced pipeline for every robot_type."
        )
    )
    parser.add_argument("--orientation-cache", "--orientation_cache", type=Path, required=True)
    parser.add_argument("--reference-dir", "--reference_dir", type=Path, required=True)
    parser.add_argument("--output-dir", "--output_dir", type=Path, required=True)
    parser.add_argument(
        "--robot-type",
        "--robot_type",
        choices=tuple(sorted(robots)),
        default="panda",
        help="Target robot morphology",
    )
    parser.add_argument(
        "--rotation-policy",
        "--rotation_policy",
        choices=["original", "stabilize"],
        default="stabilize",
    )
    parser.add_argument(
        "--review-profile",
        "--gripper-review-profile",
        choices=["balanced"],
        default="balanced",
    )
    parser.add_argument(
        "--recovery-attempts",
        "--gripper-recovery-attempts",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--max-iterations",
        "--gripper-max-iterations",
        type=int,
        default=24,
    )
    parser.add_argument(
        "--optimize-jaws",
        "--gripper-optimize-jaws",
        action="store_true",
        help="Explicitly allow speed-bounded opening optimization",
    )
    parser.add_argument(
        "--pixel-repair-trials",
        "--gripper-pixel-repair-trials",
        type=int,
        default=20,
    )
    args = parser.parse_args()
    from steps.end_effectors.runner import run_cached

    return run_cached(
        SimpleNamespace(
            robot_type=args.robot_type,
            end_effector="parallel_gripper",
            motion_backend="shared",
            orientation_cache=args.orientation_cache,
            hand_reference_dir=args.reference_dir,
            output_dir=args.output_dir,
            hand_rotation_policy=args.rotation_policy,
            gripper_review_profile=args.review_profile,
            gripper_recovery_attempts=args.recovery_attempts,
            gripper_max_iterations=args.max_iterations,
            gripper_optimize_jaws=args.optimize_jaws,
            gripper_pixel_repair_trials=args.pixel_repair_trials,
        )
    )


if __name__ == "__main__":
    main()

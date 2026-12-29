# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Try the existing native arm solution before any new whole-arm solve."""

from pathlib import Path
import json
import mujoco
import numpy as np
from .morphology import get_backend
from .projection import verify
from steps.retarget.joint_pose import angular_eligible
from .policy import get_profile


def try_preserve(
    spec,
    q,
    times,
    P,
    R,
    masks,
    baseline,
    reference,
    manifest,
    points,
    out,
    review_profile="balanced",
    model_backend=None,
):
    native = get_backend(model_backend)
    arm_contacts = native.arm_contacts
    angular_metrics = native.angular_metrics
    ViewConstraints = native.view_constraints
    profile = get_profile(review_profile)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    model = spec.compile()
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    p, r = native.track(model, q)
    pe = float(np.linalg.norm(p - P, axis=-1)[masks].max())
    re = float(native.rotation_errors(R, r)[masks].max())
    speed = float(np.max(abs(np.diff(q, axis=0) / np.diff(times)[:, None]) / native.speed_limits(model)))
    limits = float(max(0.0, (native.joint_bounds(model)[:, 0] - q).max(), (q - native.joint_bounds(model)[:, 1]).max()))
    am = angular_metrics(r, R, masks)
    angular = bool(angular_eligible(am, baseline))
    record = dict(
        passed=False,
        attempted=True,
        task_tcp_position_max_m=pe,
        task_tcp_rotation_max_rad=re,
        speed_to_native_cap_ratio=speed,
        joint_limit_violation=limits,
        angular_passed=angular,
        reused_original_arm_trajectory=True,
    )
    eligible = (
        pe <= profile.position_m and re <= profile.rotation_rad and speed <= 1 + 1e-5 and limits <= 1e-5 and angular
    )
    arms = native.arm_indices(model)
    dt = np.diff(times)
    velocity = np.diff(q[:, arms], axis=0) / dt[:, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[:-1] + dt[1:]) * 0.5)[:, None]
    rms = float(np.sqrt(np.mean(acceleration**2)))
    peak = float(abs(acceleration).max())
    motion_ok = rms <= 8.0 and peak <= 100.0
    record.update(
        arm_acceleration_rms_rad_s2=rms,
        arm_acceleration_max_rad_s2=peak,
        reuse_motion_screen_passed=motion_ok,
        motion_screen_is_optimizer_trigger_not_acceptance_relaxation=True,
    )
    eligible = eligible and motion_ok
    if eligible:
        model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        collisions = arm_contacts(model, q)
        record["native_collisions"] = collisions["arm_collision_samples"]
        eligible = collisions["arm_collision_samples"] == 0
    if eligible:
        workspace = np.stack([points[s][:, [4, 8, 12]] for s in native.SIDES], axis=1)
        layout = ViewConstraints(
            reference["obs_head_pose"],
            reference["intrinsics"],
            (manifest["height"], manifest["width"]),
            P,
            masks,
            workspace_points=workspace,
        ).audit(model, q)
        record["view_layout"] = layout
    if eligible:
        pixel = verify(
            spec,
            q,
            reference["obs_head_pose"],
            reference["intrinsics"],
            (manifest["height"], manifest["width"]),
            points,
            masks,
            out / "projection_verification.json",
            review_profile=profile,
            model_backend=native,
        )
        record["actual_pixel_passed"] = pixel["passed"]
        eligible = pixel["passed"]
    record["passed"] = bool(eligible)
    (out / "reuse_check.json").write_text(json.dumps(record, indent=2))
    print("ORIGINAL_ARM_REUSE_CHECK", json.dumps(record), flush=True)
    if not eligible:
        return None
    record.update(
        eef_position_max_m=pe,
        eef_rotation_max_rad=re,
        original_orientation_angular_gate_passed=angular,
        arm_collision_samples=0,
        coupling_residual_max_rad=native.coupling_error(model, q),
        goal_profile="native_morphology_calibrated_common_TCP",
        robot_type=native.name,
    )
    return dict(backend=native, spec=spec, model=model, qpos=q.copy(), record=record, projection_report=pixel)

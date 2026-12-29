# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Reload exported results and recompute acceptance outside the optimizer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .base_layout import BaseLayout
from .morphology import get_backend
from steps.retarget.joint_pose import angular_eligible
from .policy import get_profile


def precompute(folder, hand, case, reference_dir=None, robot_type=None):
    os.environ["EGO2ROBOT_END_EFFECTOR"] = hand
    folder = Path(folder)
    with np.load(folder / "trajectory.npz") as saved:
        z = {key: saved[key] for key in saved.files}
    q = z["qpos"]
    m = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    native = get_backend(robot_type or str(z["robot_type"].item()))
    track = native.track
    audit_connection = native.audit_connection
    whole_affine = native.whole_affine
    speed_limits = native.speed_limits
    coupling_error = native.coupling_error
    arm_contacts = native.arm_contacts
    refdir = Path(reference_dir) if reference_dir else Path("/orientation/references") / case
    manifest = json.loads((refdir / "manifest.json").read_text())
    episode = Path(manifest["episode"]).name
    with np.load(refdir / "hand_reference.npz") as ref:
        for key, refkey in [
            ("timestamps_ns", "timestamps_ns"),
            ("source_frame_indices", "source_frame_indices"),
            ("obs_head_pose", "obs_head_pose"),
            ("camera_K", "intrinsics"),
        ]:
            np.testing.assert_array_equal(z[key], ref[refkey])
        mount_layout = BaseLayout.from_head(ref["obs_head_pose"])
    assert len(q) == manifest["frames"]
    flags = int(m.opt.disableflags)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    P, R = track(m, q)
    mount = audit_connection(m, q)
    m.opt.disableflags = flags
    assert flags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) == 0
    collisions = arm_contacts(m, q)
    times = z["timestamp"]
    speed = np.max(abs(np.diff(q, axis=0) / np.diff(times)[:, None]), axis=0)
    ratio = float(np.max(speed / speed_limits(m)))
    limits = float(max(0.0, np.max(native.joint_bounds(m)[:, 0] - q), np.max(q - native.joint_bounds(m)[:, 1])))
    coupling = coupling_error(m, q)
    base_poses = native.bases(m, q[0])
    base_review = dict(
        static_for_entire_episode=True,
        mounting_surface_verified=False,
        base_orientation_mode=native.spec.base_orientation_mode,
        poses={s: {k: np.asarray(v).tolist() for k, v in pose.items()} for s, pose in base_poses.items()},
    )
    pixel = json.loads((folder / "projection_verification.json").read_text())
    assert pixel["frames"] == len(q) and pixel["all_source_frames_checked"]
    cap = cv2.VideoCapture(str(folder / "robot_on_bg.mp4"))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    b, M, names = whole_affine(m)
    motors = np.linalg.lstsq(M, (q - b).T, rcond=None)[0].T
    np.testing.assert_allclose(b + motors @ M.T, q, atol=1e-8, rtol=0)
    np.savez_compressed(
        folder / "motor_actions.npz",
        motor_state=motors,
        motor_target_next=np.r_[motors[1:], motors[-1:]],
        motor_names=np.asarray(names),
        physical_state=q,
        physical_state_names=z["state_names"],
        timestamp=times,
        source_frame_indices=z["source_frame_indices"],
        physical_from_motor_matrix=M,
        physical_from_motor_offset=b,
        hardware_execution_validated=False,
    )
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (folder / "scene.xml", folder / "trajectory.npz", folder / "robot_on_bg.mp4")
    }
    return dict(
        P=P,
        R=R,
        native=native,
        episode=episode,
        ratio=ratio,
        limits=limits,
        coupling=coupling,
        mount=mount,
        base_review=base_review,
        collisions=collisions,
        pixel=pixel,
        count=count,
        n=len(q),
        nq=m.nq,
        motor_count=len(names),
        hashes=hashes,
        base_layout=mount_layout.audit_bases(base_poses),
    )


def validate(
    folder,
    hand,
    case,
    reference_dir=None,
    seed_source=None,
    review_profile="balanced",
    robot_type=None,
    precomputed=None,
):
    folder = Path(folder)
    profile = get_profile(review_profile)
    shared = precomputed if precomputed is not None else precompute(folder, hand, case, reference_dir, robot_type)
    P, R, native = shared["P"], shared["R"], shared["native"]
    episode, n = shared["episode"], shared["n"]
    ratio, limits, coupling = shared["ratio"], shared["limits"], shared["coupling"]
    mount, base_review, collisions = shared["mount"], shared["base_review"], shared["collisions"]
    pixel, count = shared["pixel"], shared["count"]
    seedpath = (
        Path(seed_source)
        if seed_source
        else Path("/orientation/cache") / case / "output/06_retarget" / f"{episode}_joint_pose_seed.npz"
    )
    with np.load(seedpath) as seed:
        target_p, target_r, masks = seed["p"], seed["R"], seed["masks"].astype(bool)
    before = json.loads(seedpath.with_name(episode + "_joint_pose.json").read_text())["before"]
    am = native.angular_metrics(R, target_r, masks)
    angular = angular_eligible(am, before)
    errp = np.linalg.norm(P - target_p, axis=-1)
    errr = native.rotation_errors(target_r, R)
    position, angle = float(errp[masks].max()), float(errr[masks].max())
    checks = dict(
        base_sides=shared["base_layout"]["passed"],
        task_tcp_position=position <= profile.position_m,
        task_full_rotation=angle <= profile.rotation_rad,
        original_orientation_angular=bool(angular),
        all_joint_limits=limits <= 1e-5,
        all_configured_speed_caps=ratio <= 1 + 1e-5,
        coupling=coupling < 1e-8,
        rigid_mount=mount["passed"],
        native_arm_contacts_zero=collisions["arm_collision_samples"] == 0,
        all_frame_camera_pixels=all(profile.pixel_checks(pixel["measurements"]).values()),
        video_all_original_frames=count == n,
    )
    full_rotation = (
        Rotation.from_matrix((target_r.transpose(0, 1, 3, 2) @ R).reshape(-1, 3, 3)).magnitude().reshape(n, 2)
    )
    np.savez_compressed(
        folder / "ik_quality.npz",
        ik_ok=(errp <= profile.position_m) & (errr <= profile.rotation_rad) & masks,
        ik_err_pos=errp,
        ik_err_rot=errr,
        target_masks=masks,
        review_profile=np.asarray(profile.name),
        ik_err_rot_full=full_rotation,
    )
    report = dict(
        hand=hand,
        case=case,
        passed=all(checks.values()),
        checks=checks,
        frames=n,
        decoded_video_frames=count,
        review_profile=profile.name,
        thresholds=profile.as_dict(),
        visual_review_pending=True,
        task_tcp_position_max_m=position,
        task_tcp_rotation_max_rad=angle,
        task_tcp_full_rotation_max_rad=float(full_rotation[masks].max()),
        angular_metrics=am,
        speed_to_native_cap_max_ratio=ratio,
        joint_limit_violation_max_mixed_units=limits,
        coupling_residual_max_m=coupling,
        mount=mount,
        base_review=base_review,
        base_layout=shared["base_layout"],
        collisions=collisions,
        speed_cap_policy=dict(arm_rad_s=3.0, jaw_slider_m_s=0.1, hardware_validated=False),
        physical_state_dimension=shared["nq"],
        independent_action_dimension=shared["motor_count"],
        robot_type=native.name,
        optimization_backend="unified_enhanced",
        orientation_axes=native.orientation_axes.tolist(),
        full_orientation_constrained=bool(native.orientation_axes.all()),
        object_contact_validated=False,
        internal_hand_contact_validated=False,
        dynamics_validated=False,
        hardware_validated=False,
        training_validated=False,
        sha256={**shared["hashes"], seedpath.name: hashlib.sha256(seedpath.read_bytes()).hexdigest()},
    )
    (folder / "independent_validation.json").write_text(json.dumps(report, indent=2))
    print("INDEPENDENT", hand, case, report["passed"], position, angle, flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--review-profile", choices=["balanced"], default="balanced")
    a = ap.parse_args()
    validate(a.output, a.hand, a.case, review_profile=a.review_profile)

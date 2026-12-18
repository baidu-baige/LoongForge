# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The single enhanced native-gripper pipeline for all registered morphologies."""

import hashlib
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .base_layout import BaseLayout
from .morphology import get_backend
from .policy import get_profile, validate_inputs
from .projection import verify
from .render import render
from .acceptance import validate
from .preserve import try_preserve
from .recovery import solve as recover, repair_pixels
from .portfolio import generate
from .dataset import stage_episode
from steps.hands.rotation_targets import prepare
from steps.retarget.targets import eq12_pose_world, smooth_retarget_targets, _fill_invalid_keypoints

SOURCE = Path(__file__).resolve().parents[2]


def motion(q, times, model, model_backend=None):
    backend = get_backend(model_backend)
    arm = backend.arm_indices(model)
    dt = np.diff(times)
    velocity = np.diff(q[:, arm], axis=0) / dt[:, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[:-1] + dt[1:]) * 0.5)[:, None]
    return dict(
        arm_velocity_rms_rad_s=float(np.sqrt(np.mean(velocity**2))),
        arm_acceleration_rms_rad_s2=float(np.sqrt(np.mean(acceleration**2))),
        arm_acceleration_max_rad_s2=float(np.max(abs(acceleration), initial=0.0)),
    )


def _save_goals(folder, episode, fields, baseline):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    seed = folder / (episode + "_joint_pose_seed.npz")
    np.savez_compressed(seed, **fields)
    seed.with_name(episode + "_joint_pose.json").write_text(json.dumps(dict(before=baseline), indent=2))
    return seed


def run_case(
    cache,
    reference,
    out,
    rotation_policy="stabilize",
    max_iterations=24,
    review_profile="balanced",
    recovery_attempts=4,
    optimize_jaws=False,
    pixel_repair_trials=20,
    robot_type="panda",
):
    """Optimize, repair, render and independently review one common TCP task."""
    backend = get_backend(robot_type)
    profile = get_profile(review_profile)
    if not 1 <= recovery_attempts <= 8 or not 1 <= max_iterations <= 120 or not 0 <= pixel_repair_trials <= 28:
        raise ValueError("Invalid bounded recovery budget")
    os.environ.update(
        EGO2ROBOT_END_EFFECTOR="parallel_gripper",
        EGO2ROBOT_VIEW_PROXY_MODE="measured_pixels",
        EGO2ROBOT_TASK_FRAME_SOLVE="rotation",
        EGO2ROBOT_TOOL_VIEW="1",
        EGO2ROBOT_VIEW_REPAIR="1",
    )
    cache, reference, out = map(Path, (cache, reference, out))
    out.mkdir(parents=True, exist_ok=True)
    status = dict(
        stage="prepare",
        started=time.time(),
        complete=False,
        generated=False,
        review_profile=profile.name,
        robot_type=backend.name,
        backend="unified_enhanced",
    )
    trace = []

    def stage(name, **details):
        trace.append(dict(stage=name, time=time.time(), **details))
        status.update(stage=name, updated=time.time())
        (out / "status.json").write_text(json.dumps(status, indent=2))
        (out / "pipeline_trace.json").write_text(
            json.dumps(
                dict(
                    robot_type=backend.name,
                    implementation="steps.end_effectors.runner.run_case",
                    backend="unified_enhanced",
                    stages=trace,
                ),
                indent=2,
            )
        )
        print("UNIFIED_GRIPPER_STAGE", backend.name, reference.name, name, flush=True)

    manifest = json.loads((reference / "manifest.json").read_text())
    episode = Path(manifest["episode"]).name
    ref = np.load(reference / "hand_reference.npz")
    times = (ref["timestamps_ns"] - ref["timestamps_ns"][0]) / 1e9
    n = len(times)
    points = {s: ref[s + "_obs_keypoints"].reshape(n, 21, 3) for s in backend.SIDES}
    workspace = np.stack([points[s][:, [4, 8, 12]] for s in backend.SIDES], axis=1)
    stage("prepare_common_tcp_targets")
    revision = prepare(cache, reference, out / "_target_reference", rotation_policy)
    with np.load(revision["seed"]) as archive:
        fields = {k: archive[k] for k in archive.files}
    P = np.asarray(fields["p"])
    R = np.asarray(fields["R"])
    masks = np.asarray(fields["masks"], bool)
    with np.load(revision["raw_seed"]) as archive:
        raw_source_fields = {k: archive[k] for k in archive.files}
    original_R = np.asarray(raw_source_fields["R"]).copy()
    original_goal_source = revision["raw_seed"]
    source_type = (
        str(fields["robot_type"].item()) if "robot_type" in fields else manifest.get("source_robot_type", "panda")
    )
    source_type = get_backend(source_type).name if source_type != "uninitialized" else None
    source_seed = cache / "06_retarget" / (episode + "_ik.npz")
    if not source_seed.is_file():
        source_seed = cache / "06_retarget" / (episode + "_joint_pose_seed.npz")
    with np.load(source_seed) as archive:
        source_fields = {k: archive[k] for k in archive.files}
    bases = (
        {s: dict(pos=source_fields[s + "_base_pos"], quat=source_fields[s + "_base_quat"]) for s in backend.SIDES}
        if "left_base_pos" in source_fields
        else {
            s: dict(
                pos=source_fields.get("positions", np.array([[0, 0.5, 0], [0, -0.5, 0]]))[i],
                quat=source_fields.get("quaternions", np.array([[1, 0, 0, 0], [1, 0, 0, 0]]))[i],
            )
            for i, s in enumerate(backend.SIDES)
        }
    )
    base_layout = BaseLayout.from_head(ref["obs_head_pose"])
    for side, sign in zip(backend.SIDES, (-1, 1)):
        bases[side]["pos"] = base_layout.on_side(np.asarray(bases[side]["pos"]), sign)
    stage("static_base_sides", **base_layout.audit_bases(bases))
    scene = backend.build(bases)
    model = scene.compile()
    q = np.tile(model.qpos0, (n, 1))
    transferable = source_type == backend.name and source_fields.get("qpos") is not None
    if transferable:
        names = [model.joint(j).name for j in range(model.njnt)]
        oldnames = source_fields.get("state_names")
        if oldnames is None:
            oldmodel = get_backend(source_type).build(bases).compile()
            oldnames = [oldmodel.joint(j).name for j in range(oldmodel.njnt)]
        oldnames = list(oldnames)
        if all(name in oldnames for name in names):
            q = np.asarray(source_fields["qpos"])[:, [oldnames.index(name) for name in names]].copy()
        else:
            transferable = False
    if not transferable:
        for side in backend.SIDES:
            q[:, backend.arm_indices(model, side)] = backend.home(model, side)
        widths = fields.get("widths")
        if widths is None:
            widths = []
            for side, sign in zip(backend.SIDES, (-1.0, 1.0)):
                kp = (
                    _fill_invalid_keypoints(points[side])
                    if masks[:, backend.SIDES.index(side)].any()
                    else np.zeros((n, 21, 3))
                )
                _, _, w, _ = eq12_pose_world(kp, sign)
                widths.append(np.clip(w, 0, backend.spec.gripper_max))
            widths = np.stack(widths, axis=1)
        q = backend.set_openings(model, q, widths)
    validate_inputs(q, times, P, R, masks)
    if n != manifest["frames"]:
        raise ValueError("Reference frame count mismatch")
    stage("physical_command_projection", source_coordinates_transferable=bool(transferable))
    projected = backend.project_seed(model, q, times)
    np.savez_compressed(
        out / "source_and_projected_gripper.npz",
        source_qpos=q,
        projected_qpos=projected,
        timestamps_ns=ref["timestamps_ns"],
    )
    if not transferable:
        stage("camera_aware_base_and_temporal_initializer")
        seeds = generate(
            projected,
            times,
            P,
            R,
            masks,
            ref["obs_head_pose"],
            workspace,
            out / "initialization",
            profile,
            count=2,
            iterations=min(40, max(4, max_iterations)),
            model_backend=backend,
        )
        selected = seeds[0]
        scene, model, projected = selected["spec"], selected["model"], selected["qpos"]
    actualP, actualR = backend.track(model, projected)
    baseline_angles = backend.angular_metrics(actualR, R, masks)
    stage("constant_episode_jaw_branch", mechanically_supported=backend.jaw_symmetry)
    target_R = R.copy()
    flips = [False, False]
    if backend.jaw_symmetry:
        for side in range(2):
            active = masks[:, side]
            raw = backend.rotation_errors(target_R[:, side : side + 1], actualR[:, side : side + 1])[:, 0]
            alternate = target_R[:, side] @ np.diag([-1.0, -1.0, 1.0])
            other = backend.rotation_errors(alternate[:, None], actualR[:, side : side + 1])[:, 0]
            if active.any() and np.mean(other[active] ** 2) < np.mean(raw[active] ** 2):
                target_R[:, side] = alternate
                flips[side] = True
    # Freeze separate original/selected task evidence so later raw-reference
    # review cannot accidentally read the selected equivalent orientation.
    raw_fields = dict(raw_source_fields, p=P, R=original_R, masks=masks, robot_type=np.asarray(backend.name))
    raw_baseline = backend.angular_metrics(actualR, original_R, masks)
    raw_seed = _save_goals(out / "_task_reference/original", episode, raw_fields, raw_baseline)
    selected_fields = dict(fields, p=P, R=target_R, masks=masks, robot_type=np.asarray(backend.name))
    baseline_angles = backend.angular_metrics(actualR, target_R, masks)
    selected_seed = _save_goals(out / "_task_reference/selected", episode, selected_fields, baseline_angles)
    revision.update(
        raw_seed=str(raw_seed),
        seed=str(selected_seed),
        original_goal_source=original_goal_source,
        constant_native_jaw_symmetry_flips=flips,
        robot_type=backend.name,
        target_frame="common_physical_TCP",
        orientation_axes=backend.orientation_axes.tolist(),
    )
    (out / "target_reference.json").write_text(json.dumps(revision, indent=2))
    baseline_motion = motion(projected, times, model, backend)
    baseline_motion.update(
        position_max_m=float(np.linalg.norm(actualP - P, axis=-1)[masks].max()),
        rotation_max_rad=float(backend.rotation_errors(target_R, actualR)[masks].max()),
    )
    (out / "baseline_metrics.json").write_text(json.dumps(baseline_motion, indent=2))
    (out / "review_profile.json").write_text(
        json.dumps(
            dict(
                **profile.as_dict(),
                recovery_attempts=recovery_attempts,
                max_iterations=max_iterations,
                pixel_repair_trials=pixel_repair_trials,
                jaw_optimization_enabled=optimize_jaws,
            ),
            indent=2,
        )
    )
    files = (
        "parallel.py",
        "base_layout.py",
        "pose_fit.py",
        "seed_grid.py",
        "runner.py",
        "solver.py",
        "refinement.py",
        "recovery.py",
        "portfolio.py",
        "view.py",
        "view_base.py",
        "projection.py",
        "validation.py",
        "morphology.py",
    )
    (out / "source_lineage.json").write_text(
        json.dumps(
            dict(
                robot_type=backend.name,
                backend="unified_enhanced",
                source_root=str(SOURCE),
                implementation_sha256={
                    name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in files
                },
                model_asset=str(backend.model_path),
                native_model_sha256=hashlib.sha256(backend.model_path.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )
    stage("preserve_acceptable_input_trajectory")
    result = try_preserve(
        scene,
        projected,
        times,
        P,
        target_R,
        masks,
        baseline_angles,
        ref,
        manifest,
        points,
        out / "original_arm_reuse",
        review_profile=profile,
        model_backend=backend,
    )
    if result is None:
        stage("joint_whole_arm_and_static_base_optimization")

        def check_early_pixels(candidate, report_path):
            return verify(
                candidate["spec"],
                candidate["qpos"],
                ref["obs_head_pose"],
                ref["intrinsics"],
                (manifest["height"], manifest["width"]),
                points,
                masks,
                report_path,
                review_profile=profile,
                model_backend=backend,
            )

        result = recover(
            scene,
            projected,
            times,
            P,
            target_R,
            masks,
            baseline_angles,
            ref["obs_head_pose"],
            ref["intrinsics"],
            (manifest["height"], manifest["width"]),
            workspace,
            out / "recovery",
            review_profile=profile,
            max_iterations=max_iterations,
            attempts=recovery_attempts,
            optimize_jaws=optimize_jaws,
            model_backend=backend,
            check_early_pixels=check_early_pixels,
        )
    else:
        stage("optimization_skipped", reason="input trajectory passed motion, physics and measured-pixel reuse checks")
    target_R = result.get("target_rotations", target_R)
    selected_fields["R"] = target_R
    selected_seed = _save_goals(out / "_task_reference/selected", episode, selected_fields, baseline_angles)
    revision["seed"] = str(selected_seed)
    revision["goal_sha256"] = hashlib.sha256(P.tobytes() + target_R.tobytes() + masks.tobytes()).hexdigest()
    revision["raw_goal_sha256"] = hashlib.sha256(P.tobytes() + original_R.tobytes() + masks.tobytes()).hexdigest()
    revision["constant_native_jaw_symmetry_flips"] = [
        bool(a) ^ bool(b) for a, b in zip(flips, result.get("relative_flips", [False, False]))
    ]
    (out / "target_reference.json").write_text(json.dumps(revision, indent=2))
    if not optimize_jaws:
        np.testing.assert_allclose(
            result["qpos"][:, backend.finger_indices(result["model"])],
            projected[:, backend.finger_indices(model)],
            atol=1e-7,
            rtol=0,
        )
    stage("all_frame_calibrated_pixel_review")
    pixel = result.get("projection_report")
    if pixel is None:
        pixel = verify(
            result["spec"],
            result["qpos"],
            ref["obs_head_pose"],
            ref["intrinsics"],
            (manifest["height"], manifest["width"]),
            points,
            masks,
            out / "projection_verification.json",
            review_profile=profile,
            model_backend=backend,
        )
    if result["record"]["passed"] and not pixel["passed"] and pixel_repair_trials:
        stage("pixel_driven_local_and_base_recovery")
        result, pixel = repair_pixels(
            result,
            pixel,
            times,
            P,
            target_R,
            masks,
            baseline_angles,
            ref["obs_head_pose"],
            ref["intrinsics"],
            (manifest["height"], manifest["width"]),
            points,
            workspace,
            out / "pixel_recovery",
            review_profile=profile,
            max_trials=pixel_repair_trials,
        )
    (out / "projection_verification.json").write_text(json.dumps(pixel, indent=2))
    (out / "task_tcp_mapping_result.json").write_text(
        json.dumps(dict(result["record"], backend="unified_enhanced", robot_type=backend.name), indent=2)
    )
    (out / "solved_scene.xml").write_text(ET.tostring(backend.standalone(result["spec"]), encoding="unicode"))
    np.savez_compressed(out / "solved_track.npz", qpos=result["qpos"], timestamp=times)
    np.savez_compressed(out / "task_tcp_goals.npz", positions=P, rotations=target_R, masks=masks)
    stage("original_camera_render")
    render(result["spec"], result["qpos"], cache, reference, out, masks, model_backend=backend)
    stage("independent_exported_model_reload")
    from .validation import precompute

    shared = precompute(out, "parallel_gripper", reference.name, reference, backend.name)
    raw = validate(
        out,
        "parallel_gripper",
        reference.name,
        reference_dir=reference,
        seed_source=raw_seed,
        review_profile=profile,
        robot_type=backend.name,
        precomputed=shared,
    )
    (out / "original_reference_validation.json").write_text(json.dumps(raw, indent=2))
    final = validate(
        out,
        "parallel_gripper",
        reference.name,
        reference_dir=reference,
        seed_source=selected_seed,
        review_profile=profile,
        robot_type=backend.name,
        precomputed=shared,
    )
    report = dict(
        backend="unified_enhanced",
        robot_type=backend.name,
        passed=bool(final["passed"]),
        generated=True,
        frames=n,
        review_profile=profile.name,
        visual_review_pending=True,
        baseline=baseline_motion,
        improved=motion(result["qpos"], times, result["model"], backend),
        source_rotation_revision=revision,
        original_reference_passed=raw["passed"],
        source_positions_camera_and_clock_preserved=True,
        native_jaw_geometry_and_rigid_mount_preserved=True,
        finger_trajectory_held_during_arm_optimization=not optimize_jaws,
        physical_state_dimension=result["model"].nq,
        independent_command_dimension=final["independent_action_dimension"],
        object_contact_validated=False,
        training_validated=False,
    )
    (out / "replacement_report.json").write_text(json.dumps(report, indent=2))
    status.update(complete=True, generated=True, passed=bool(final["passed"]), visual_review_pending=True)
    stage("complete")
    return report


def run_cached(args):
    try:
        return run_case(
            args.orientation_cache,
            args.hand_reference_dir,
            args.output_dir,
            getattr(args, "hand_rotation_policy", "stabilize"),
            max_iterations=getattr(args, "gripper_max_iterations", 24),
            review_profile=getattr(args, "gripper_review_profile", "balanced"),
            recovery_attempts=getattr(args, "gripper_recovery_attempts", 4),
            optimize_jaws=getattr(args, "gripper_optimize_jaws", False),
            pixel_repair_trials=getattr(args, "gripper_pixel_repair_trials", 20),
            robot_type=args.robot_type,
        )
    except Exception as exc:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        status = output / "status.json"
        record = json.loads(status.read_text()) if status.exists() else {}
        record.update(complete=False, passed=False, error=str(exc), updated=time.time())
        status.write_text(json.dumps(record, indent=2))
        raise


def _nearest_source_indices(source_timestamps_ns, target_timestamps_ns):
    source = np.asarray(source_timestamps_ns, dtype=np.int64)
    target = np.asarray(target_timestamps_ns, dtype=np.int64)
    right = np.searchsorted(source, target, side="left").clip(0, len(source) - 1)
    left = np.maximum(right - 1, 0)
    choose_left = np.abs(target - source[left]) <= np.abs(source[right] - target)
    return np.where(choose_left, left, right).astype(np.int64)


def _resample_keypoints_2d(points, source_timestamps_ns, target_timestamps_ns):
    if points is None:
        return None
    values = np.asarray(points, dtype=float)
    source = np.asarray(source_timestamps_ns, dtype=np.float64)
    target = np.asarray(target_timestamps_ns, dtype=np.float64)
    if len(values) == len(target) and np.array_equal(source, target):
        return values
    flat = values.reshape(len(values), -1)
    result = np.stack([np.interp(target, source, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return result.reshape(len(target), *values.shape[1:])


def run_prepared(args):
    """EgoVerse/preprocessed input enters the exact same enhanced run_case."""
    from steps.loader import load_episode, process_episode
    from steps.config import dataset_intrinsics_k

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    backend = get_backend(args.robot_type)
    summaries = []
    states = sorted(Path(args.state_dir).glob("*.npz"))
    if args.episodes:
        states = [p for p in states if p.stem in args.episodes]
    if not states:
        raise ValueError("No annotated episodes selected")
    for state in states:
        episode = state.stem
        source = Path(args.zarr_dir) / episode
        data = process_episode(str(source), target_fps=float(getattr(args, "fps", 30.0)))
        if data is None:
            raise ValueError("Episode has no valid frames after preprocessing: " + episode)
        n = len(np.load(state)["state"])
        if data["total_frames"] != n:
            raise ValueError(
                "Prepared state and loader preprocessing disagree for "
                + episode
                + f": state={n}, loaded={data['total_frames']}"
            )
        raw_data = load_episode(str(source))
        source_frame_indices = _nearest_source_indices(raw_data["timestamps_ns"], data["timestamps_ns"])
        cap = cv2.VideoCapture(str(Path(args.bg_dir) / episode / "bg.mp4"))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise FileNotFoundError("Missing background for " + episode)
        H, W = frame.shape[:2]
        K = dataset_intrinsics_k(data["attributes"], img_shape=(H, W))
        if K is None:
            raise ValueError("Missing camera intrinsics for " + episode)
        cache = output / "_prepared" / episode / "cache"
        reference = output / "_prepared" / episode / "reference"
        reference.mkdir(parents=True, exist_ok=True)
        (cache / "06_retarget").mkdir(parents=True, exist_ok=True)
        for name, path in [
            ("04_inpaint", args.bg_dir),
            ("03_mask", getattr(args, "mask_dir", None)),
            ("05_depth", getattr(args, "scene_depth_dir", None)),
        ]:
            if path and not (cache / name).exists():
                (cache / name).symlink_to(Path(path).resolve(), target_is_directory=True)
        fields = {k: data[k] for k in ("left_obs_keypoints", "right_obs_keypoints", "obs_head_pose", "timestamps_ns")}
        fields.update(intrinsics=K, source_frame_indices=source_frame_indices)
        np.savez_compressed(reference / "hand_reference.npz", **fields)
        reference_manifest = dict(
            episode=episode,
            frames=n,
            height=H,
            width=W,
            fps=float(1e9 / np.median(np.diff(data["timestamps_ns"]))),
            source_input=str(source),
            source_robot_type="uninitialized",
            depth_mode=getattr(args, "depth_mode", "alpha"),
        )
        if reference_manifest["depth_mode"] == "depth-aware":
            depth_root = getattr(args, "scene_depth_dir", None)
            if not depth_root:
                raise ValueError("Depth-aware input requires --scene_depth_dir")
            reference_manifest.update(
                scene_depth_path=str(Path(depth_root) / episode / "scene_depth.npz"),
                depth_epsilon=float(getattr(args, "depth_epsilon", 0.02)),
                depth_temporal_window=int(getattr(args, "depth_temporal_window", 5)),
                depth_transition_width=float(getattr(args, "depth_transition_width", 0.04)),
            )
        (reference / "manifest.json").write_text(json.dumps(reference_manifest, indent=2))
        from steps.retarget.episode import load_episode_keypoints_2d

        keypoints_2d = load_episode_keypoints_2d(args.zarr_dir, episode, raw_data["total_frames"])
        keypoints_2d = tuple(
            _resample_keypoints_2d(points, raw_data["timestamps_ns"], data["timestamps_ns"])
            for points in keypoints_2d
        )
        positions = []
        rotations = []
        widths = []
        masks = []
        for side, sign in zip(backend.SIDES, (-1.0, 1.0)):
            kp = np.asarray(data[side + "_obs_keypoints"]).reshape(n, 21, 3)
            valid = np.isfinite(kp).all((1, 2)) & (np.abs(kp) < 1e8).all((1, 2))
            if valid.any():
                p, R, w, _ = eq12_pose_world(
                    _fill_invalid_keypoints(kp),
                    sign,
                    keypoints_2d=keypoints_2d[backend.SIDES.index(side)],
                    head_pose=data["obs_head_pose"],
                )
                p, R, w = smooth_retarget_targets(
                    p,
                    R,
                    w,
                    window=getattr(args, "target_smooth_window", 11),
                    polyorder=getattr(args, "target_smooth_polyorder", 3),
                    orientation_sigma=getattr(args, "target_orientation_sigma", 6.0),
                    width_max=backend.spec.gripper_max,
                    keypoints_2d=keypoints_2d[backend.SIDES.index(side)],
                    hand_sign=sign,
                    head_pose=data["obs_head_pose"],
                )
            else:
                p = np.zeros((n, 3))
                R = np.tile(np.eye(3), (n, 1, 1))
                w = np.zeros(n)
            positions.append(p)
            rotations.append(R)
            widths.append(w)
            masks.append(valid)
        target = dict(
            p=np.stack(positions, axis=1),
            R=np.stack(rotations, axis=1),
            widths=np.stack(widths, axis=1),
            masks=np.stack(masks, axis=1),
            robot_type=np.asarray("uninitialized"),
            fps=np.asarray(getattr(args, "fps", 30.0)),
        )
        _save_goals(cache / "06_retarget", episode, target, {})
        result = output / "_render" / episode
        parameters = SimpleNamespace(**vars(args))
        parameters.orientation_cache = cache
        parameters.hand_reference_dir = reference
        parameters.output_dir = result
        report = run_cached(parameters)
        metadata = dict(
            camera_K=K,
            obs_head_pose=data["obs_head_pose"],
            timestamp=(data["timestamps_ns"] - data["timestamps_ns"][0]) / 1e9,
            source_frame_indices=source_frame_indices,
            timestamps_ns=data["timestamps_ns"],
        )
        label = stage_episode(result, output, episode, n, metadata)
        summaries.append(
            dict(
                episode=episode,
                robot_type=backend.name,
                output=str(output / (episode + "_robot_on_bg.mp4")),
                passed=report["passed"],
                failed_checks=label["failed_checks"],
                backend="unified_enhanced",
            )
        )
    (output / "summary.json").write_text(json.dumps(summaries, indent=2))
    return summaries


def replace_pipeline_outputs(args, root, original_retarget):
    """Compatibility call; the generic enhanced runner owns all robot types."""
    root = Path(root)
    forwarded = SimpleNamespace(**vars(args))
    forwarded.zarr_dir = args.input_dir
    forwarded.state_dir = str(root / "02_align")
    forwarded.bg_dir = str(root / "04_inpaint")
    forwarded.mask_dir = str(root / "03_mask")
    forwarded.output_dir = str(original_retarget)
    run_prepared(forwarded)
    return Path(original_retarget)

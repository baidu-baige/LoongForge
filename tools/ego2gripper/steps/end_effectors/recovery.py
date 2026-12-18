# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Finite automatic recovery used by the normal gripper entrypoint for any episode."""

import hashlib
import json
import os
import multiprocessing as mp
from contextlib import contextmanager
from .parallel import cpu_pool, ordered_results, worker_count
from pathlib import Path
import mujoco
import numpy as np
from .base_layout import BaseLayout
from .morphology import get_backend
from .policy import get_profile, select_windows
from .solver import remap_arms
from .refinement import refine
from .projection import verify
from steps.retarget.joint_pose import angular_eligible

# Soft rotation weight for the final polish SQP (solver default is 15).
# 100 was the smallest probed weight that cleared the gate-only samples.
POLISH_ROTATION_WEIGHT = 100.0
EARLY_POLISH_ITERATIONS = 6


def measure(spec, q, times, P, R, masks, baseline, head, K, shape, workspace, profile, model_backend=None):
    native = get_backend(model_backend)
    arm_contacts = native.arm_contacts
    angular_metrics = native.angular_metrics
    ViewConstraints = native.view_constraints
    profile = get_profile(profile)
    model = spec.compile()
    flags = int(model.opt.disableflags)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    positions, rotations = native.track(model, q)
    position_error = np.linalg.norm(positions - P, axis=-1)
    rotation_error = native.rotation_errors(R, rotations)
    model.opt.disableflags = flags
    contacts = arm_contacts(model, q)
    penetration = max(
        (pair["penetration_m"] for row in contacts["arm_collisions"] for pair in row["pairs"]), default=0.0
    )
    speed = float(np.max(np.abs(np.diff(q, axis=0) / np.diff(times)[:, None]) / native.speed_limits(model)))
    limits = float(max(0.0, np.max(native.joint_bounds(model)[:, 0] - q), np.max(q - native.joint_bounds(model)[:, 1])))
    angular = bool(angular_eligible(angular_metrics(rotations, R, masks), baseline))
    mount = native.audit_connection(model, q)
    coupling = native.coupling_error(model, q)
    pe, re = float(position_error[masks].max()), float(rotation_error[masks].max())
    layout = ViewConstraints(head, K, shape, P, masks, workspace_points=workspace).audit(model, q)
    passed = bool(
        pe <= profile.position_m
        and re <= profile.rotation_rad
        and angular
        and speed <= 1.00001
        and limits <= 1e-5
        and coupling < 1e-8
        and mount["passed"]
        and contacts["arm_collision_samples"] == 0
    )
    mount_layout = BaseLayout.from_head(head)
    side_audit = mount_layout.audit_bases(native.bases(model, q[0]))
    passed = passed and side_audit["passed"]
    record = dict(
        base_layout=side_audit,
        passed=passed,
        eef_position_max_m=pe,
        eef_rotation_max_rad=re,
        speed_to_native_cap_ratio=speed,
        joint_limit_violation=limits,
        original_orientation_angular_gate_passed=angular,
        arm_collision_samples=contacts["arm_collision_samples"],
        native_penetration_max_m=penetration,
        coupling_residual_max_rad=coupling,
        view_layout=layout,
        review_profile=profile.name,
        pixel_validation_pending=True,
    )
    weights = np.max(
        np.where(masks, np.maximum(position_error / profile.position_m, rotation_error / profile.rotation_rad), 0.0),
        axis=1,
    )
    weights = np.maximum(weights - 1.0, 0.0)
    for row in contacts["arm_collisions"]:
        weights[row["frame"]] += max(pair["penetration_m"] for pair in row["pairs"]) / 0.003
    return dict(
        base_layout=mount_layout,
        backend=native,
        spec=spec,
        model=model,
        qpos=q.copy(),
        record=record,
        collisions=contacts,
        failure_weights=weights,
        target_rotations=R.copy(),
        relative_flips=[False, False],
    )


def candidate_rank(result, profile):
    profile = get_profile(profile)
    row = result["record"]
    violation = max(
        row["eef_position_max_m"] / profile.position_m,
        row["eef_rotation_max_rad"] / profile.rotation_rad,
        row["speed_to_native_cap_ratio"],
        1.0 + row.get("native_penetration_max_m", 0.0) / 0.003,
        1.01 if not row.get("original_orientation_angular_gate_passed", True) else 0.0,
    )
    return (not row["passed"], violation, row.get("arm_collision_samples") or 0)


def repair_physical_windows(
    result,
    times,
    P,
    R,
    masks,
    baseline,
    head,
    K,
    shape,
    workspace,
    output,
    review_profile="balanced",
    max_windows=2,
    optimize_jaws=False,
):
    native = get_backend(result.get("backend"))
    profile = get_profile(review_profile)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    best = measure(
        result["spec"],
        result["qpos"],
        times,
        P,
        R,
        masks,
        baseline,
        head,
        K,
        shape,
        workspace,
        profile,
        model_backend=native,
    )
    windows = select_windows(best["failure_weights"], max_windows=max_windows)
    history = []
    for index, (lo, hi) in enumerate(windows):
        fixed = ([0, 1] if lo else []) + ([hi - lo - 2, hi - lo - 1] if hi < len(times) else [])
        local = refine(
            dict(best, qpos=best["qpos"][lo:hi].copy(), record=dict(passed=False, view_layout={})),
            times[lo:hi],
            P[lo:hi],
            R[lo:hi],
            masks[lo:hi],
            head[lo:hi],
            K,
            shape,
            baseline,
            output / f"window_{index}",
            workspace_points=workspace[lo:hi],
            preferred=best["qpos"][lo:hi].copy(),
            fixed_bases=True,
            fixed_frames=fixed,
            check_local_angular=False,
            enforce_proxy_guards=False,
            joint_trust=0.12,
            review_profile=profile,
            optimize_jaws=optimize_jaws,
            max_iterations=6,
        )
        proposed = best["qpos"].copy()
        proposed[lo:hi] = local["qpos"]
        # Repair roundoff in frozen endpoints, then recompute every full-track guard.
        for frame in fixed:
            if np.max(np.abs(proposed[lo + frame] - best["qpos"][lo + frame])) > 1e-8:
                raise ValueError("Local repair changed a frozen boundary")
            proposed[lo + frame] = best["qpos"][lo + frame]
        checked = measure(
            best["spec"],
            proposed,
            times,
            P,
            R,
            masks,
            baseline,
            head,
            K,
            shape,
            workspace,
            profile,
            model_backend=native,
        )
        take = candidate_rank(checked, profile) < candidate_rank(best, profile)
        history.append(dict(window=[lo, hi], accepted=take, record=checked["record"]))
        if take:
            best = checked
        if best["record"]["passed"]:
            break
    (output / "selection.json").write_text(json.dumps(history, indent=2))
    return best


def _seed_batch(arguments):
    from .portfolio import generate

    seeds = generate(*arguments[:-1], model_backend=arguments[-1])
    return [(s["backend"].bases(s["model"], s["qpos"][0]), s["qpos"], s["flips"]) for s in seeds]


def _seed_process(write, arguments):
    try:
        write.send((True, _seed_batch(arguments)))
    except Exception as exc:
        write.send((False, repr(exc)))
    finally:
        write.close()


@contextmanager
def _prefetch_seeds(arguments, enabled):
    """Fit the GPU seeds while the primary CPU recovery runs. Only arrays cross processes."""
    if not enabled:
        yield lambda: _seed_batch(arguments)
        return
    ctx = mp.get_context("spawn")
    read, write = ctx.Pipe(duplex=False)
    process = ctx.Process(target=_seed_process, args=(write, arguments))
    try:
        process.start()
        write.close()

        def receive():
            try:
                ok, value = read.recv()
            except EOFError:
                ok, value = False, "seed process exited early"
            if ok:
                return value
            # Only a needed speculative failure triggers the ordinary serial path.
            process.join()
            print("SEED_PREFETCH_RETRY", value, flush=True)
            return _seed_batch(arguments)

        yield receive
    finally:
        write.close()
        read.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
            process.close()


def solve(
    spec,
    q,
    times,
    P,
    R,
    masks,
    baseline,
    head,
    K,
    shape,
    workspace,
    output,
    review_profile="balanced",
    max_iterations=24,
    attempts=4,
    optimize_jaws=False,
    model_backend=None,
    check_early_pixels=None,
):
    native = get_backend(model_backend)
    """Reuse one code path for source, wrist symmetry, neutral and camera-aware seeds."""
    profile = get_profile(review_profile)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not 1 <= attempts <= 8 or not 1 <= max_iterations <= 120:
        raise ValueError("Recovery attempts must be 1..8 and iterations 1..120")
    mount_layout = BaseLayout.from_head(head)
    seed_bases = native.bases(spec.compile(), q[0])
    if not mount_layout.audit_bases(seed_bases)["passed"]:
        for side, sign in zip(native.SIDES, (-1, 1)):
            seed_bases[side]["pos"] = mount_layout.on_side(seed_bases[side]["pos"], sign)
        spec = native.build(seed_bases)
    best = measure(spec, q, times, P, R, masks, baseline, head, K, shape, workspace, profile, model_backend=native)
    history = []
    early_progress = None
    early_key = None

    def primary(attempt):
        relative_flips = [False, False]
        target = R.copy()
        candidate_spec, candidate_q = best["spec"], best["qpos"].copy()
        method = "native_continuation"
        if attempt == 1:
            # Whole-episode constant wrist shift. Never pick symmetry per frame.
            method = "constant_wrist_branch"
            changed = False
            model = candidate_spec.compile()
            for side, name in enumerate(native.SIDES):
                if not native.jaw_symmetry:
                    continue
                joint = model.joint(native.arm_joint_names(name)[-1])
                adr = int(joint.qposadr[0])
                lower, upper = native.joint_bounds(model)[adr]
                choices = [
                    turn
                    for turn in (-np.pi, np.pi)
                    if np.all(candidate_q[:, adr] + turn >= lower) and np.all(candidate_q[:, adr] + turn <= upper)
                ]
                if choices:
                    turn = min(choices, key=lambda value: abs(float(np.mean(candidate_q[:, adr] + value))))
                    proposed = candidate_q.copy()
                    proposed[:, adr] += turn
                    oldP, oldR = native.track(model, candidate_q[:1])
                    newP, newR = native.track(model, proposed[:1])
                    if (
                        np.linalg.norm(oldP[0, side] - newP[0, side]) > 1e-7
                        or np.linalg.norm(newR[0, side] - oldR[0, side] @ np.diag([-1.0, -1.0, 1.0])) > 1e-6
                    ):
                        continue
                    candidate_q = proposed
                    target[:, side] = target[:, side] @ np.diag([-1.0, -1.0, 1.0])
                    relative_flips[side] = True
                    changed = True
            if not changed:
                method = "neutral_elbow_branch"
                from .initialize import initialize

                candidate_spec, _, candidate_q = initialize(
                    q,
                    times,
                    P,
                    target,
                    masks,
                    output / f"initializer_{attempt}",
                    branch="elbow",
                    model_backend=native,
                    base_layout=BaseLayout.from_head(head),
                )
        return solve_candidate(attempt, method, candidate_spec, candidate_q, target, relative_flips)

    def solve_candidate(attempt, method, candidate_spec, candidate_q, target, relative_flips):
        model = candidate_spec.compile()
        solved = remap_arms(
            model,
            candidate_q,
            times,
            output / f"attempt_{attempt}",
            target_positions=P,
            target_rotations=target,
            target_masks=masks,
            angular_baseline=baseline,
            head_poses=head,
            camera_K=K,
            image_shape=shape,
            hand_workspace_points=workspace,
            trajectory_reference=candidate_q,
            optimize_fingers=optimize_jaws,
            model_backend=native,
            max_iterations=max_iterations,
            review_profile=profile,
        )
        if (
            not solved["record"]["passed"]
            and solved["record"]["eef_position_max_m"] <= 0.03
            and solved["record"]["eef_rotation_max_rad"] <= 0.65
        ):
            solved = refine(
                solved,
                times,
                P,
                target,
                masks,
                head,
                K,
                shape,
                baseline,
                output / f"projection_{attempt}",
                workspace_points=workspace,
                full_base=True,
                preferred=solved["qpos"].copy(),
                enforce_proxy_guards=False,
                review_profile=profile,
                optimize_jaws=optimize_jaws,
                max_iterations=6,
            )
        checked = measure(
            solved["spec"],
            solved["qpos"],
            times,
            P,
            target,
            masks,
            baseline,
            head,
            K,
            shape,
            workspace,
            profile,
            model_backend=native,
        )
        if (
            not checked["record"]["passed"]
            and checked["record"]["eef_position_max_m"] <= 0.03
            and checked["record"]["eef_rotation_max_rad"] <= 0.65
        ):
            checked = repair_physical_windows(
                checked,
                times,
                P,
                target,
                masks,
                baseline,
                head,
                K,
                shape,
                workspace,
                output / f"local_{attempt}",
                profile,
                optimize_jaws=optimize_jaws,
            )
        checked["target_rotations"] = target.copy()
        checked["relative_flips"] = relative_flips
        return method, checked

    def select(attempt, method, checked):
        nonlocal best
        relative_flips = checked["relative_flips"]
        take = candidate_rank(checked, profile) < candidate_rank(best, profile)
        history.append(
            dict(
                attempt=attempt,
                method=method,
                selected=take,
                constant_symmetry_flips=relative_flips,
                record=checked["record"],
            )
        )
        if take:
            best = checked
        (output / "recovery_report.json").write_text(
            json.dumps(
                dict(
                    review_profile=profile.name,
                    attempts=history,
                    best=best["record"],
                    automatic=True,
                    input_specific_constants=False,
                    optimizer_success_is_final_acceptance=False,
                ),
                indent=2,
            )
        )

    args = (
        q,
        times,
        P,
        R,
        masks,
        head,
        workspace,
        output / "camera_initializer",
        profile,
        max(2, attempts - 2),
        min(60, max(20, max_iterations)),
        native.name,
    )
    overlap = (
        attempts > 2
        and os.environ.get("EGO2ROBOT_JOINT_POSE_REPAIR_OVERLAP", "1") == "1"
        and not mp.current_process().daemon
    )
    seeds = []
    with _prefetch_seeds(args, overlap) as get_seeds:
        for attempt in range(min(2, attempts)):
            method, checked = primary(attempt)
            select(attempt, method, checked)
            row = best["record"]
            if attempt == 0 and (
                check_early_pixels is not None
                and not row["passed"]
                and not row["original_orientation_angular_gate_passed"]
                and row["eef_position_max_m"] <= profile.position_m
                and row["eef_rotation_max_rad"] <= profile.rotation_rad
                and row["arm_collision_samples"] == 0
                and row["base_layout"]["passed"]
                and row["speed_to_native_cap_ratio"] <= 1.00001
                and row["joint_limit_violation"] <= 1e-5
                and row["coupling_residual_max_rad"] < 1e-8
                and native.audit_connection(best["model"], best["qpos"])["passed"]
            ):
                # Try the existing angular-only repair ahead of the other seeds.
                # Failed probes must leave the best trajectory and fallback ordering intact.
                early_dir = output / "early_rotation_probe"
                early_dir.mkdir(exist_ok=True)
                # Keep the exact numerical prefix for a later retry with identical inputs.
                early_key = _rotation_seed_key(best)
                early_progress = {}
                proposed, diag = rotation_polish(
                    best,
                    times,
                    P,
                    masks,
                    baseline,
                    head,
                    K,
                    shape,
                    workspace,
                    early_dir,
                    profile,
                    max_iterations,
                    optimize_jaws,
                    native,
                    probe=True,
                    rotation_progress=early_progress,
                )
                if proposed["record"]["passed"]:
                    pixels = check_early_pixels(proposed, early_dir / "projection_verification.json")
                    diag["pixel_passed"] = pixels["passed"]
                    if pixels["passed"]:
                        best = dict(proposed, projection_report=pixels)
                diag["selected"] = best.get("projection_report") is not None
                history.append(dict(diag, attempt="early"))
                (output / "recovery_report.json").write_text(
                    json.dumps(
                        dict(
                            review_profile=profile.name,
                            attempts=history,
                            best=best["record"],
                            automatic=True,
                            input_specific_constants=False,
                            optimizer_success_is_final_acceptance=False,
                        ),
                        indent=2,
                    )
                )
            if best["record"]["passed"]:
                break
        if not best["record"]["passed"] and attempts > 2:
            seeds = get_seeds()

    if seeds:

        def independent(index):
            bases, seed_q, flips = seeds[index]
            target = R.copy()
            for side, flip in enumerate(flips):
                if flip:
                    target[:, side] = target[:, side] @ np.diag([-1.0, -1.0, 1.0])
            _, checked = solve_candidate(
                index + 2, "camera_aware_base_and_temporal_ik", native.build(bases), seed_q, target, flips
            )
            # Native specs contain process-local handles; rebuild only the selected model.
            mount_poses = native.bases(checked["model"], checked["qpos"][0])
            return mount_poses, {k: v for k, v in checked.items() if k not in ("spec", "model", "backend")}

        count = worker_count("EGO2ROBOT_CANDIDATE_WORKERS", 8, len(seeds))
        with cpu_pool(independent, count) as pool:
            for index, (bases, checked) in enumerate(ordered_results(pool, independent, range(len(seeds)), count)):
                checked["spec"] = native.build(bases)
                checked.update(model=checked["spec"].compile(), backend=native)
                select(index + 2, "camera_aware_base_and_temporal_ik", checked)
                if best["record"]["passed"]:
                    break
    if (
        not best["record"]["passed"]
        and best["record"]["eef_position_max_m"] <= 0.03
        and best["record"]["eef_rotation_max_rad"] <= 0.65
    ):
        # The reference, limits, solver configuration and budget are fixed within solve().
        progress = early_progress if early_progress and early_key == _rotation_seed_key(best) else None
        best, row = rotation_polish(
            best,
            times,
            P,
            masks,
            baseline,
            head,
            K,
            shape,
            workspace,
            output,
            profile,
            max_iterations,
            optimize_jaws,
            native,
            rotation_progress=progress,
        )
        history.append(dict(row, attempt=len(history)))
        (output / "recovery_report.json").write_text(
            json.dumps(
                dict(
                    review_profile=profile.name,
                    attempts=history,
                    best=best["record"],
                    automatic=True,
                    input_specific_constants=False,
                    optimizer_success_is_final_acceptance=False,
                ),
                indent=2,
            )
        )
    return best


def _rotation_seed_key(result):
    model = result["spec"].compile()
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    arrays = (binary, result["qpos"], result["target_rotations"])
    return tuple((a.shape, a.dtype.str, hashlib.sha256(a.tobytes()).digest()) for a in arrays)


def rotation_polish(
    best,
    times,
    P,
    masks,
    baseline,
    head,
    K,
    shape,
    workspace,
    output,
    profile,
    max_iterations,
    optimize_jaws,
    native,
    *,
    probe=False,
    rotation_progress=None,
):
    """Most failed attempts stop on the position/rotation ball boundary with the
    default soft rotation weight (15) too weak to lower the mean orientation
    error the angular gate measures.  Continue once from the selected track with
    a heavier rotation residual; acceptance is the same unslacked measure and
    ranking as every other attempt."""
    target = best["target_rotations"]
    output = Path(output)
    resumed = len(rotation_progress.get("history", ())) if rotation_progress else 0
    solved = remap_arms(
        best["spec"].compile(),
        best["qpos"].copy(),
        times,
        output / "rotation_polish",
        target_positions=P,
        target_rotations=target,
        target_masks=masks,
        angular_baseline=baseline,
        head_poses=head,
        camera_K=K,
        image_shape=shape,
        hand_workspace_points=workspace,
        trajectory_reference=best["qpos"].copy(),
        optimize_fingers=optimize_jaws,
        model_backend=native,
        max_iterations=min(24, max_iterations),
        review_profile=profile,
        rotation_weight=POLISH_ROTATION_WEIGHT,
        probe_iterations=EARLY_POLISH_ITERATIONS if probe else None,
        rotation_progress=rotation_progress,
    )
    if probe and not solved["record"]["passed"]:
        angular_candidate = rotation_progress.get("angular_candidate")
        if angular_candidate is not None:
            solved = angular_candidate[1]
    close = solved["record"]["eef_position_max_m"] <= 0.03 and solved["record"]["eef_rotation_max_rad"] <= 0.65
    if (
        not solved["record"]["passed"]
        and close
        and (not probe or solved["record"]["original_orientation_angular_gate_passed"])
    ):
        solved = refine(
            solved,
            times,
            P,
            target,
            masks,
            head,
            K,
            shape,
            baseline,
            output / "rotation_polish_projection",
            workspace_points=workspace,
            full_base=True,
            preferred=solved["qpos"].copy(),
            enforce_proxy_guards=False,
            review_profile=profile,
            optimize_jaws=optimize_jaws,
            max_iterations=1 if probe else 6,
        )
    checked = measure(
        solved["spec"],
        solved["qpos"],
        times,
        P,
        target,
        masks,
        baseline,
        head,
        K,
        shape,
        workspace,
        profile,
        model_backend=native,
    )
    if (
        not probe
        and not checked["record"]["passed"]
        and checked["record"]["eef_position_max_m"] <= 0.03
        and checked["record"]["eef_rotation_max_rad"] <= 0.65
    ):
        checked = repair_physical_windows(
            checked,
            times,
            P,
            target,
            masks,
            baseline,
            head,
            K,
            shape,
            workspace,
            output / "rotation_polish_local",
            profile,
            optimize_jaws=optimize_jaws,
        )
    checked["target_rotations"] = target.copy()
    checked["relative_flips"] = best["relative_flips"]
    take = candidate_rank(checked, profile) < candidate_rank(best, profile)
    row = dict(
        method="rotation_weighted_polish",
        selected=take,
        resumed_sqp_iterations=resumed,
        sqp_iterations=len(rotation_progress["history"]) if rotation_progress is not None else None,
        constant_symmetry_flips=best["relative_flips"],
        record=checked["record"],
    )
    return (checked if take else best), row


def repair_pixels(
    result,
    pixel,
    times,
    P,
    R,
    masks,
    baseline,
    head,
    K,
    shape,
    points,
    workspace,
    output,
    review_profile="balanced",
    max_trials=20,
):
    native = get_backend(result.get("backend"))
    """Choose an occlusion interval from actual pixels and test elbow alternatives."""
    profile = get_profile(review_profile)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    weights = np.array(
        [
            max(
                row["work_region_occluded_fraction"] / profile.max_work_region_occlusion,
                row["hand_occluded_by_proximal_fraction"] / profile.mean_hand_proximal_occlusion,
                row["arm_image_fraction"] / profile.max_arm_image_fraction,
            )
            for row in pixel["rows"]
        ]
    )
    windows = select_windows(np.maximum(weights - 1.0, 0.0), max_windows=1)
    if not windows:
        windows = select_windows(weights, max_windows=1)
    best, best_pixel = result, pixel
    history = []

    def score(report):
        return max(
            report["measurements"][name] / getattr(profile, name)
            for name in profile.pixel_checks(report["measurements"])
        )

    if not windows:
        return best, best_pixel
    lo, hi = windows[0]
    for trial, (side, amplitude) in enumerate([(s, a) for s in native.SIDES for a in (-0.25, 0.25)][:max_trials]):
        model = best["spec"].compile()
        data = mujoco.MjData(model)
        adr = native.arm_indices(model, side)
        dofs = native.arm_dofs(model, side)
        directions = []
        for state in best["qpos"][lo:hi]:
            data.qpos[:] = state
            mujoco.mj_forward(model, data)
            _, _, Jp, Jr = native.pose_and_jac(model, data, side, dofs)
            _, _, vectors = np.linalg.svd(np.vstack([Jp, Jr]), full_matrices=True)
            direction = vectors[-1]
            if directions and directions[-1] @ direction < 0:
                direction = -direction
            directions.append(direction)
        desired = best["qpos"][lo:hi].copy()
        desired[:, adr] += amplitude * np.sin(np.linspace(0, np.pi, hi - lo))[:, None] ** 2 * np.asarray(directions)
        fixed = ([0, 1] if lo else []) + ([hi - lo - 2, hi - lo - 1] if hi < len(times) else [])
        folder = output / f"trial_{trial}"
        repaired = refine(
            dict(best, qpos=best["qpos"][lo:hi].copy(), record=dict(passed=False, view_layout={})),
            times[lo:hi],
            P[lo:hi],
            R[lo:hi],
            masks[lo:hi],
            head[lo:hi],
            K,
            shape,
            baseline,
            folder,
            workspace_points=workspace[lo:hi],
            fixed_bases=True,
            fixed_frames=fixed,
            preferred=desired,
            check_local_angular=False,
            enforce_proxy_guards=False,
            review_profile=profile,
            joint_trust=0.15,
            max_iterations=6,
        )
        proposed = best["qpos"].copy()
        proposed[lo:hi] = repaired["qpos"]
        for frame in fixed:
            proposed[lo + frame] = best["qpos"][lo + frame]
        checked = measure(
            best["spec"],
            proposed,
            times,
            P,
            R,
            masks,
            baseline,
            head,
            K,
            shape,
            workspace,
            profile,
            model_backend=native,
        )
        row = dict(window=[lo, hi], side=side, amplitude=amplitude, physical_passed=checked["record"]["passed"])
        if checked["record"]["passed"]:
            measured = verify(
                checked["spec"],
                proposed,
                head,
                K,
                shape,
                points,
                masks,
                folder / "projection_verification.json",
                review_profile=profile,
                model_backend=native,
            )
            row.update(pixel_score=score(measured), measurements=measured["measurements"])
            if score(measured) < score(best_pixel):
                best, best_pixel = checked, measured
        history.append(row)
        (output / "recovery_report.json").write_text(json.dumps(history, indent=2))
        if best_pixel["passed"]:
            break
    # The successful raster-preference repair also allows one shared static-base
    # adjustment. Select the temporal center from actual failed pixels, never a case id.
    trial_index = len(history)
    previous_score = None
    for round_index in range(2):
        if best_pixel["passed"] or trial_index >= max_trials:
            break
        current_score = score(best_pixel)
        if previous_score is not None and current_score >= previous_score:
            history.append(dict(round=round_index, method="continue_skipped", score=current_score))
            (output / "recovery_report.json").write_text(json.dumps(history, indent=2))
            break
        previous_score = current_score
        anchor = best
        current_weights = np.array(
            [
                max(
                    row["work_region_occluded_fraction"] / profile.max_work_region_occlusion,
                    row["hand_occluded_by_proximal_fraction"] / profile.mean_hand_proximal_occlusion,
                )
                for row in best_pixel["rows"]
            ]
        )
        center = int(current_weights.argmax())
        temporal = np.exp(-0.5 * ((np.arange(len(times)) - center) / max(12.0, len(times) / 10.0)) ** 2)
        for side in native.SIDES:
            model = anchor["spec"].compile()
            data = mujoco.MjData(model)
            adr = native.arm_indices(model, side)
            dofs = native.arm_dofs(model, side)
            directions = []
            for state in anchor["qpos"]:
                data.qpos[:] = state
                mujoco.mj_forward(model, data)
                _, _, Jp, Jr = native.pose_and_jac(model, data, side, dofs)
                _, _, vectors = np.linalg.svd(np.vstack([Jp, Jr]), full_matrices=True)
                direction = vectors[-1]
                if directions and directions[-1] @ direction < 0:
                    direction = -direction
                directions.append(direction)
            for amplitude in (-0.12, 0.12, -0.35, 0.35, -0.7, 0.7):
                if best_pixel["passed"] or trial_index >= max_trials:
                    break
                desired = anchor["qpos"].copy()
                desired[:, adr] += amplitude * temporal[:, None] * np.asarray(directions)
                folder = output / f"global_trial_{trial_index}"
                candidate = refine(
                    anchor,
                    times,
                    P,
                    R,
                    masks,
                    head,
                    K,
                    shape,
                    baseline,
                    folder,
                    workspace_points=workspace,
                    full_base=True,
                    preferred=desired,
                    enforce_proxy_guards=False,
                    review_profile=profile,
                    max_iterations=6,
                )
                checked = measure(
                    candidate["spec"],
                    candidate["qpos"],
                    times,
                    P,
                    R,
                    masks,
                    baseline,
                    head,
                    K,
                    shape,
                    workspace,
                    profile,
                    model_backend=native,
                )
                row = dict(
                    round=round_index,
                    method="whole_track_elbow_preference_and_static_base",
                    side=side,
                    amplitude=amplitude,
                    physical_passed=checked["record"]["passed"],
                )
                if checked["record"]["passed"]:
                    measured = verify(
                        checked["spec"],
                        checked["qpos"],
                        head,
                        K,
                        shape,
                        points,
                        masks,
                        folder / "projection_verification.json",
                        review_profile=profile,
                        model_backend=native,
                    )
                    row.update(pixel_score=score(measured), measurements=measured["measurements"])
                    if score(measured) < score(best_pixel):
                        best, best_pixel = checked, measured
                history.append(row)
                trial_index += 1
                (output / "recovery_report.json").write_text(json.dumps(history, indent=2))
            if best_pixel["passed"] or trial_index >= max_trials:
                break
    return best, best_pixel

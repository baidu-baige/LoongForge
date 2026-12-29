# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Versioned continuation using native collision detection during search.

Elastic variables exist only in numerical search. Acceptance recomputes the
selected task profile, native limits/speeds/contacts and pixel criteria without slack.
"""

import json
import time
import os
from pathlib import Path
import mujoco
import clarabel
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from steps.retarget.continuity import _log_jacobian
from steps.retarget.joint_pose import angular_eligible
from .parallel import cpu_pool, ordered_results, worker_count
from .base_layout import BaseLayout
from .morphology import get_backend
from .policy import get_profile, validate_inputs


def remap_arms(
    old_scene,
    old_track,
    times,
    output,
    target_positions=None,
    target_rotations=None,
    target_masks=None,
    angular_baseline=None,
    head_poses=None,
    camera_K=None,
    image_shape=None,
    finger_targets=None,
    palm_reference_positions=None,
    palm_reference_rotations=None,
    hand_workspace_points=None,
    trajectory_reference=None,
    optimize_fingers=False,
    finger_target_weight=3.0,
    orientation_body=None,
    fixed_bases=False,
    max_iterations=45,
    fixed_frames=None,
    model_backend=None,
    review_profile="balanced",
    rotation_weight=15.0,
    probe_iterations=None,
    rotation_progress=None,
    **unused,
):
    profile = get_profile(review_profile)
    validate_inputs(old_track, times, target_positions, target_rotations, target_masks)
    model_backend = get_backend(model_backend)
    native = model_backend
    arm_contacts = native.arm_contacts
    angular_metrics = native.angular_metrics
    build = native.build
    standalone = native.standalone
    virtual_model = native.virtual_model
    allowed_contact = native.allowed_contact
    audit_connection = native.audit_connection
    pose_and_jac = native.pose_and_jac
    track = native.track
    opening_and_jac = native.opening_and_jac
    whole_affine = native.whole_affine
    project_seed = native.project_seed
    speed_limits = native.speed_limits
    coupling_error = native.coupling_error
    start = time.monotonic()
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    n = len(times)
    nq = old_scene.nq
    geometric = os.environ.get("EGO2ROBOT_TASK_FRAME_SOLVE") == "geometric"
    measured_view = os.environ.get("EGO2ROBOT_VIEW_PROXY_MODE") == "measured_pixels"
    temporal_weight = float(os.environ.get("EGO2ROBOT_TEMPORAL_WEIGHT", "8"))
    jerk_weight = float(os.environ.get("EGO2ROBOT_JERK_WEIGHT", "0"))
    view_weight = float(os.environ.get("EGO2ROBOT_VIEW_COST_WEIGHT", "25"))
    view_repair = os.environ.get("EGO2ROBOT_VIEW_REPAIR") == "1"
    minimum_iterations = int(os.environ.get("EGO2ROBOT_MIN_SOLVE_ITERATIONS", "0"))
    search_rotation_tolerance = min(
        float(os.environ.get("EGO2ROBOT_SEARCH_ROTATION_TOLERANCE", str(profile.rotation_rad * 0.99))),
        profile.rotation_rad * 0.999,
    )
    assert 0 < search_rotation_tolerance < profile.rotation_rad
    locked = list(fixed_frames or [])
    q = project_seed(old_scene, old_track, times, fixed_rows=locked)
    if model_backend is not None and not optimize_fingers:
        # The caller has already projected jaw commands. Repeated numerical
        # projections must not accumulate drift in these frozen sliders.
        fixed_jaws = native.finger_indices(old_scene)
        q[:, fixed_jaws] = np.asarray(old_track)[:, fixed_jaws]
    d = mujoco.MjData(old_scene)
    d.qpos[:] = q[0]
    mujoco.mj_forward(old_scene, d)
    bases = native.bases(old_scene, q[0])
    mount_layout = BaseLayout.from_head(head_poses)
    mount_rows, mount_room = mount_layout.prepare_mount_bounds(bases)
    vm = virtual_model(bases, wide=True)
    vm.opt.disableflags &= ~(int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) | int(mujoco.mjtDisableBit.mjDSBL_MULTICCD))
    vm.geom_margin[:] = np.maximum(vm.geom_margin, 0.003)
    vd = mujoco.MjData(vm)
    names = [old_scene.joint(i).name for i in range(old_scene.njnt)]
    control = np.array([int(vm.joint(name).qposadr[0]) for name in names])
    base = np.array(
        [int(vm.joint(f"{s}_static_{k}{a}").qposadr[0]) for s in ["left", "right"] for k in ["t", "r"] for a in "xyz"]
    )
    posture_reference = None if trajectory_reference is None else np.asarray(trajectory_reference)
    arm_names = set(native.arm_joint_names())
    jaw_prior = float(os.environ.get("EGO2ROBOT_GRIPPER_APERTURE_PRIOR_WEIGHT", "100" if optimize_fingers else "10000"))
    posture_weights = np.tile([0.5 if name in arm_names else jaw_prior for name in names], n)
    if posture_reference is not None:
        assert posture_reference.shape == (n, nq)
    offset, M, motor_names = whole_affine(old_scene)
    total_motor_count = M.shape[1]
    if not optimize_fingers:
        keep = [i for i, name in enumerate(motor_names) if name in arm_names]
        M = M[:, keep]
        motor_names = [motor_names[i] for i in keep]
        arm_positions = [int(old_scene.joint(name).qposadr[0]) for name in motor_names]
        offset = q.copy()
        offset[:, arm_positions] = 0.0
    mcount = M.shape[1]
    bdim = 0 if fixed_bases else 12
    N = n * mcount + bdim
    T = N + 4
    constant_joints = np.flatnonzero(~np.any(M != 0, axis=1))
    motors = np.linalg.lstsq(M, (q - offset).T, rcond=None)[0].T
    initial = motors.copy()
    x = np.r_[motors.ravel(), np.zeros(bdim)]
    va = vm.jnt_dofadr[
        np.r_[
            [vm.joint(name).id for name in names],
            [vm.joint(f"{s}_static_{k}{a}").id for s in ["left", "right"] for k in ["t", "r"] for a in "xyz"],
        ]
    ]
    local = sparse.block_diag((sparse.csc_matrix(M), sparse.eye(12)), format="csc").toarray()
    vq = np.tile(vm.qpos0, (n, 1))
    jp = np.zeros((3, vm.nv))
    jp2 = np.zeros_like(jp)
    P = np.asarray(target_positions)
    R = np.asarray(target_rotations)
    masks = np.asarray(target_masks, bool)
    view_factory = native.view_constraints
    view = view_factory(head_poses, camera_K, image_shape, P, masks, workspace_points=hand_workspace_points)
    speed = speed_limits(old_scene)
    ranges = native.joint_bounds(old_scene)
    B = sparse.hstack(
        [sparse.kron(sparse.eye(n), sparse.csc_matrix(M)), sparse.csr_matrix((n * nq, bdim))], format="csr"
    )
    D0 = sparse.kron(
        sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)), sparse.eye(nq), format="csr"
    )
    D = D0 @ B
    A0 = sparse.kron(
        sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)),
        sparse.eye(nq),
        format="csr",
    )
    A = A0 @ B
    J0 = sparse.kron(
        sparse.diags(
            [-np.ones(n - 3), 3 * np.ones(n - 3), -3 * np.ones(n - 3), np.ones(n - 3)], [0, 1, 2, 3], shape=(n - 3, n)
        ),
        sparse.eye(nq),
        format="csr",
    )
    Jerk = J0 @ B
    speed_margin = np.full(nq, 1e-6)
    if model_backend is not None and not optimize_fingers:
        speed_margin[fixed_jaws] = 1e-8
    caps = (np.diff(times)[:, None] * speed[None, :] - speed_margin[None, :]).ravel()
    history = []
    best = None
    radius = 0.20

    def expand(v):
        physical = offset + v[: n * mcount].reshape(n, mcount) @ M.T
        vq[:, control] = physical
        vq[:, base] = v[-12:] if bdim else 0
        return vq

    native.configure_search_model(vm, expand(x)[0], out)
    proxy_guards = False  # Actual calibrated pixels decide view acceptance, not the conservative proxy.

    def mapped(J, t, half=False):
        J = np.atleast_2d(J) @ local
        rr, cc = np.nonzero(J)
        vals = J[rr, cc]
        dynamic = cc < mcount
        rows = []
        cols = []
        values = []
        for frame, weight in [(t, 0.5), (t + 1, 0.5)] if half else [(t, 1.0)]:
            rows.extend(rr[dynamic])
            cols.extend(frame * mcount + cc[dynamic])
            values.extend(weight * vals[dynamic])
        if bdim:
            rows.extend(rr[~dynamic])
            cols.extend(n * mcount + cc[~dynamic] - mcount)
            values.extend(vals[~dynamic])
        return sparse.csr_matrix((values, (rows, cols)), shape=(J.shape[0], T))

    def evaluate_block(args):
        v, assemble, midpoints, samples = args
        rows = expand(v)
        maxima = np.zeros(4)
        lin = []
        lh = []
        soc = []
        sh = []
        cones = []
        soft = []
        soft_r = []
        minimum_width = 1.0
        costs = []

        def line(J, h, t, kind, scale, half=False):
            if assemble:
                G = mapped(J, t, half).tolil()
                G[:, N + kind] = -scale
                lin.append(G.tocsr())
                lh.extend(np.atleast_1d(h))

        def ball(err, J, t, tolerance, kind, scale):
            maxima[kind] = max(maxima[kind], (float(np.linalg.norm(err)) - tolerance) / scale)
            if assemble:
                top = sparse.lil_matrix((1, T))
                top[0, N + kind] = -scale
                soc.append(sparse.vstack([top, -mapped(J, t)], format="csr"))
                sh.extend(np.r_[tolerance, err])
                cones.append(4)

        def direction(vector, J, direction, perpendicular, t, scale, minimum):
            along = float(direction @ vector)
            perp = perpendicular @ vector
            tangent = 0.008
            maxima[1] = max(
                maxima[1], (float(np.linalg.norm(perp)) - tangent * along) / scale, (minimum - along) / scale
            )
            if assemble:
                top = (-tangent * mapped(direction @ J, t)).tolil()
                top[0, N + 1] = -scale
                soc.append(sparse.vstack([top.tocsr(), -mapped(perpendicular @ J, t)], format="csr"))
                sh.extend(np.r_[tangent * along, perp])
                cones.append(3)
                line(-direction @ J, along - minimum, t, 1, scale)
                soft.append(3 / scale * mapped(perpendicular @ J, t))
                soft_r.extend(3 / scale * perp)
            costs.append(float((3 / scale * perp) @ (3 / scale * perp)))

        for sample in samples:
            half = bool(sample % 2) if midpoints else False
            t = sample // 2 if midpoints else sample
            vd.qpos[:] = 0.5 * (rows[t] + rows[t + 1]) if half else rows[t]
            mujoco.mj_forward(vm, vd)
            if not half:
                for side, s in enumerate(["left", "right"]):
                    if not masks[t, side]:
                        continue
                    p, r, Jp, Jr = pose_and_jac(vm, vd, s, va, jacobian=assemble)
                    if orientation_body == "palm":
                        bid = vm.body(f"{s}_hand_{s}_hand_C_MC").id
                        r = vd.xmat[bid].reshape(3, 3)
                        mujoco.mj_jacBody(vm, vd, None, jp2, bid)
                        Jr = jp2[:, va].copy()
                    rot = native.rotation_error(R[t, side], r)
                    Jr = native.rotation_jacobian(R[t, side], r, Jr) if assemble else None
                    ball(p - P[t, side], Jp, t, profile.position_m * 0.998, 0, profile.position_m)
                    if geometric and orientation_body is None:
                        pts = []
                        jacs = []
                        for digit in ["thumb", "index", "middle"]:
                            sid = vm.site(f"{s}_hand_{s}_{digit}_tip").id
                            mujoco.mj_jacSite(vm, vd, jp, None, sid)
                            pts.append(vd.site_xpos[sid].copy())
                            jacs.append(jp[:, va].copy())
                        root = vm.body(f"{s}_hand_{s}_hand_C_MC").id
                        mujoco.mj_jacBody(vm, vd, jp, None, root)
                        virtual = 0.7 * pts[1] + 0.3 * pts[2]
                        Jvirtual = 0.7 * jacs[1] + 0.3 * jacs[2]
                        sign = 1 if s == "right" else -1
                        opening = sign * (pts[0] - virtual)
                        Jopening = sign * (jacs[0] - Jvirtual)
                        approach = virtual - vd.xpos[root]
                        Japproach = Jvirtual - jp[:, va]
                        normal = np.cross(opening, approach)
                        Jnormal = np.cross(Jopening.T, approach).T + np.cross(opening, Japproach.T).T
                        target = R[t, side]
                        direction(opening, Jopening, target[:, 1], target[:, [2, 0]].T, t, 0.03, 0.002)
                        direction(normal, Jnormal, target[:, 0], target[:, [2, 1]].T, t, 0.0005, 5e-7)
                        residual = 80 * (p - P[t, side])
                        Jtask = 80 * mapped(Jp, t) if assemble else None
                    else:
                        ball(rot, Jr, t, search_rotation_tolerance, 1, profile.rotation_rad)
                        residual = np.r_[80 * (p - P[t, side]), rotation_weight * rot]
                        Jtask = (
                            sparse.vstack([80 * mapped(Jp, t), rotation_weight * mapped(Jr, t)]) if assemble else None
                        )
                    costs.append(float(residual @ residual))
                    if assemble:
                        soft.append(Jtask)
                        soft_r.extend(residual)
                    if palm_reference_positions is not None:
                        bid = vm.body(f"{s}_hand_{s}_hand_C_MC").id
                        rotp = Rotation.from_matrix(
                            palm_reference_rotations[t, side].T @ vd.xmat[bid].reshape(3, 3)
                        ).as_rotvec()
                        palm_res = np.r_[20 * (vd.xpos[bid] - palm_reference_positions[t, side]), 2 * rotp]
                        costs.append(float(palm_res @ palm_res))
                        if assemble:
                            mujoco.mj_jacBody(vm, vd, jp, jp2, bid)
                            Jrot = _log_jacobian(rotp) @ palm_reference_rotations[t, side].T @ jp2[:, va]
                            soft.append(sparse.vstack([20 * mapped(jp[:, va], t), 2 * mapped(Jrot, t)]))
                            soft_r.extend(palm_res)
                    width, Jw = opening_and_jac(vm, vd, s, va)
                    minimum_width = min(minimum_width, width)
                    if model_backend is None:
                        maxima[0] = max(maxima[0], (0.002 - width) / 0.005)
                        line(-Jw, width - 0.002, t, 0, 0.005)
                    if finger_targets is not None:
                        for digit, target in zip(
                            ["thumb", "index", "middle", "ring", "pinky"], finger_targets[t, side]
                        ):
                            if not np.isfinite(target).all():
                                continue
                            site = vm.site(f"{s}_hand_{s}_{digit}_tip").id
                            tip_res = finger_target_weight * (vd.site_xpos[site] - target)
                            costs.append(float(tip_res @ tip_res))
                            if assemble:
                                mujoco.mj_jacSite(vm, vd, jp, None, site)
                                soft.append(finger_target_weight * mapped(jp[:, va], t))
                                soft_r.extend(tip_res)
                proxy_terms = view.terms(vm, vd, t, va, jacobians=assemble) if proxy_guards or view_weight else []
                for value, J, k, kind in proxy_terms:
                    if measured_view and (kind == "view" or not proxy_guards):
                        excess = max(value - 0.0137, 0.0)
                        costs.append((view_weight * excess) ** 2)
                        if assemble and excess > 0:
                            soft.append(view_weight * mapped(J, t))
                            soft_r.append(view_weight * excess)
                    else:
                        maxima[2] = max(maxima[2], (value - 0.0137) / 0.014)
                        line(J, 0.0137 - value, t, 2, 0.014)
            for c in vd.contact:
                if c.dist >= 0.002 or not allowed_contact(vm, c):
                    continue
                maxima[3] = max(maxima[3], (0.0001 - float(c.dist)) / 0.003)
                if assemble:
                    normal = c.frame[:3]
                    p1 = c.pos - 0.5 * c.dist * normal
                    p2 = c.pos + 0.5 * c.dist * normal
                    mujoco.mj_jac(vm, vd, jp, None, p1, int(vm.geom_bodyid[c.geom1]))
                    mujoco.mj_jac(vm, vd, jp2, None, p2, int(vm.geom_bodyid[c.geom2]))
                    line(-normal @ (jp2 - jp)[:, va], float(c.dist) - 0.0001, t, 3, 0.003, half)

        def packed(blocks):
            return sparse.vstack(blocks, format="csr") if blocks else None

        return maxima, packed(lin), lh, packed(soc), sh, cones, packed(soft), soft_r, minimum_width, costs

    count = worker_count("EGO2ROBOT_ELASTIC_WORKERS", 2, n)

    def evaluate(v, assemble=False, midpoints=False):
        total = 2 * n - 1 if midpoints else n
        tasks = [(v, assemble, midpoints, range(i * total // count, (i + 1) * total // count)) for i in range(count)]
        maximum = np.zeros(4)
        parts = dict(lin=[], lh=[], soc=[], sh=[], cones=[], soft=[], soft_r=[], minimum_width=1.0, soft_cost=0.0)
        for maxima, lin, lh, soc, sh, cones, soft, soft_r, width, costs in ordered_results(
            pool, evaluate_block, tasks, count
        ):
            maximum = np.maximum(maximum, maxima)
            for name, matrix in [("lin", lin), ("soc", soc), ("soft", soft)]:
                if matrix is not None:
                    parts[name].append(matrix)
            parts["lh"].extend(lh)
            parts["sh"].extend(sh)
            parts["cones"].extend(clarabel.SecondOrderConeT(k) for k in cones)
            parts["soft_r"].extend(soft_r)
            parts["minimum_width"] = min(parts["minimum_width"], width)
            for cost in costs:
                parts["soft_cost"] += cost
        parts["soft_r"] = np.asarray(parts["soft_r"])
        return maximum, parts

    last_physical = None

    def physical(v, label):
        nonlocal best, last_physical
        if last_physical is not None and np.array_equal(last_physical[0], v):
            print("ELASTIC_PHYSICAL_REUSED", label, flush=True)
            return last_physical[1]
        rows = expand(v).copy()
        vd.qpos[:] = rows[0]
        mujoco.mj_forward(vm, vd)
        actual_bases = native.bases(vm, rows[0])
        spec = build(base_poses=actual_bases, include_floor=False)
        m = spec.compile()
        qq = rows[:, control].copy()
        flags = int(m.opt.disableflags)
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        try:
            cp, cr = track(m, qq)
            if orientation_body == "palm":
                bodydata = mujoco.MjData(m)
                body_ids = [m.body(f"{s}_hand_{s}_hand_C_MC").id for s in ["left", "right"]]
                rotations = []
                for state in qq:
                    bodydata.qpos[:] = state
                    mujoco.mj_forward(m, bodydata)
                    rotations.append(bodydata.xmat[body_ids].reshape(2, 3, 3).copy())
                cr = np.asarray(rotations)
            pe = float(np.max(np.linalg.norm(cp - P, axis=-1)[masks]))
            re = float(np.max(native.rotation_errors(R, cr)[masks]))
            am = angular_metrics(cr, R, masks)
            angular = angular_eligible(am, angular_baseline) if angular_baseline is not None else None
            layout = view.audit(m, qq)
            connection = audit_connection(m, qq)
        finally:
            m.opt.disableflags = flags
        ratio = float(np.max(abs(np.diff(qq, axis=0) / np.diff(times)[:, None]) / speed))
        limits = float(max(0.0, np.max(ranges[:, 0] - qq), np.max(qq - ranges[:, 1])))
        coupling = coupling_error(m, qq)
        layout_ok = (
            (
                max(layout["camera_keepout_max_violation_m"], layout["workspace_envelope_max_violation_m"]) <= 0.014
                if measured_view
                else layout["proximal_layout_max_violation_m"] <= 0.014
            )
            if proxy_guards
            else True
        )
        candidate = (
            pe <= profile.position_m
            and re <= profile.rotation_rad
            and angular is not False
            and layout_ok
            and ratio <= 1 + 1e-5
            and limits <= 1e-5
            and coupling < 1e-8
        )
        collisions = arm_contacts(m, qq)
        penetration = max(
            (p["penetration_m"] for row in collisions["arm_collisions"] for p in row["pairs"]), default=0.0
        )
        passed = bool(candidate and collisions["arm_collision_samples"] == 0)
        record = dict(
            label=label,
            passed=passed,
            eef_position_max_m=pe,
            eef_rotation_max_rad=re,
            task_tcp_position_max_m=pe,
            task_tcp_rotation_max_rad=re,
            angular_metrics=am,
            original_orientation_angular_gate_passed=angular,
            view_layout=layout,
            speed_to_native_cap_ratio=ratio,
            all_joint_speed_max_rad_s=float(np.max(abs(np.diff(qq, axis=0) / np.diff(times)[:, None]))),
            arm_collision_samples=collisions["arm_collision_samples"],
            coupling_residual_max_rad=coupling,
            seconds=time.monotonic() - start,
            optimized_joint_count=nq,
            independent_motor_count=total_motor_count,
            optimized_motor_count=mcount,
            finger_joints_optimized=bool(optimize_fingers),
            goal_profile="native_morphology_calibrated_common_TCP",
            robot_type=native.name,
            orientation_axes=native.orientation_axes.tolist(),
            elastic_slacks_used_for_acceptance=False,
        )
        record["elastic_workers"] = count
        record["task_frame_search_parameterization"] = (
            "unnormalized geometric directions" if geometric else "rotation log"
        )
        if orientation_body == "palm":
            record.update(
                goal_profile="anatomical_palm_orientation_initialization",
                requires_final_articulated_task_verification=True,
            )
        record["view_search_proxy_policy"] = (
            "soft silhouette proxy; independent calibrated pixel checks required"
            if measured_view
            else "legacy hard silhouette proxy"
        )
        palm_cost = 0.0
        if palm_reference_positions is not None:
            flags = int(m.opt.disableflags)
            m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
            pd = mujoco.MjData(m)
            cost = []
            for t, state in enumerate(qq):
                pd.qpos[:] = state
                mujoco.mj_forward(m, pd)
                for side, s in enumerate(["left", "right"]):
                    if not masks[t, side]:
                        continue
                    bid = m.body(f"{s}_hand_{s}_hand_C_MC").id
                    diff = pd.xpos[bid] - palm_reference_positions[t, side]
                    rotp = Rotation.from_matrix(
                        palm_reference_rotations[t, side].T @ pd.xmat[bid].reshape(3, 3)
                    ).magnitude()
                    cost.append(400 * float(diff @ diff) + 4 * float(rotp**2))
            m.opt.disableflags = flags
            palm_cost = float(np.mean(cost)) if cost else 0.0
        if (
            rotation_progress is not None
            and angular is True
            and pe <= profile.position_m + 0.0005
            and re <= profile.rotation_rad
        ):
            key = (pe, re)
            incumbent = rotation_progress.get("angular_candidate")
            if incumbent is None or key < incumbent[0]:
                rotation_progress["angular_candidate"] = (
                    key,
                    dict(backend=native, spec=spec, model=m, qpos=qq, record=record, bases=actual_bases),
                )
        roughness = float(np.mean((A0 @ qq.ravel()) ** 2))
        jerk_roughness = float(np.mean((J0 @ qq.ravel()) ** 2))
        record.update(
            soft_palm_fit_cost=palm_cost,
            temporal_roughness=roughness,
            jerk_roughness=jerk_roughness,
            temporal_weight=temporal_weight,
            jerk_weight=jerk_weight,
        )
        posture_cost = (
            0.0
            if posture_reference is None
            else float(np.mean(posture_weights * (qq - posture_reference).ravel() ** 2))
        )
        record["posture_reference_cost"] = posture_cost
        visual_cost = (
            (view_weight * max(layout["projected_mesh_proxy_max_violation_m"] - 0.0137, 0)) ** 2 if view_repair else 0.0
        )
        record.update(
            search_rotation_tolerance_rad=search_rotation_tolerance,
            view_search_cost_weight=view_weight,
            view_candidate_ranking_enabled=view_repair,
        )
        applicable_layout = (
            (
                max(layout["camera_keepout_max_violation_m"], layout["workspace_envelope_max_violation_m"])
                if measured_view
                else layout["proximal_layout_max_violation_m"]
            )
            if proxy_guards
            else 0.0
        )
        violation = max(
            pe / profile.position_m,
            re / profile.rotation_rad,
            applicable_layout / 0.014,
            ratio,
            1.0 + penetration / 0.003 if penetration else 0.0,
            1.01 if angular is False else 0.0,
        )
        record.update(
            native_penetration_max_m=penetration,
            search_native_ccd_enabled=True,
            restoration_feasibility_rank=violation,
            conservative_search_proxy_guards_enforced=proxy_guards,
            actual_pixel_and_independent_acceptance_required=True,
            review_profile=profile.name,
            pixel_validation_pending=True,
        )
        rank = (
            not passed,
            palm_cost + temporal_weight * roughness + jerk_weight * jerk_roughness + posture_cost + visual_cost
            if passed
            else violation,
            collisions["arm_collision_samples"],
        )
        result = dict(
            backend=native,
            spec=spec,
            model=m,
            qpos=qq,
            bases=actual_bases,
            record=record,
            connection=connection,
            collisions=collisions,
            goal_positions=P,
            goal_rotations=R,
            target_masks=masks,
        )
        if best is None or rank < best[0]:
            best = (rank, result)
        np.savez_compressed(out / (label + ".npz"), qpos=qq, x=v)
        (out / "latest_record.json").write_text(json.dumps(record, indent=2))
        import xml.etree.ElementTree as ET

        (out / "latest_scene.xml").write_text(ET.tostring(standalone(spec), encoding="unicode"))
        np.savez_compressed(out / "latest_track.npz", qpos=qq, timestamp=times)
        last_physical = (v.copy(), passed)
        print("ELASTIC_PHYSICAL", record, flush=True)
        return passed

    if rotation_progress is None or not rotation_progress:
        physical(x, "initial")
    else:
        x, radius, history, best, last_physical = (
            rotation_progress[k] for k in ("x", "radius", "history", "best", "last_physical")
        )
    slackweights = np.array([4.0, 2.0, 4.0, 4.0])
    diag = np.r_[np.ones(n * mcount) * 0.05, np.tile([0.1, 0.1, 0.1, 0.01, 0.01, 0.01], 2)[:bdim], slackweights * 1e6]
    smooth = sparse.hstack([A, sparse.csr_matrix((A.shape[0], 4))], format="csr")
    jerk = sparse.hstack([Jerk, sparse.csr_matrix((Jerk.shape[0], 4))], format="csr")
    posture_map = sparse.hstack([B, sparse.csr_matrix((B.shape[0], 4))], format="csc")
    posture_hessian = (
        posture_map.T @ sparse.diags(posture_weights) @ posture_map if posture_reference is not None else None
    )
    patience = int(os.environ.get("EGO2ROBOT_ELASTIC_NO_IMPROVEMENT_PATIENCE", 0))
    min_gain = float(os.environ.get("EGO2ROBOT_ELASTIC_MIN_RELATIVE_IMPROVEMENT", 1e-6))
    best_score = rotation_progress.get("best_score") if rotation_progress is not None else None
    no_gain = rotation_progress.get("no_gain", 0) if rotation_progress is not None else 0
    failure_limit = max(0, int(os.environ.get("EGO2ROBOT_ELASTIC_MAX_PHYSICAL_FAILURES", 0)))
    consecutive_failures = rotation_progress.get("consecutive_failures", 0) if rotation_progress is not None else 0
    if rotation_progress is not None and rotation_progress.get("finished"):
        return best[1]
    until = max_iterations if probe_iterations is None else min(probe_iterations, max_iterations)
    stopped = False
    with cpu_pool(evaluate_block, count) as pool:
        for iteration in range(len(history), until):
            mid = True
            maximum, parts = evaluate(x, True, mid)
            merit = float(np.dot(maximum * slackweights, maximum))
            qphysical = offset + x[: n * mcount].reshape(n, mcount) @ M.T
            score = (
                merit * 1e6
                + parts["soft_cost"]
                + temporal_weight * float(np.sum((A0 @ qphysical.ravel()) ** 2))
                + jerk_weight * float(np.sum((J0 @ qphysical.ravel()) ** 2))
            )
            if posture_reference is not None:
                score += float(np.sum(posture_weights * (qphysical - posture_reference).ravel() ** 2))
            velocity = np.diff(qphysical, axis=0).ravel()
            margin = np.full(nq, 1e-8)
            if not optimize_fingers:
                margin[np.setdiff1d(np.arange(nq), arm_positions)] = -1e-7
            # Joints no motor moves (e.g. Robotiq couplers, slope 0) have all-zero
            # limit rows; a value exactly at its bound made every QP infeasible.
            margin[constant_joints] = -1e-7
            lower = (ranges[:, 0][None, :] - qphysical + margin[None, :]).ravel()
            upper = (ranges[:, 1][None, :] - qphysical - margin[None, :]).ravel()
            lin = list(parts["lin"])
            lh = list(parts["lh"])
            Dfull = sparse.hstack([D, sparse.csr_matrix((D.shape[0], 4))])
            Bfull = sparse.hstack([B, sparse.csr_matrix((B.shape[0], 4))])
            lin.extend([Dfull, -Dfull, Bfull, -Bfull])
            lh.extend(np.r_[caps - velocity, caps + velocity, upper, -lower])
            trust = np.r_[
                np.full(n * mcount, radius),
                np.tile([0.025, 0.025, 0.025, 0.10, 0.10, 0.10], 2)[:bdim] * (radius / 0.16),
            ]
            identity = sparse.hstack([sparse.eye(N), sparse.csr_matrix((N, 4))], format="csr")
            nonnegative = sparse.hstack([sparse.csr_matrix((4, N)), -sparse.eye(4)])
            lin.extend([identity, -identity, nonnegative])
            lh.extend(np.r_[trust, trust, np.zeros(4)])
            if bdim:
                base_map = sparse.hstack(
                    [sparse.csr_matrix((bdim, n * mcount)), sparse.eye(bdim), sparse.csr_matrix((bdim, 4))],
                    format="csr",
                )
                base_limits = native.joint_bounds(vm)[
                    [vm.joint(f"{s}_static_{k}{a}").id for s in native.SIDES for k in ["t", "r"] for a in "xyz"]
                ]
                lin.append(sparse.csr_matrix(mount_rows) @ base_map)
                lh.extend(mount_room - mount_rows @ x[-bdim:])
                lin.extend([base_map, -base_map])
                lh.extend(np.r_[base_limits[:, 1] - x[-bdim:], x[-bdim:] - base_limits[:, 0]])
            if locked:
                trust[: n * mcount].reshape(n, mcount)[locked] = 0.0
                start = len(parts["lh"]) + 2 * D.shape[0] + 2 * B.shape[0]
                lh[start : start + 2 * N + 4] = np.r_[trust, trust, np.zeros(4)].tolist()
            H = sparse.diags(diag, format="csc") + temporal_weight * (smooth.T @ smooth) + jerk_weight * (jerk.T @ jerk)
            gradient = np.asarray(
                temporal_weight * smooth.T @ (A0 @ qphysical.ravel()) + jerk_weight * jerk.T @ (J0 @ qphysical.ravel())
            ).ravel()
            if posture_reference is not None:
                H = H + posture_hessian
                gradient += np.asarray(
                    posture_map.T @ (posture_weights * (qphysical - posture_reference).ravel())
                ).ravel()
            if parts["soft"]:
                Js = sparse.vstack(parts["soft"], format="csc")
                H = H + Js.T @ Js
                gradient += np.asarray(Js.T @ parts["soft_r"]).ravel()
            G = sparse.vstack([*lin, *parts["soc"]], format="csc")
            h = np.r_[lh, parts["sh"]]
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            settings.max_iter = 120
            settings.tol_feas = 1e-8
            settings.tol_gap_abs = 1e-7
            solution = clarabel.DefaultSolver(
                sparse.triu(H, format="csc"),
                gradient,
                G,
                h,
                [clarabel.NonnegativeConeT(len(lh)), *parts["cones"]],
                settings,
            ).solve()
            record = dict(
                iteration=iteration, qp=str(solution.status), merit=merit, violations=maximum.tolist(), radius=radius
            )
            candidate_score = score
            if str(solution.status) not in ["Solved", "AlmostSolved"]:
                record["failed_step"] = True
                radius *= 0.5
            else:
                step = np.asarray(solution.x)[:N]
                accepted = False
                for factor in [1.0, 0.5, 0.25, 0.125, 0.0625]:
                    trial = x + factor * step
                    try:
                        values, trial_parts = evaluate(trial, False, mid)
                    except ValueError:
                        continue
                    new = float(np.dot(values * slackweights, values))
                    trialq = offset + trial[: n * mcount].reshape(n, mcount) @ M.T
                    newscore = (
                        new * 1e6
                        + trial_parts["soft_cost"]
                        + temporal_weight * float(np.sum((A0 @ trialq.ravel()) ** 2))
                        + jerk_weight * float(np.sum((J0 @ trialq.ravel()) ** 2))
                    )
                    if posture_reference is not None:
                        newscore += float(np.sum(posture_weights * (trialq - posture_reference).ravel() ** 2))
                    if newscore < score - max(1e-8, score * 1e-6):
                        candidate_score = newscore
                        x = trial
                        record.update(merit_after=new, fraction=factor)
                        accepted = True
                        break
                if not accepted:
                    radius *= 0.5
                elif record["fraction"] == 1:
                    radius = min(0.25, radius * 1.15)
            history.append(record)
            (out / "optimizer.json").write_text(json.dumps(history, indent=2))
            np.savez_compressed(out / "checkpoint.npz", x=x)
            print("ELASTIC_ITER", record, flush=True)
            if iteration % 3 == 2 or radius < 0.0001:
                passed = physical(x, f"iter_{iteration}")
                if passed and iteration + 1 >= minimum_iterations:
                    if rotation_progress is None:
                        return best[1]
                    stopped = True
                    break
                consecutive_failures = 0 if passed else consecutive_failures + 1
                if failure_limit and consecutive_failures >= failure_limit:
                    stopped = True
                    break
            if best_score is None or candidate_score < best_score - max(abs(best_score), 1e-12) * min_gain:
                best_score, no_gain = candidate_score, 0
            elif not record.get("failed_step"):
                no_gain += 1
            if patience > 0 and no_gain >= patience and iteration + 1 >= minimum_iterations:
                print("ELASTIC_NO_IMPROVEMENT", iteration, flush=True)
                stopped = True
                break
            if radius < 1e-5:
                stopped = True
                break
        finished = stopped or until == max_iterations
        if finished:
            physical(x, "end")
        if rotation_progress is not None:
            rotation_progress.update(
                x=x,
                radius=radius,
                history=history,
                best=best,
                last_physical=last_physical,
                finished=finished,
                best_score=best_score,
                no_gain=no_gain,
                consecutive_failures=consecutive_failures,
            )
        return best[1]

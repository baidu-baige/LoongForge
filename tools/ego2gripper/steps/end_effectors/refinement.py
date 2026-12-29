# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Hard conic projection of arm joints and static bases near acceptance.

Small joint corrections use real independent coordinates and preserve every
coupling and the rigid assembly. Selected task
balls, original angular gate, native speeds, contact and pixel checks remain.
"""

import json
from pathlib import Path
import clarabel
import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from .base_layout import BaseLayout
from .morphology import get_backend
from steps.retarget.joint_pose import angular_eligible
import os
from .policy import get_profile


def indices(model, side, model_backend=None):
    return dict(arm_qadr=get_backend(model_backend).arm_indices(model, side))


def refine(
    result,
    times,
    P,
    R,
    masks,
    head,
    K,
    shape,
    baseline,
    output,
    view_weight=0.0,
    workspace_points=None,
    full_base=False,
    preferred=None,
    enforce_proxy_guards=True,
    optimize_jaws=False,
    fixed_bases=False,
    fixed_frames=None,
    check_local_angular=True,
    search_rotation_tolerance=None,
    joint_trust=None,
    review_profile="balanced",
    max_iterations=6,
    model_backend=None,
):
    native = get_backend(model_backend or result.get("backend"))
    pose_and_jac = native.pose_and_jac
    track = native.track
    virtual_model = native.virtual_model
    allowed_contact = native.allowed_contact
    build = native.build
    speed_limits = native.speed_limits
    coupling_error = native.coupling_error
    whole_affine = native.whole_affine
    audit_connection = native.audit_connection
    arm_contacts = native.arm_contacts
    angular_metrics = native.angular_metrics
    ViewConstraints = native.view_constraints
    profile = get_profile(review_profile)
    if search_rotation_tolerance is None:
        search_rotation_tolerance = profile.rotation_rad * 0.995
    search_rotation_tolerance = min(search_rotation_tolerance, profile.rotation_rad * 0.999)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    history = []
    n = len(times)
    q = result["qpos"].copy()
    model = result["model"]
    record = result["record"]
    fixed = set(fixed_frames or [])
    frame_weight = np.ones(n)
    weight_path = os.environ.get("EGO2ROBOT_VIEW_FRAME_WEIGHTS")
    if weight_path:
        frame_weight = np.asarray(json.loads(Path(weight_path).read_text())["weights"], float)
        assert frame_weight.shape == (n,) and np.isfinite(frame_weight).all() and (frame_weight >= 1).all()
    mount_layout = result.get("base_layout") or BaseLayout.from_head(head)
    if record["passed"] and not view_weight and preferred is None:
        return result
    best = result
    best_view = float(record.get("view_layout", {}).get("projected_mesh_proxy_max_violation_m", float("inf")))
    if view_weight:
        best_view = ViewConstraints(head, K, shape, P, masks, workspace_points=workspace_points).audit(model, q)[
            "projected_mesh_proxy_max_violation_m"
        ]
    for iteration in range(max_iterations):
        data = mujoco.MjData(model)
        data.qpos[:] = q[0]
        mujoco.mj_forward(model, data)
        bases = native.bases(model, q[0])
        vm = virtual_model(bases, wide=True)
        vm.opt.disableflags &= ~(int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) | int(mujoco.mjtDisableBit.mjDSBL_MULTICCD))
        vm.geom_margin[:] = np.maximum(vm.geom_margin, 0.003)
        names = [model.joint(i).name for i in range(model.njnt)]
        vq = np.tile(vm.qpos0, (n, 1))
        for i, name in enumerate(names):
            vq[:, int(vm.joint(name).qposadr[0])] = q[:, int(model.jnt_qposadr[i])]
        arm = native.arm_indices(model)
        control = np.arange(model.nq)
        offset, M, motor_names = whole_affine(model, control)
        keep = [j for j, nm in enumerate(motor_names) if optimize_jaws or nm in set(native.arm_joint_names())]
        M = M[:, keep]
        dcount = M.shape[1]
        pcount = model.nq
        base_names = (
            []
            if fixed_bases
            else [
                f"{s}_static_{kind}{a}"
                for s in ["left", "right"]
                for kind in (["t", "r"] if full_base else ["t"])
                for a in "xyz"
            ]
        )
        bdim = len(base_names)
        basis = sparse.block_diag((sparse.csc_matrix(M), sparse.eye(bdim)), format="csr").toarray()
        va_control = np.array([int(vm.joint(model.joint(int(i)).name).dofadr[0]) for i in control])
        va_base = np.array([int(vm.joint(name).dofadr[0]) for name in base_names], dtype=int)
        base_qadr = np.array([int(vm.joint(name).qposadr[0]) for name in base_names], dtype=int)
        va = np.r_[va_control, va_base]
        N = n * dcount + bdim
        d = mujoco.MjData(vm)
        view = ViewConstraints(head, K, shape, P, masks, workspace_points=workspace_points)
        linear = []
        lh = []
        soc = []
        sh = []
        cones = []
        view_J = []
        view_r = []
        linear_meta = []
        soc_meta = []
        context = {}
        jp = np.zeros((3, vm.nv))
        jp2 = np.zeros_like(jp)

        def mapped(J, t, half=False):
            J = np.atleast_2d(J) @ basis
            rr, cc = np.nonzero(J)
            vv = J[rr, cc]
            dyn = cc < dcount
            rows = []
            cols = []
            vals = []
            for frame, weight in [(t, 0.5), (t + 1, 0.5)] if half else [(t, 1.0)]:
                rows.extend(rr[dyn])
                cols.extend(frame * dcount + cc[dyn])
                vals.extend(weight * vv[dyn])
            rows.extend(rr[~dyn])
            cols.extend(n * dcount + cc[~dyn] - dcount)
            vals.extend(vv[~dyn])
            return sparse.csr_matrix((vals, (rows, cols)), shape=(J.shape[0], N))

        def line(J, h, t, half=False):
            linear.append(mapped(J, t, half))
            lh.extend(np.atleast_1d(h))
            linear_meta.extend([dict(context, frame=t, midpoint=half)] * len(np.atleast_1d(h)))

        def ball(error, J, t, radius):
            soc.append(sparse.vstack([sparse.csr_matrix((1, N)), -mapped(J, t)], format="csr"))
            sh.extend(np.r_[radius, error])
            cones.append(clarabel.SecondOrderConeT(4))
            soc_meta.append(dict(frame=t, kind="position" if radius < 0.01 else "rotation", radius=radius))

        native.configure_search_model(vm, vq[0], output)
        for sample in range(2 * n - 1):
            half = bool(sample % 2)
            t = sample // 2
            d.qpos[:] = 0.5 * (vq[t] + vq[t + 1]) if half else vq[t]
            mujoco.mj_forward(vm, d)
            if not half:
                for side, s in enumerate(["left", "right"]):
                    if t in fixed or not masks[t, side]:
                        continue
                    cp, cR, Jp, Jr = pose_and_jac(vm, d, s, va)
                    rot = native.rotation_error(R[t, side], cR)
                    Jr = native.rotation_jacobian(R[t, side], cR, Jr)
                    ball(cp - P[t, side], Jp, t, profile.position_m * 0.998)
                    ball(rot, Jr, t, search_rotation_tolerance)
                proxy_terms = view.terms(vm, d, t, va) if enforce_proxy_guards or view_weight else []
                for value, J, k, kind in proxy_terms:
                    if kind != "view" and enforce_proxy_guards:
                        context = dict(kind=kind, link=k)
                        line(J, 0.01398 - value, t)
                    elif view_weight and value > 0.005:
                        w = view_weight * frame_weight[t]
                        view_J.append(w * mapped(J, t))
                        view_r.append(w * (value - 0.005))
            if t in fixed and (not half or t + 1 in fixed):
                continue
            for c in d.contact:
                if c.dist >= 0.002 or not allowed_contact(vm, c):
                    continue
                normal = c.frame[:3]
                p1 = c.pos - 0.5 * c.dist * normal
                p2 = c.pos + 0.5 * c.dist * normal
                mujoco.mj_jac(vm, d, jp, None, p1, int(vm.geom_bodyid[c.geom1]))
                mujoco.mj_jac(vm, d, jp2, None, p2, int(vm.geom_bodyid[c.geom2]))
                context = dict(
                    kind="contact",
                    bodies=[vm.body(int(vm.geom_bodyid[g])).name for g in [c.geom1, c.geom2]],
                    distance=float(c.dist),
                )
                line(-normal @ (jp2 - jp)[:, va], float(c.dist) - 0.0001, t, half)
        C = sparse.hstack(
            [sparse.kron(sparse.eye(n), sparse.csc_matrix(M)), sparse.csr_matrix((n * pcount, bdim))], format="csr"
        )
        difference = sparse.kron(
            sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)), sparse.eye(pcount), format="csr"
        )
        D = difference @ C
        accel = sparse.kron(
            sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n)),
            sparse.eye(pcount),
            format="csr",
        )
        A = accel @ C
        dt = (np.diff(times)[:, None] * speed_limits(model, control)[None, :] - 1e-8).ravel()
        previous = np.diff(q[:, control], axis=0).ravel()
        linear.extend([D, -D])
        lh.extend(np.r_[dt - previous, dt + previous])
        trust = (0.035 if view_weight else 0.25 if full_base else 0.12) if joint_trust is None else joint_trust
        base_trust = 0.003 if view_weight else 0.04 if full_base else 0.01
        base_caps = np.array(
            [(0.025 if view_weight else 0.10) if "_static_r" in name else base_trust for name in base_names]
        )
        base_caps = np.minimum(base_caps, np.array([max(abs(vm.jnt_range[vm.joint(name).id])) for name in base_names]))
        limits = native.joint_bounds(model, control)
        margin = np.full(pcount, -1e-8)
        margin[arm] = 1e-8
        lower = np.r_[np.maximum(limits[:, 0][None, :] - q[:, control] + margin[None, :], -trust).ravel(), -base_caps]
        upper = np.r_[np.minimum(limits[:, 1][None, :] - q[:, control] - margin[None, :], trust).ravel(), base_caps]
        for frame in fixed:
            lower[frame * pcount : (frame + 1) * pcount] = 0.0
            upper[frame * pcount : (frame + 1) * pcount] = 0.0
        bounds_map = sparse.vstack(
            [C, sparse.hstack([sparse.csr_matrix((bdim, n * dcount)), sparse.eye(bdim)])], format="csr"
        )
        linear.extend([bounds_map, -bounds_map])
        lh.extend(np.r_[upper, -lower])
        if bdim:
            mount_rows, mount_room = mount_layout.translation_bounds(bases, stride=bdim // 2)
            linear.append(sparse.hstack([sparse.csr_matrix((2, n * dcount)), mount_rows]))
            lh.extend(mount_room)
        G = sparse.vstack([*linear, *soc], format="csc")
        h = np.r_[lh, sh]
        allcones = [clarabel.NonnegativeConeT(len(lh)), *cones]
        zero_bad = np.flatnonzero((np.asarray(G[: len(lh)].getnnz(axis=1)).ravel() == 0) & (np.asarray(lh) < 0))
        if len(zero_bad):
            print("CONIC_IMMOVABLE_GUARDS", [(int(i), float(h[i])) for i in zero_bad[:12]], flush=True)
        base_prior = np.array([20.0 if "_static_r" in name else 1000.0 for name in base_names])
        H = sparse.diags(np.r_[np.ones(n * dcount), base_prior], format="csc") + 2 * (A.T @ A)
        gradient = np.asarray(2 * A.T @ (accel @ q[:, control].ravel())).ravel()
        if preferred is not None:
            H = H + 100.0 * (C.T @ C)
            gradient += np.asarray(100.0 * C.T @ (q[:, control] - preferred[:, control]).ravel()).ravel()
        if view_J:
            V = sparse.vstack(view_J, format="csc")
            H = H + V.T @ V
            gradient += np.asarray(V.T @ np.asarray(view_r)).ravel()
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 120
        settings.tol_feas = 1e-9
        settings.tol_gap_abs = 1e-8
        solution = clarabel.DefaultSolver(sparse.triu(H, format="csc"), gradient, G, h, allcones, settings).solve()
        row = dict(
            iteration=iteration, status=str(solution.status), review_profile=profile.name, pixel_validation_pending=True
        )
        history.append(row)
        (output / "optimizer.json").write_text(json.dumps(history, indent=2))
        print("CONIC_FINISH_QP", row, flush=True)
        if str(solution.status) not in ["Solved", "AlmostSolved"]:
            if solution.z is not None:
                dual = np.asarray(solution.z)
                details = []
                guard_rows = len(linear_meta)
                vel_rows = len(dt)
                bounds_rows = len(upper)
                for index in np.argsort(abs(dual[: len(lh)]))[-20:][::-1]:
                    index = int(index)
                    if index < guard_rows:
                        label = linear_meta[index]
                    elif index < guard_rows + 2 * vel_rows:
                        offset = (index - guard_rows) % vel_rows
                        label = dict(kind="speed", frame=offset // pcount, joint=model.joint(offset % pcount).name)
                    elif bdim and index >= len(lh) - 2:
                        label = dict(kind="base_side", side=native.SIDES[index - (len(lh) - 2)])
                    else:
                        offset = (index - guard_rows - 2 * vel_rows) % bounds_rows
                        label = dict(
                            kind="joint_or_trust_bound",
                            coordinate=offset,
                            joint=model.joint(offset % pcount).name if offset < n * pcount else "static_base",
                        )
                    details.append(dict(label=label, dual=float(dual[index]), bound=float(h[index])))
                cone_details = []
                for block, meta in enumerate(soc_meta):
                    cone_details.append(
                        dict(meta, dual_norm=float(np.linalg.norm(dual[len(lh) + 4 * block : len(lh) + 4 * block + 4])))
                    )
                certificate = dict(
                    status=str(solution.status),
                    linearization_only=True,
                    not_a_global_infeasibility_proof=True,
                    static_base_coordinates=bdim,
                    largest_linear_duals=details,
                    largest_task_cone_duals=sorted(cone_details, key=lambda x: x["dual_norm"], reverse=True)[:15],
                )
                (output / f"infeasibility_{iteration}.json").write_text(json.dumps(certificate, indent=2))
                np.savez_compressed(output / f"infeasibility_{iteration}.npz", dual=dual, bounds=h)
            break
        step = np.asarray(solution.x)
        trial_selected = False
        for fraction in [1.0, 0.5, 0.25, 0.125, 0.0625] if view_weight else [1.0]:
            candidate = q.copy()
            candidate[:, control] += fraction * step[: n * dcount].reshape(n, dcount) @ M.T
            newbases = {}
            if fixed_bases:
                newbases = {
                    s: dict(pos=np.asarray(bases[s]["pos"]).tolist(), quat=np.asarray(bases[s]["quat"]).tolist())
                    for s in ["left", "right"]
                }
            elif full_base:
                d.qpos[:] = vq[0]
                d.qpos[base_qadr] = fraction * step[n * dcount :]
                mujoco.mj_forward(vm, d)
                for s in ["left", "right"]:
                    bid = vm.body(native.base_body_name(s)).id
                    newbases[s] = dict(pos=d.xpos[bid].copy().tolist(), quat=d.xquat[bid].copy().tolist())
            else:
                for i, s in enumerate(["left", "right"]):
                    baseR = Rotation.from_quat(np.asarray(bases[s]["quat"])[[1, 2, 3, 0]]).as_matrix()
                    delta_world = baseR @ (fraction * step[n * dcount + 3 * i : n * dcount + 3 * i + 3])
                    newbases[s] = dict(
                        pos=(bases[s]["pos"] + delta_world).tolist(), quat=np.asarray(bases[s]["quat"]).tolist()
                    )

            if fixed:
                candidate[sorted(fixed)] = q[sorted(fixed)]
            if not fixed_bases and not mount_layout.audit_bases(newbases)["passed"]:
                continue
            spec = build(base_poses=newbases, include_floor=False)
            physical = spec.compile()
            flags = int(physical.opt.disableflags)
            physical.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
            cp, cR = track(physical, candidate)
            pe = float(np.max(np.linalg.norm(cp - P, axis=-1)[masks]))
            re = float(np.max(native.rotation_errors(R, cR)[masks]))
            layout = ViewConstraints(head, K, shape, P, masks, workspace_points=workspace_points).audit(
                physical, candidate
            )
            physical.opt.disableflags = flags
            limits_error = float(
                max(
                    0.0,
                    np.max(native.joint_bounds(physical)[:, 0] - candidate),
                    np.max(candidate - native.joint_bounds(physical)[:, 1]),
                )
            )
            speed = float(np.max(abs(np.diff(candidate, axis=0) / np.diff(times)[:, None]) / speed_limits(physical)))
            am = angular_metrics(cR, R, masks)
            angular = angular_eligible(am, baseline)
            proxy_ok = (
                max(layout["camera_keepout_max_violation_m"], layout["workspace_envelope_max_violation_m"]) <= 0.014
            )
            acceptable = (
                pe <= profile.position_m
                and re <= profile.rotation_rad
                and (proxy_ok or not enforce_proxy_guards)
                and limits_error <= 1e-5
                and speed <= 1 + 1e-5
                and (angular is not False or not check_local_angular)
            )
            contacts = arm_contacts(physical, candidate) if acceptable else dict(arm_collision_samples=None)
            passed = bool(acceptable and contacts["arm_collision_samples"] == 0)
            if not view_weight or (passed and layout["projected_mesh_proxy_max_violation_m"] < best_view - 1e-7):
                trial_selected = True
                break
        if not trial_selected:
            row.update(no_feasible_improving_step=True)
            (output / "optimizer.json").write_text(json.dumps(history, indent=2))
            break
        connection = audit_connection(physical, candidate)
        row["fraction"] = fraction
        row.update(
            passed=passed,
            position_max_m=pe,
            rotation_max_rad=re,
            view_max_m=layout["proximal_layout_max_violation_m"],
            native_collision_samples=contacts["arm_collision_samples"],
        )
        (output / "optimizer.json").write_text(json.dumps(history, indent=2))
        np.savez_compressed(output / f"iteration_{iteration}.npz", qpos=candidate, step=step)
        print("CONIC_FINISH_PHYSICAL", row, flush=True)
        record = dict(
            record,
            label="conic_arm_and_static_base_finish",
            passed=passed,
            eef_position_max_m=pe,
            eef_rotation_max_rad=re,
            task_tcp_position_max_m=pe,
            task_tcp_rotation_max_rad=re,
            view_layout=layout,
            angular_metrics=am,
            original_orientation_angular_gate_passed=angular,
            arm_collision_samples=contacts["arm_collision_samples"],
            speed_to_native_cap_ratio=speed,
            conic_finish=True,
            coupling_residual_max_rad=coupling_error(physical, candidate),
            all_joint_speed_max_rad_s=float(np.max(abs(np.diff(candidate, axis=0) / np.diff(times)[:, None]))),
            optimized_final_coordinates_per_frame=dcount,
            physical_coordinate_count=pcount,
            rigid_mount_unchanged=True,
            static_base_search_coordinates=bdim,
            conservative_search_proxy_guards_enforced=enforce_proxy_guards,
            actual_pixel_and_independent_acceptance_required=True,
        )
        result = dict(
            result,
            backend=native,
            spec=spec,
            model=physical,
            qpos=candidate,
            bases=newbases,
            record=record,
            connection=connection,
            collisions=contacts,
        )
        if passed and layout["projected_mesh_proxy_max_violation_m"] < best_view:
            best = result
            best_view = layout["projected_mesh_proxy_max_violation_m"]
        q = candidate
        model = physical
        if passed and not view_weight:
            break
    return best if view_weight else result

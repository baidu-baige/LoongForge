# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Failure recovery by optimizing one fixed mounting pose and the whole track.

Virtual mounting joints exist only during optimization. Every candidate is
rebuilt as the ordinary physical robot and measured with the existing gates.
This module has no dataset paths, episode IDs, or saved-success lookups.
"""

import json
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np
from scipy import sparse

from ..robot_registry import resolve_prefixed_ee_ref
from .bounded_step import bounded_step
from .continuity import ContinuousProblem, ContinuityConfig
from .position_guard import PositionGuard
from .posture import TrajectoryProblem
from .rendering import build_dual_model, name_to_dof
from .shared_base import build_pose_model, pose_parameter_addresses, shared_parameter_map


def recover_fixed_mount(
    model,
    initial,
    qadr,
    refs,
    p,
    R,
    masks,
    fps,
    spec,
    positions,
    quaternions,
    config=None,
    report_path=None,
    max_iterations=40,
    resume_checkpoint=None,
):
    """Return (selected_or_None, diagnostics), without relaxing acceptance.

    Only an invalid Panda seed enters this recovery. Successful inputs return
    immediately. Translation is bounded to .3 m per local coordinate, rotation
    to pi/3 per temporary local hinge. These are search bounds, not new physical
    degrees of freedom. Targets and all non-arm joints remain unchanged.
    """
    from .joint_pose import pose_metrics, eligible, score, jaw_rotation

    started = time.monotonic()
    report = dict(
        status="preparing",
        accepted=False,
        phases=[],
        candidates=[],
        method="gauss_newton_with_linear_speed_constraints",
        seed_policy="incoming_failed_seed_only",
        targets_unchanged=True,
        non_arm_joints_unchanged=True,
        mount_constant_across_all_frames=True,
        mounting_parameters=12,
        translation_bound_local_m=0.3,
        rotation_bound_per_local_axis_rad=float(np.pi / 3),
        mujoco_version=mujoco.__version__,
        visual_acceptance="unreviewed",
        posthoc_speed_projection=False,
        max_iterations_per_phase=max_iterations,
    )
    best = None

    def persist():
        report["seconds"] = time.monotonic() - started
        if report_path is not None:
            path = Path(report_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
            temporary.replace(path)

    try:
        cfg = config or ContinuityConfig()
        cfg.validate(fps)
        track = np.array(initial, copy=True)
        qadr = np.asarray(qadr, dtype=int)
        n = len(track)
        if spec.name != "panda" or spec.gripper_mode != "symmetric":
            raise ValueError("Fixed-mount recovery is currently validated for Panda only")
        if n < 3 or track.shape != (n, model.nq) or not np.isfinite(track).all():
            raise ValueError("A finite full track of at least three frames is required")
        if not isinstance(max_iterations, int) or not 1 <= max_iterations <= 64:
            raise ValueError("Recovery supports 1..64 iterations per phase")
        if np.shape(positions) != (2, 3) or np.shape(quaternions) != (2, 4):
            raise ValueError("Two fixed mount positions and quaternions required")
        if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
            raise ValueError("Finite mounting poses required")
        fovy = float(model.cam_fovy[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ego")])
        physical = build_dual_model(*(positions[0], quaternions[0], positions[1], quaternions[1], fovy, spec))
        expected_qadr = np.r_[
            name_to_dof(physical, spec.arm_joints, "left_")[1], name_to_dof(physical, spec.arm_joints, "right_")[1]
        ]
        if not np.array_equal(qadr, expected_qadr) or len(qadr) != 14:
            raise ValueError("The ordered physical Panda arm joints are required")
        physical.geom_margin[:] = np.maximum(model.geom_margin, cfg.clearance)
        physical_refs = [resolve_prefixed_ee_ref(physical, spec, s) for s in ("left_", "right_")]
        baseline_problem = ContinuousProblem(physical, qadr, physical_refs, p, R, masks, fps, cfg)
        before, _, _ = baseline_problem.measure(track)
        before.update(pose_metrics(baseline_problem, track, R, spec))
        report["before"] = before
        if before["accepted"]:
            report.update(status="skipped_valid_seed", reason="failure_only")
            persist()
            return None, report

        virtual = build_pose_model(positions, quaternions, spec)
        # Optimizer-only broad/narrow phase uses the alternativeLIBCCD path.
        # Physical candidates above/below are separately rebuilt with native
        # defaultcollision flags and the frozen independent acceptance.
        virtual.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) | int(
            mujoco.mjtDisableBit.mjDSBL_MULTICCD
        )
        report["optimization_only_collision_backend"] = "LIBCCD; physicalvalidation uses defaultnativeflags"
        arms = np.r_[
            name_to_dof(virtual, spec.arm_joints, "left_")[1], name_to_dof(virtual, spec.arm_joints, "right_")[1]
        ]
        bases = pose_parameter_addresses(virtual)
        qa = np.r_[arms, bases]
        virtual_refs = [resolve_prefixed_ee_ref(virtual, spec, s) for s in ("left_", "right_")]
        initial_virtual = np.tile(virtual.qpos0, (n, 1))
        regular = []
        for j in range(physical.njnt):
            name = mujoco.mj_id2name(physical, mujoco.mjtObj.mjOBJ_JOINT, j)
            vj = mujoco.mj_name2id(virtual, mujoco.mjtObj.mjOBJ_JOINT, name)
            if vj < 0:
                raise ValueError("Virtual model is missing physical joint " + name)
            old, new = int(physical.jnt_qposadr[j]), int(virtual.jnt_qposadr[vj])
            initial_virtual[:, new] = track[:, old]
            regular.append((old, new))
        matrix = shared_parameter_map(n, len(arms), 12)
        x = np.r_[initial_virtual[:, arms].ravel(), np.zeros(12)]
        if resume_checkpoint is not None:
            saved = np.load(resume_checkpoint)
            key = "x" if "x" in saved else "optimizer_vector"
            assert saved[key].shape == x.shape
            x = saved[key].copy()
            report["resumed_from"] = str(resume_checkpoint)
            report["resume_sha256"] = __import__("hashlib").sha256(Path(resume_checkpoint).read_bytes()).hexdigest()
        difference = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr")
        D = sparse.hstack(
            [sparse.kron(difference, sparse.eye(len(arms))), sparse.csr_matrix(((n - 1) * len(arms), 12))], format="csr"
        )
        non_arm = np.setdiff1d(np.arange(physical.nq), qadr)
        report["status"] = "optimizing"
        persist()

        def candidate(vector, label):
            nonlocal best
            expanded = initial_virtual.copy()
            expanded[:, qa] = (matrix @ vector).reshape(n, len(qa))
            np.testing.assert_allclose(expanded[:, bases], np.tile(vector[-12:], (n, 1)), atol=1e-12)
            data = mujoco.MjData(virtual)
            data.qpos[:] = expanded[0]
            mujoco.mj_forward(virtual, data)
            mounts = [mujoco.mj_name2id(virtual, mujoco.mjtObj.mjOBJ_BODY, s + "_mount") for s in ("left", "right")]
            pos, quat = data.xpos[mounts].copy(), data.xquat[mounts].copy()
            actual = build_dual_model(pos[0], quat[0], pos[1], quat[1], fovy, spec)
            actual.geom_margin[:] = np.maximum(model.geom_margin, cfg.clearance)
            q = track.copy()
            for old, new in regular:
                q[:, old] = expanded[:, new]
            np.testing.assert_array_equal(q[:, non_arm], track[:, non_arm])
            check_refs = [resolve_prefixed_ee_ref(actual, spec, s) for s in ("left_", "right_")]
            check = ContinuousProblem(actual, qadr, check_refs, p, R, masks, fps, cfg)
            metrics, _, _ = check.measure(q)
            metrics.update(pose_metrics(check, q, R, spec))
            metrics.update(
                eligible=bool(eligible(metrics, before)),
                flips=[False, False],
                recovery_method="continuous_fixed_mount_whole_track",
            )
            # Physical export must represent the same FK as the virtual model.
            for t in (0, n // 2, n - 1):
                data.qpos[:] = expanded[t]
                mujoco.mj_forward(virtual, data)
                check.data.qpos[:] = q[t]
                mujoco.mj_forward(actual, check.data)
                for (kind, vi), (_, pi) in zip(virtual_refs, check_refs):
                    vp, pp = (data.site_xpos, check.data.site_xpos) if kind == "site" else (data.xpos, check.data.xpos)
                    vr, pr = (data.site_xmat, check.data.site_xmat) if kind == "site" else (data.xmat, check.data.xmat)
                    np.testing.assert_allclose(vp[vi], pp[pi], atol=3e-6, rtol=0)
                    np.testing.assert_allclose(vr[vi], pr[pi], atol=3e-6, rtol=0)
            rank = [score(metrics), metrics["acceleration_rms_rad_s2"]]
            report["candidates"].append(
                dict(label=label, metrics=metrics, base_parameters=vector[-12:].reshape(2, 6).tolist())
            )
            if report_path is not None:
                np.savez_compressed(
                    Path(report_path).parent / (label + ".npz"),
                    qpos=q,
                    positions=pos,
                    quaternions=quat,
                    optimizer_vector=vector,
                )
            if metrics["eligible"] and (best is None or rank < report["selected_rank"]):
                best = dict(
                    model=actual,
                    qpos=q,
                    p=np.array(p, copy=True),
                    R=np.array(R, copy=True),
                    positions=pos,
                    quaternions=quat,
                    report=metrics,
                    mounting_variables=vector[-12:].copy(),
                )
                report.update(accepted=True, selected=label, selected_rank=rank, after=metrics)
            persist()
            print(
                "fixed-mount candidate",
                label,
                "eligible=",
                metrics["eligible"],
                "position_mm=",
                metrics["position_max_m"] * 1000,
                flush=True,
            )

        candidate(x, "initial")
        margins = np.maximum(virtual.geom_margin, cfg.clearance)
        for phase, midpoint in enumerate((True, True), 1):
            start = x.copy()
            initial_virtual[:, qa] = (matrix @ x).reshape(n, len(qa))
            virtual.geom_margin[:] = 0.0
            problem = TrajectoryProblem(
                virtual,
                initial_virtual,
                qa,
                virtual_refs,
                p,
                R,
                masks,
                fps,
                orientation_weight=2.0,
                config=cfg,
                allow_slides=True,
                midpoint_collisions=midpoint,
                frame_guard_factory=lambda problem: PositionGuard(
                    problem, tolerance=cfg.position_tolerance * 0.94, weight=8000.0
                ),
                angular_guard=dict(targets=R, tcp=[jaw_rotation(spec, s) for s in range(2)], baseline=before),
            )
            problem.angular_guard.weight = 10000.0
            problem.problem.collision_residual_clearance = 0.0
            problem.problem.stable_box_clearance = True
            problem.problem.box_pair_clearance = (
                {
                    pair: max(cfg.clearance, float(margins[pair[0]] + margins[pair[1]]))
                    for pair in problem.problem.box_pairs
                }
                if midpoint
                else {}
            )
            # Only use distance constraints for pairs MuJoCo actually admits
            # into its contact graph. Parent/child and welded-body overlaps
            # are intentionally excluded by the model and cannot be separated.
            # Broadphase contacts with a larger search-only margin identify
            # possible self pairs while preserving the physical mask/excludes.
            admitted = set()
            probe = mujoco.MjData(virtual)
            virtual.geom_margin[:] = 0.02
            expanded = initial_virtual.copy()
            expanded[:, qa] = (matrix @ x).reshape(n, len(qa))
            for row in expanded:
                probe.qpos[:] = row
                mujoco.mj_forward(virtual, probe)
                admitted.update(tuple(sorted((int(c.geom1), int(c.geom2)))) for c in probe.contact)
            virtual.geom_margin[:] = 0.0
            report.setdefault("admitted_contact_pair_counts", []).append(len(admitted))
            problem.problem.distance_pair_clearance = (
                {
                    pair: max(cfg.clearance, float(margins[pair[0]] + margins[pair[1]]))
                    for pair in problem.problem.pairs
                    if pair in admitted
                    if pair not in problem.problem.box_pairs
                }
                if midpoint
                else {}
            )
            lower = np.r_[np.tile(problem.problem.lower[: len(arms)], n), problem.problem.lower[-12:]]
            upper = np.r_[np.tile(problem.problem.upper[: len(arms)], n), problem.problem.upper[-12:]]
            prior = np.tile([0.5, 0.5, 0.5, 0.1, 0.1, 0.1], 2)
            prior_jac = sparse.csr_matrix((prior, (np.arange(12), np.arange(len(x) - 12, len(x)))), shape=(12, len(x)))

            def evaluate(vector):
                residual, jac = problem.evaluate(matrix @ vector)
                return np.r_[residual, prior * vector[-12:]], sparse.vstack([jac @ matrix, prior_jac], format="csr")

            def filter_violation(residual):
                rows = residual[: n * len(problem.keep)].reshape(n, len(problem.keep))
                xyz = rows[:, :12].reshape(n, 2, 6)[:, :, :3] / 300.0
                position = np.linalg.norm(xyz, axis=-1)[masks]
                # Raw angular metrics include satisfied rows too.
                angular = problem.angular_guard.linear_residual / problem.angular_guard.weight
                pos = np.maximum(position - cfg.position_tolerance * 0.94, 0.0) / 0.005
                rot = np.maximum(angular, 0.0) / 0.01
                return float(pos @ pos + rot @ rot), float(max(np.max(pos), np.max(rot)))

            info = dict(phase=phase, midpoint_collisions=midpoint, iterations=[])
            report["phases"].append(info)
            trust_radius = 0.1
            trust_damping = 10.0
            for iteration in range(max_iterations):
                residual, jac = evaluate(x)
                cost = float(residual @ residual) / 2.0
                filter_before = filter_violation(residual)
                caps = np.r_[
                    np.full(n * len(arms), trust_radius),
                    np.tile([0.02, 0.02, 0.02, 0.04, 0.04, 0.04], 2) * (trust_radius / 0.1),
                ]
                # Active radial position and aggregate angular constraints are
                # enforced in the SEARCH QP, rather than traded against each
                # other by large penalty weights. Frozen nonlinear validation
                # still decides acceptance on every original frame.
                pos_indices = np.array(
                    [
                        t * len(problem.keep) + side * 6 + dim
                        for t in range(n)
                        for side in range(2)
                        if masks[t, side]
                        for dim in range(3)
                    ]
                )
                Jxyz = jac[pos_indices] / 300.0
                ep = residual[pos_indices] / 300.0
                error = ep.reshape(-1, 3)
                norm = np.linalg.norm(error, axis=1)
                normals = error / np.maximum(norm[:, None], 1e-12)
                W = sparse.csr_matrix(
                    (normals.ravel(), (np.repeat(np.arange(len(norm)), 3), np.arange(len(ep)))),
                    shape=(len(norm), len(ep)),
                )
                Gp = W @ Jxyz
                limit = cfg.position_tolerance * 0.94
                # Restore a fraction of each violation per SQP, allowing small
                # trust-region steps near singularities instead of demanding
                # complete nonlinear feasibility in one affine approximation.
                p_upper = np.where(norm > limit, -0.2 * (norm - limit), limit - norm)
                Ga = problem.angular_guard.linear_jacobian @ matrix / problem.angular_guard.weight
                ea = problem.angular_guard.linear_residual / problem.angular_guard.weight
                a_upper = np.where(ea > 0, -0.2 * ea, -ea)
                linear_guard = (
                    sparse.vstack([Gp, Ga], format="csc"),
                    np.full(len(norm) + 7, -np.inf),
                    np.r_[p_upper, a_upper],
                )
                step, diagnostic = bounded_step(
                    jac,
                    residual,
                    x,
                    lower,
                    upper,
                    D,
                    cfg.max_velocity / fps - 1e-5,
                    caps,
                    damping=trust_damping,
                    linear_guard=linear_guard,
                )
                if step is None:
                    diagnostic["hard_guard_attempt_failed"] = True
                    fallback, fd = bounded_step(
                        jac, residual, x, lower, upper, D, cfg.max_velocity / fps - 1e-5, caps, damping=trust_damping
                    )
                    fd["hard_guard_failure"] = diagnostic
                    step, diagnostic = fallback, fd
                row = dict(
                    iteration=iteration,
                    cost_before=cost,
                    quadratic_program=diagnostic,
                    trust_radius=trust_radius,
                    trust_damping=trust_damping,
                )
                info["iterations"].append(row)
                persist()
                if step is None:
                    trust_radius = max(trust_radius * 0.5, 1e-5)
                    trust_damping *= 10.0
                    if trust_damping <= 1e9:
                        continue
                    info["stop_reason"] = "quadratic_subproblem_failed"
                    break
                if iteration == 0:
                    diagnostic_rows = []
                    for fraction in [1e-3, 1e-4, 1e-5, 1e-6]:
                        rp, _ = evaluate(x + fraction * step)
                        vp = filter_violation(rp)
                        rm, _ = evaluate(x - fraction * step)
                        vm = filter_violation(rm)
                        diagnostic_rows.append(
                            dict(
                                fraction=fraction,
                                analytic_cost_slope=float(residual @ (jac @ step)),
                                numeric_cost_slope=float((rp @ rp - rm @ rm) / (4 * fraction)),
                                plus_violation=vp,
                                minus_violation=vm,
                                analytic_guard=(linear_guard[0] @ step).tolist(),
                            )
                        )
                    report["directional_diagnostics"] = diagnostic_rows
                    persist()
                accepted_step = False
                for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.00390625, 0.0009765625):
                    trial = x + fraction * step
                    if (
                        np.any(trial < lower - 1e-8)
                        or np.any(trial > upper + 1e-8)
                        or np.max(abs(D @ trial)) > cfg.max_velocity / fps + 1e-8
                    ):
                        continue
                    rr, _ = evaluate(trial)
                    new_cost = float(rr @ rr) / 2.0
                    filter_after = filter_violation(rr)
                    row.setdefault("line_search", []).append(
                        dict(fraction=fraction, cost=new_cost, violation=filter_after)
                    )
                    filter_improved = filter_before[0] > 1e-8 and filter_after[0] < filter_before[0] * (1 - 1e-4)
                    protected_descent = filter_before[0] <= 1e-8 and filter_after[0] <= 1e-8 and new_cost < cost - 1e-8
                    if protected_descent or filter_improved:
                        x = trial
                        row.update(
                            fraction=fraction,
                            cost_after=new_cost,
                            max_velocity_rad_s=float(np.max(abs(D @ trial)) * fps),
                            filter_before=filter_before,
                            filter_after=filter_after,
                            filter_accepted=filter_improved,
                        )
                        accepted_step = True
                        break
                persist()
                print(
                    "fixed-mount phase", phase, "iteration", iteration, "cost", row.get("cost_after", cost), flush=True
                )
                if report_path is not None:
                    np.savez_compressed(
                        Path(report_path).parent / "optimizer_checkpoint.npz",
                        x=x,
                        phase=phase,
                        initial_virtual=initial_virtual,
                        qa=qa,
                    )
                if not accepted_step:
                    trust_radius *= 0.25
                    trust_damping *= 10.0
                    if trust_radius >= 1e-5:
                        continue
                    info["stop_reason"] = "no_cost_decreasing_feasible_step"
                    break
                if row["fraction"] <= 0.125:
                    trust_radius = max(trust_radius * 0.35, 1e-5)
                    trust_damping = min(trust_damping * 3.0, 1e8)
                elif row["fraction"] >= 0.5:
                    trust_radius = min(trust_radius * 1.4, 0.1)
                    trust_damping = max(trust_damping * 0.7, 10.0)
                if iteration % 8 == 7:
                    candidate(x, f"phase_{phase}_iter_{iteration}")
                    if best is not None:
                        break
            for fraction in (1.0, 0.5, 0.25, 0.125):
                candidate(start + fraction * (x - start), f"phase_{phase}_fraction_{fraction}")
            if midpoint and best is None:
                for fraction in np.linspace(0, 1, 33):
                    if fraction not in (1.0, 0.5, 0.25, 0.125):
                        candidate(start + fraction * (x - start), f"phase_2_dense_{fraction}")
            if best is not None:
                break
        report["status"] = "completed" if best is not None else "no_accepted_candidate"
    except Exception:
        # Fail closed. The caller may still try its existing alternate branches.
        report.update(status="error", accepted=False, error=traceback.format_exc())
        best = None
    persist()
    return best, report

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline bounded finger smoothing, with independent FK displacement gates."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import osqp
from scipy import sparse


def motion(x, t):
    dt = np.diff(t)[:, None]
    v = np.diff(x, axis=0) / dt
    a = np.diff(v, axis=0) / (0.5 * (dt[1:] + dt[:-1]))
    j = np.diff(a, axis=0) / dt[1:-1]
    return dict(
        speed_max_rad_s=float(abs(v).max()),
        acceleration_rms_rad_s2=float(np.sqrt(np.mean(a * a))),
        acceleration_max_rad_s2=float(abs(a).max()),
        jerk_rms_rad_s3=float(np.sqrt(np.mean(j * j))),
    )


def constrained_smooth(model, q, t):
    """Sequential-convex whole-track smoothing with Cartesian tip bounds."""
    from scipy.sparse import block_diag

    result = q.copy()
    data = mujoco.MjData(model)
    n = len(q)
    dt = np.diff(t)
    D = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc")
    D2 = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n), format="csc")
    traces = []
    all_ids = []
    all_tips = []
    for side in ["left", "right"]:
        ids = np.array(
            [int(model.jnt_qposadr[j]) for j in range(model.njnt) if model.joint(j).name.startswith(side + "_hand_")]
        )
        joints = np.array([np.flatnonzero(model.jnt_qposadr == a)[0] for a in ids])
        dofs = model.jnt_dofadr[joints]
        lo, hi = model.jnt_range[joints].T
        k = len(ids)
        assert k == 22
        tips = [model.site(f"{side}_hand_{side}_{d}_tip").id for d in ["thumb", "index", "middle", "ring", "pinky"]]
        raw = q[:, ids]
        current = raw.copy()
        goals = []
        for row in q:
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            goals.append(data.site_xpos[tips].copy())
        goals = np.asarray(goals)
        identity = sparse.eye(n * k, format="csc")
        V = sparse.kron(D, sparse.eye(k), format="csc")
        Acc = sparse.kron(D2, sparse.eye(k), format="csc")
        Q = 0.005 * identity + 32 * (Acc.T @ Acc) + 0.02 * (V.T @ V)
        trace = []
        for iteration in range(12):
            blocks = []
            offset = []
            jp = np.zeros((3, model.nv))
            for i, row in enumerate(result):
                data.qpos[:] = row
                data.qpos[ids] = current[i]
                mujoco.mj_forward(model, data)
                J = []
                for tip in tips:
                    mujoco.mj_jacSite(model, data, jp, None, tip)
                    J.append(jp[:, dofs].copy())
                blocks.append(sparse.csc_matrix(np.vstack(J)))
                offset.extend((goals[i] - data.site_xpos[tips]).ravel())
            J = block_diag(blocks, format="csc")
            x = current.ravel()
            v = V @ x
            A = sparse.vstack([identity, V, J], format="csc")
            lower = np.r_[
                np.maximum.reduce([np.tile(lo + 1e-6, n) - x, raw.ravel() - 0.18 - x, np.full(n * k, -0.06)]),
                np.repeat(-3 * dt + 1e-7, k) - v,
                np.asarray(offset) - 0.0008,
            ]
            upper = np.r_[
                np.minimum.reduce([np.tile(hi - 1e-6, n) - x, raw.ravel() + 0.18 - x, np.full(n * k, 0.06)]),
                np.repeat(3 * dt - 1e-7, k) - v,
                np.asarray(offset) + 0.0008,
            ]
            import clarabel

            # Exact same step QP, sparse interior-point backend. Keep the
            # previous OSQP version immutable and final nonlinear gates intact.
            equal = abs(upper - lower) < 1e-12
            B = sparse.vstack([A[equal], A[~equal], -A[~equal]], format="csc")
            b = np.r_[upper[equal], upper[~equal], -lower[~equal]]
            scale = 1 / np.maximum(np.asarray(abs(B).max(axis=1).toarray()).ravel(), 1e-9)
            B = sparse.csc_matrix(sparse.diags(scale) @ B)
            b *= scale
            settings = clarabel.DefaultSettings()
            settings.verbose = False
            settings.max_iter = 100
            settings.tol_gap_abs = 1e-8
            settings.tol_gap_rel = 1e-8
            settings.tol_feas = 1e-9
            answer = clarabel.DefaultSolver(
                sparse.triu(Q, format="csc"),
                np.asarray(Q @ x - 0.005 * raw.ravel()),
                B,
                b,
                [clarabel.ZeroConeT(int(equal.sum())), clarabel.NonnegativeConeT(int(2 * (~equal).sum()))],
                settings,
            ).solve()
            status = str(answer.status)
            if answer.x is None or status not in ["Solved", "AlmostSolved"]:
                trace.append(dict(iteration=iteration, error=status))
                break
            step = np.asarray(answer.x)
            violation = max(float(np.max(lower - A @ step)), float(np.max(A @ step - upper)), 0.0)
            if violation > 1e-7:
                raise RuntimeError("Smoothing step linear violation " + str(violation))
            candidate = current + step.reshape(n, k)
            shifts = []
            for i, row in enumerate(result):
                data.qpos[:] = row
                data.qpos[ids] = candidate[i]
                mujoco.mj_forward(model, data)
                shifts.extend(np.linalg.norm(data.site_xpos[tips] - goals[i], axis=1))
            trace.append(
                dict(
                    iteration=iteration,
                    max_shift=float(max(shifts)),
                    mean_shift=float(np.mean(shifts)),
                    acceleration=motion(candidate, t)["acceleration_rms_rad_s2"],
                    qp_status=status,
                    linear_violation=violation,
                )
            )
            print("FINGER_SQP_CLARABEL", side, trace[-1], flush=True)
            current = candidate
            if np.max(abs(step)) < 1e-4:
                break
        result[:, ids] = current
        all_ids.extend(ids)
        all_tips.extend(tips)
        traces.append(dict(side=side, iterations=trace))

    def positions(track):
        values = []
        for row in track:
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            values.append(data.site_xpos[all_tips].copy())
        return np.asarray(values)

    shifts = np.linalg.norm(positions(result) - positions(q), axis=-1)
    ids = np.asarray(all_ids)
    base = motion(q[:, ids], t)
    after = motion(result[:, ids], t)
    report = dict(
        method="whole_track_QP_with_linearized_fingertip_constraints",
        before=base,
        after=dict(
            motion=after, fingertip_shift_max_m=float(shifts.max()), fingertip_shift_mean_m=float(shifts.mean())
        ),
        traces=traces,
        original_joint_limit_violation_max_rad=max(
            0.0,
            max(float(model.jnt_range[j, 0] - result[:, int(model.jnt_qposadr[j])].min()) for j in range(model.njnt)),
            max(float(result[:, int(model.jnt_qposadr[j])].max() - model.jnt_range[j, 1]) for j in range(model.njnt)),
        ),
        arm_joint_coordinates_unchanged=True,
        source_times_unchanged=True,
    )
    report["passed"] = bool(
        shifts.max() <= 0.005
        and shifts.mean() <= 0.0015
        and after["speed_max_rad_s"] <= 3.0 + 1e-5
        and after["acceleration_rms_rad_s2"] <= base["acceleration_rms_rad_s2"] * 0.65
        and report["original_joint_limit_violation_max_rad"] <= 1e-5
    )
    if not report["passed"]:
        raise RuntimeError("Cartesian-constrained smoothing failed independent gates: " + json.dumps(report))
    return result, report


def smooth(model, q, t, radius=0.025):
    names = [model.joint(j).name for j in range(model.njnt)]
    ids = np.array([int(model.jnt_qposadr[j]) for j, name in enumerate(names) if "_hand_" in name])
    joints = np.array([np.flatnonzero(model.jnt_qposadr == a)[0] for a in ids])
    assert len(ids) == 44
    lo, hi = model.jnt_range[joints].T
    raw = q[:, ids]
    n, k = raw.shape
    D = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc")
    A = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n), format="csc")
    d = np.diff(t)
    acc_dt = (0.5 * (d[1:] + d[:-1])) ** 2
    C = sparse.vstack([sparse.eye(n), D, A], format="csc")
    data = mujoco.MjData(model)
    tips = [
        model.site(f"{side}_hand_{side}_{digit}_tip").id
        for side in ["left", "right"]
        for digit in ["thumb", "index", "middle", "ring", "pinky"]
    ]

    def fk(track):
        result = []
        for row in track:
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            result.append(data.site_xpos[tips].copy())
        return np.asarray(result)

    before = fk(q)
    baseline = motion(raw, t)
    attempts = []
    selected = None
    for weight in [0.02, 0.1, 0.5, 2.0, 8.0, 32.0]:
        out = raw.copy()
        P = sparse.eye(n) + weight * (A.T @ A) + 0.05 * (D.T @ D)
        for col in range(k):
            lower = np.r_[np.maximum(lo[col] + 1e-6, raw[:, col] - radius), -3.0 * d + 1e-7, np.full(n - 2, -np.inf)]
            upper = np.r_[np.minimum(hi[col] - 1e-6, raw[:, col] + radius), 3.0 * d - 1e-7, np.full(n - 2, np.inf)]
            solver = osqp.OSQP()
            solver.setup(
                P=sparse.triu(P, format="csc"),
                q=-raw[:, col],
                A=C,
                l=lower,
                u=upper,
                eps_abs=1e-8,
                eps_rel=1e-8,
                max_iter=20000,
                polishing=False,
                verbose=False,
            )
            result = solver.solve(raise_error=False)
            if result.x is None or result.info.status_val not in [1, 2]:
                raise RuntimeError(result.info.status)
            out[:, col] = result.x
        candidate = q.copy()
        candidate[:, ids] = out
        errors = np.linalg.norm(fk(candidate) - before, axis=-1)
        m = motion(out, t)
        report = dict(
            weight=weight,
            motion=m,
            fingertip_shift_max_m=float(errors.max()),
            fingertip_shift_mean_m=float(errors.mean()),
            limit_violation_max_rad=float(max(0.0, (lo - out).max(), (out - hi).max())),
            joint_change_max_rad=float(abs(out - raw).max()),
        )
        report["passed"] = bool(
            report["fingertip_shift_max_m"] <= 0.005
            and report["fingertip_shift_mean_m"] <= 0.0015
            and m["speed_max_rad_s"] <= 3.0 + 1e-5
            and report["limit_violation_max_rad"] <= 1e-5
            and m["acceleration_rms_rad_s2"] <= baseline["acceleration_rms_rad_s2"] * 0.65
        )
        attempts.append(report)
        if report["passed"] and (
            selected is None or m["acceleration_rms_rad_s2"] < selected[1]["motion"]["acceleration_rms_rad_s2"]
        ):
            selected = (candidate, report)
    if selected is None:
        if radius > 0.015:
            result, report = smooth(model, q, t, radius=0.015)
            report["rejected_larger_radius_attempts"] = attempts
            return result, report
        result, report = constrained_smooth(model, q, t)
        report["rejected_simple_candidates"] = attempts
        return result, report
    arm = np.setdiff1d(np.arange(model.nq), ids)
    np.testing.assert_array_equal(selected[0][:, arm], q[:, arm])
    return selected[0], dict(
        passed=True,
        before=baseline,
        after=selected[1],
        attempts=attempts,
        arm_joint_coordinates_unchanged=True,
        source_times_unchanged=True,
        scope="Offline joint-trajectory smoothing, not video blur. All44finger limits/speed and10fingertip displacements checked at every source frame. No new contact/collision certification.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    z = np.load(a.input / "trajectory.npz")
    m = mujoco.MjModel.from_xml_path(str(a.input / "scene.xml"))
    q, report = smooth(m, z["qpos"], z["timestamp"])
    arrays = {k: z[k] for k in z.files}
    arrays["qpos"] = q
    arrays["state"] = q.astype(np.float32)
    np.savez_compressed(a.output / "trajectory.npz", **arrays)
    (a.output / "smoothing_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

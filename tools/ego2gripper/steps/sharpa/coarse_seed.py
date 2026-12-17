# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Whole-workspace arm/base initialization, followed by full-frame refinement.

Sparse times are used only for numerical initialization, never for output or
acceptance. All frame times and targets remain in the final problem.
"""

import json
import numpy as np
import mujoco
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from steps.retarget.continuity import _log_jacobian


def initialize(vm, initial, arm, base, P, R, times, output):
    n = len(initial)
    frames = np.unique(np.linspace(0, n - 1, min(n, 20)).round().astype(int))
    data = mujoco.MjData(vm)
    flags = int(vm.opt.disableflags)
    vm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    result = np.r_[initial[:, arm].ravel(), np.zeros(12)]
    report = []
    try:
        for side, side_name in enumerate(["left", "right"]):
            aa = arm[side * 7 : side * 7 + 7]
            bb = base[side * 6 : side * 6 + 6]
            qa = np.r_[aa, bb]
            body = vm.body(side_name + "_hand_" + side_name + "_hand_C_MC").id
            jids = np.array([next(j for j in range(vm.njnt) if vm.jnt_qposadr[j] == a) for a in qa])
            va = vm.jnt_dofadr[jids]
            lo = np.r_[np.tile(vm.jnt_range[jids[:7], 0] + 1e-7, len(frames)), vm.jnt_range[jids[7:], 0] + 1e-7]
            hi = np.r_[np.tile(vm.jnt_range[jids[:7], 1] - 1e-7, len(frames)), vm.jnt_range[jids[7:], 1] - 1e-7]
            x = np.r_[initial[frames][:, aa].ravel(), np.zeros(6)]
            prior = x.copy()
            jp = np.zeros((3, vm.nv))
            jr = np.zeros_like(jp)
            N = len(x)

            def evaluate(v):
                residual = []
                rows = []
                cols = []
                vals = []
                ridx = 0
                for k, t in enumerate(frames):
                    data.qpos[:] = initial[t]
                    data.qpos[aa] = v[k * 7 : k * 7 + 7]
                    data.qpos[bb] = v[-6:]
                    mujoco.mj_forward(vm, data)
                    rot = Rotation.from_matrix(R[t, side].T @ data.xmat[body].reshape(3, 3)).as_rotvec()
                    mujoco.mj_jacBody(vm, data, jp, jr, body)
                    J = np.vstack([400 * jp[:, va], 40 * _log_jacobian(rot) @ R[t, side].T @ jr[:, va]])
                    residual.extend(np.r_[400 * (data.xpos[body] - P[t, side]), 40 * rot])
                    rr, cc = np.nonzero(J)
                    rows.extend(rr + ridx)
                    cols.extend(np.where(cc < 7, k * 7 + cc, N - 6 + cc - 7))
                    vals.extend(J[rr, cc])
                    ridx += 6
                J = sparse.csr_matrix((vals, (rows, cols)), shape=(ridx, N))
                weights = np.r_[np.full(N - 6, 0.15), np.full(6, 0.05)]
                return np.r_[residual, weights * (v - prior)], sparse.vstack([J, sparse.diags(weights)], format="csr")

            fit = least_squares(
                lambda v: evaluate(v)[0],
                x,
                jac=lambda v: evaluate(v)[1],
                bounds=(lo, hi),
                max_nfev=220,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-8,
                x_scale="jac",
                tr_solver="lsmr",
                tr_options={"maxiter": 300, "atol": 1e-8, "btol": 1e-8},
            )
            armtrack = np.vstack(
                [np.interp(np.arange(n), frames, fit.x[:-6].reshape(len(frames), 7)[:, j]) for j in range(7)]
            ).T
            # A feasible speed-bounded initialization only; final IK and all
            # physical acceptance still inspect every source frame separately.
            for t in range(1, n):
                armtrack[t] = np.clip(
                    armtrack[t],
                    armtrack[t - 1] - 3 * (times[t] - times[t - 1]) + 1e-6,
                    armtrack[t - 1] + 3 * (times[t] - times[t - 1]) - 1e-6,
                )
            result[:-12].reshape(n, 14)[:, side * 7 : side * 7 + 7] = armtrack
            result[-12 + side * 6 : -12 + side * 6 + 6 if side == 0 else None] = fit.x[-6:]
            row = dict(
                side=side_name,
                optimization_frames=frames.tolist(),
                nfev=fit.nfev,
                cost=float(fit.cost),
                base_parameters=fit.x[-6:].tolist(),
                original_frames=n,
            )
            report.append(row)
            print("COARSE_WORKSPACE_SEED", row, flush=True)
    finally:
        vm.opt.disableflags = flags
    (output / "coarse_initialization.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(output / "coarse_seed.npz", x=result)
    return result

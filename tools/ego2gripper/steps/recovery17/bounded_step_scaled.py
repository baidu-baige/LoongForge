# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Equilibrated constrained GN step; unchanged physical feasibility tolerance."""

import numpy as np
from scipy import sparse
import osqp


def bounded_step(jac, residual, x, lower, upper, differences, speed_step, caps, damping=1.0, coordinate_map=None):
    mapping = sparse.eye(len(x), format="csc") if coordinate_map is None else sparse.csc_matrix(coordinate_map)
    J = sparse.csc_matrix(jac @ mapping)
    H = sparse.csc_matrix(J.T @ J + damping * sparse.eye(mapping.shape[1]))
    g = np.asarray(J.T @ residual).ravel()
    A = sparse.vstack([mapping, differences @ mapping], format="csc")
    v = differences @ x
    lo = np.r_[np.maximum(lower - x, -caps), -speed_step - v]
    hi = np.r_[np.minimum(upper - x, caps), speed_step - v]
    if np.any(lo > hi):
        raise ValueError("Empty step bounds")
    # Optimize a dimensionless vector. Diagonal curvature equilibration avoids
    # mixing4000/m position guards with0.1/rad mounting regularizers.
    units = 1 / np.sqrt(np.maximum(H.diagonal(), 1.0))
    S = sparse.diags(units, format="csc")
    P = sparse.csc_matrix(S @ H @ S)
    q = units * g
    scaled_A = sparse.csc_matrix(A @ S)
    row_scale = 1 / np.maximum(np.asarray(abs(scaled_A).max(axis=1).toarray()).ravel(), 1e-9)
    row_scale = np.minimum(row_scale, 1e6)
    AA = sparse.csc_matrix(sparse.diags(row_scale) @ scaled_A)
    L = lo * row_scale
    U = hi * row_scale
    attempts = []
    step = None
    try:
        import clarabel

        equal = np.isfinite(L) & np.isfinite(U) & (abs(L - U) < 1e-12)
        up = np.isfinite(U) & ~equal
        down = np.isfinite(L) & ~equal
        constraints = sparse.vstack([AA[equal], AA[up], -AA[down]], format="csc")
        rhs = np.r_[U[equal], U[up], -L[down]]
        cones = [clarabel.ZeroConeT(int(equal.sum())), clarabel.NonnegativeConeT(int(up.sum() + down.sum()))]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 100
        settings.tol_gap_abs = 1e-9
        settings.tol_gap_rel = 1e-9
        settings.tol_feas = 1e-9
        result = clarabel.DefaultSolver(sparse.triu(P, format="csc"), q, constraints, rhs, cones, settings).solve()
        attempts.append(
            dict(
                solver="clarabel",
                status=str(result.status),
                iterations=result.iterations,
                primal_residual=result.r_prim,
                dual_residual=result.r_dual,
            )
        )
        if str(result.status) in ["Solved", "AlmostSolved"]:
            step = units * np.asarray(result.x)
    except ImportError:
        pass
    if step is None:
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.triu(P, format="csc"),
            q=q,
            A=AA,
            l=L,
            u=U,
            eps_abs=1e-8,
            eps_rel=1e-8,
            max_iter=100000,
            polishing=True,
            verbose=False,
            adaptive_rho=True,
        )
        result = solver.solve(raise_error=False)
        attempts.append(
            dict(
                solver="osqp",
                status=result.info.status,
                iterations=result.info.iter,
                primal_residual=result.info.prim_res,
                dual_residual=result.info.dual_res,
            )
        )
        if result.x is not None and result.info.status_val in [1, 2]:
            step = units * result.x
    report = dict(attempts=attempts, coordinate_scaling="inverse_sqrt_diagonal_hessian", physical_linear_tolerance=1e-7)
    if step is None:
        return None, report
    value = A @ step
    violation = max(float(np.max(lo - value)), float(np.max(value - hi)), 0.0)
    report.update(constraint_violation=violation, predicted_linear_change=float(g @ step))
    if violation > 1e-7:
        report["rejected_reason"] = "linear_constraint_violation"
        return None, report
    return mapping @ step, report

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Gauss-Newton step with joint/mount bounds and exact linear speed constraints."""

import numpy as np
from scipy import sparse
import osqp


def bounded_step(jac, residual, x, lower, upper, differences, speed_step, caps, damping=1.0, coordinate_map=None):
    mapping = sparse.eye(len(x), format="csc") if coordinate_map is None else sparse.csc_matrix(coordinate_map)
    reduced = sparse.csc_matrix(jac @ mapping)
    p = sparse.triu(reduced.T @ reduced + damping * sparse.eye(mapping.shape[1]), format="csc")
    q = np.asarray(reduced.T @ residual).ravel()
    a = sparse.vstack([mapping, differences @ mapping], format="csc")
    velocity = differences @ x
    lo = np.r_[np.maximum(lower - x, -caps), -speed_step - velocity]
    hi = np.r_[np.minimum(upper - x, caps), speed_step - velocity]
    if np.any(lo > hi):
        raise ValueError("Empty step bounds")
    solver = osqp.OSQP()
    solver.setup(
        P=p,
        q=q,
        A=a,
        l=lo,
        u=hi,
        verbose=False,
        eps_abs=1e-8,
        eps_rel=1e-8,
        max_iter=20000,
        polishing=True,
        adaptive_rho=True,
    )
    result = solver.solve(raise_error=False)
    report = dict(
        status=result.info.status,
        iterations=int(result.info.iter),
        primal_residual=float(result.info.prim_res),
        dual_residual=float(result.info.dual_res),
        solver_version=osqp.__version__,
    )
    if result.x is None or result.info.status_val not in (1, 2):
        return None, report
    values = a @ result.x
    violation = max(float(np.max(lo - values)), float(np.max(values - hi)), 0.0)
    # OSQP's status alone is insufficient for constraint acceptance.
    report["constraint_violation"] = violation
    report["predicted_linear_change"] = float(q @ result.x)
    if violation > 1e-7:
        report["rejected_reason"] = "linear_constraint_violation"
        return None, report
    return mapping @ result.x, report

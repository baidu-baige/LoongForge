# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Penalize per-frame position violations without changing final acceptance."""

import mujoco
import numpy as np


class PositionGuard:
    def __init__(self, problem, tolerance=0.004, weight=4000.0):
        self.problem = problem
        self.tolerance = float(tolerance)
        self.weight = float(weight)
        if self.tolerance <= 0 or self.weight <= 0:
            raise ValueError("Positive position tolerance and weight required")
        self.jp = np.zeros((3, problem.model.nv))

    def frame(self, t):
        p = self.problem
        residual = np.zeros(2)
        jacobian = np.zeros((2, p.joint_count))
        for side, (kind, index) in enumerate(p.refs):
            if not p.masks[t, side]:
                continue
            position = p.data.site_xpos[index] if kind == "site" else p.data.xpos[index]
            error = position - p.targets_p[t, side]
            norm = float(np.linalg.norm(error))
            if norm <= self.tolerance:
                continue
            if kind == "site":
                mujoco.mj_jacSite(p.model, p.data, self.jp, None, index)
            else:
                mujoco.mj_jacBody(p.model, p.data, self.jp, None, index)
            residual[side] = self.weight * (norm - self.tolerance)
            jacobian[side] = self.weight * (error / norm) @ self.jp[:, p.vadr]
        return residual, jacobian


class CombinedFrameGuard:
    def __init__(self, *guards):
        self.guards = guards

    def frame(self, t):
        pairs = [guard.frame(t) for guard in self.guards]
        return np.concatenate([r for r, _ in pairs]), np.vstack([j for _, j in pairs])


class WorstPositionGuard(PositionGuard):
    """Optimizer-only superlinear penalty for isolated worst-frame errors.

    A few singular/reachability outliers must not be averaged away by a long
    otherwise good episode. This changes the search merit, never acceptance.
    """

    def frame(self, t):
        residual, jacobian = super().frame(t)
        # F(e)=e*(1+e/tol): differentiable at e=0 with original slope.
        excess = residual / self.weight
        jacobian *= (1 + 2 * excess / self.tolerance)[:, None]
        residual *= 1 + excess / self.tolerance
        return residual, jacobian

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Joint optimization of pose and temporal residuals over a complete trajectory."""

from contextlib import contextmanager
from dataclasses import replace
import multiprocessing
from multiprocessing.connection import wait
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from .continuity import ContinuousProblem, ContinuityConfig


def _frame_worker(problem, lo, hi, conn, parent_ends):
    for inherited in parent_ends:
        inherited.close()
    with conn:
        while True:
            try:
                q = conn.recv()
            except EOFError:
                return
            try:
                block = problem.frame_block(lo, hi, q)
            except BaseException as exc:
                conn.send((False, exc))
                return
            conn.send((True, block))


@contextmanager
def _frame_pool(problem, workers):
    """Fork once per solver phase, after configuring its private geometry."""
    count = min(problem.n, workers)
    if count <= 1 or multiprocessing.current_process().daemon:
        yield
        return
    ctx = multiprocessing.get_context("fork")
    children = []
    spans = [(i * problem.n // count, (i + 1) * problem.n // count) for i in range(count)]
    try:
        for lo, hi in spans:
            conn, remote = ctx.Pipe()
            parent_ends = [c for _, c in children] + [conn]
            process = ctx.Process(target=_frame_worker, daemon=True, args=(problem, lo, hi, remote, parent_ends))
            children.append((process, conn))
            with remote:
                process.start()

        def collect(q):
            pending = {}
            blocks = [None] * count
            try:
                for i, ((_, conn), (lo, hi)) in enumerate(zip(children, spans)):
                    conn.send(q[lo : hi + 1])  # right halo for the boundary midpoint
                    pending[conn] = i
                while pending:
                    for conn in wait(pending):
                        ok, value = conn.recv()
                        if not ok:
                            raise value
                        blocks[pending.pop(conn)] = value
            except (EOFError, ConnectionError) as exc:
                raise RuntimeError("initial repair frame worker exited without a result") from exc
            return blocks

        problem.collect_blocks = collect
        yield
    finally:
        problem.collect_blocks = None
        for process, conn in children:
            conn.close()
            if process.pid is not None:
                process.terminate()
        for process, _ in children:
            if process.pid is not None:
                process.join()
            process.close()


def _block_diagonal(blocks):
    return blocks[0] if len(blocks) == 1 else sparse.block_diag(blocks, format="csr")


class TrajectoryProblem:
    def __init__(
        self,
        model,
        initial,
        qadr,
        refs,
        p,
        R,
        masks,
        fps,
        orientation_weight=2.0,
        acceleration_weight=2.0,
        config=None,
        angular_guard=None,
        midpoint_collisions=False,
    ):
        self.initial = np.array(initial, copy=True)
        self.problem = ContinuousProblem(
            model,
            qadr,
            refs,
            p,
            R,
            masks,
            fps,
            replace(config or ContinuityConfig(), position_weight=300.0, orientation_weight=orientation_weight),
        )
        self.n, self.j = len(initial), len(qadr)
        if self.n < 3:
            raise ValueError("Global posture optimization requires at least three frames")
        self.keep = np.r_[np.arange(12), np.arange(12 + 2 * self.j, self.problem.rows)]
        d1 = sparse.diags([-np.ones(self.n - 1), np.ones(self.n - 1)], [0, 1], shape=(self.n - 1, self.n), format="csr")
        d2 = sparse.diags(
            [np.ones(self.n - 2), -2 * np.ones(self.n - 2), np.ones(self.n - 2)],
            [0, 1, 2],
            shape=(self.n - 2, self.n),
            format="csr",
        )
        self.D = sparse.kron(d1, sparse.eye(self.j), format="csr")
        self.A = sparse.kron(d2, sparse.eye(self.j), format="csr")
        self.velocity_weight = 0.12 * fps / 30
        self.acceleration_weight = acceleration_weight * (fps / 30) ** 2
        self.collect_blocks = None
        self.cache = None
        self.calls = 0
        self.midpoint_collisions = midpoint_collisions
        mid = sparse.diags(
            [np.full(self.n - 1, 0.5), np.full(self.n - 1, 0.5)], [0, 1], shape=(self.n - 1, self.n), format="csr"
        )
        self.M = sparse.kron(mid, sparse.eye(self.j), format="csr")
        self.angular_guard = None
        if angular_guard is not None:
            from .angular_guard import AngularGuard

            self.angular_guard = AngularGuard(self.problem, **angular_guard)

    def frame_block(self, lo, hi, q):
        rs = []
        js = []
        angular_values = []
        angular_jacs = []
        for i, t in enumerate(range(lo, hi)):
            self.problem.frame(t, self.initial[t])
            r, j = self.problem.evaluate(q[i])
            rs.append(r[self.keep])
            js.append(sparse.csr_matrix(j[self.keep]))
            if self.angular_guard is not None:
                av, aj = self.angular_guard.frame(t)
                angular_values.append(av)
                angular_jacs.append(aj)
        mr = []
        mj = []
        if self.midpoint_collisions:
            for i, t in enumerate(range(lo, min(hi, self.n - 1))):
                rv, jv = self.problem.midpoint_collisions(
                    0.5 * (self.initial[t] + self.initial[t + 1]), 0.5 * (q[i] + q[i + 1])
                )
                mr.append(rv)
                mj.append(sparse.csr_matrix(jv))
        return (
            np.concatenate(rs),
            sparse.block_diag(js, format="csr"),
            np.asarray(angular_values),
            np.asarray(angular_jacs),
            np.concatenate(mr) if mr else None,
            sparse.block_diag(mj, format="csr") if mj else None,
        )

    def evaluate(self, x):
        if self.cache is not None and np.array_equal(x, self.cache):
            return self.values
        q = x.reshape(self.n, self.j)
        blocks = self.collect_blocks(q) if self.collect_blocks else [self.frame_block(0, self.n, q)]
        rs, js, angular_values, angular_jacs, mr, mj = zip(*blocks)
        delta = self.D @ x
        # A small interior buffer leaves room for finite solver tolerance.
        buffer = min(1e-3, self.problem.step * 0.01)
        excess = np.maximum(abs(delta) - (self.problem.step - buffer), 0)
        speed_jac = sparse.diags((excess > 0).astype(float) * 1000) @ self.D
        r = np.r_[
            np.concatenate(rs),
            self.velocity_weight * delta,
            self.acceleration_weight * (self.A @ x),
            1000 * np.sign(delta) * excess,
        ]
        jac = sparse.vstack(
            [_block_diagonal(js), self.velocity_weight * self.D, self.acceleration_weight * self.A, speed_jac],
            format="csr",
        )
        if self.angular_guard is not None:
            ar, aj = self.angular_guard.aggregate(np.concatenate(angular_values), np.concatenate(angular_jacs))
            r = np.r_[r, ar]
            jac = sparse.vstack([jac, aj], format="csr")
        if self.midpoint_collisions:
            r = np.r_[r, np.concatenate([v for v in mr if v is not None])]
            jac = sparse.vstack([jac, _block_diagonal([v for v in mj if v is not None]) @ self.M], format="csr")
        self.cache = x.copy()
        self.values = (r, jac)
        self.calls += 1
        if self.calls % 10 == 0:
            print(f"trajectory evaluations={self.calls} cost={r @ r / 2:.6f}", flush=True)
        return self.values


def refine_posture(
    model,
    initial,
    qadr,
    refs,
    p,
    R,
    masks,
    fps,
    max_nfev=50,
    config=None,
    candidate_callback=None,
    allow_infeasible=False,
    angular_guard=None,
    midpoint_collisions=None,
    margin_safe=True,
    frame_workers=1,
):
    original = model.geom_margin.copy()
    try:
        model.geom_margin[:] = np.maximum(original, (config or ContinuityConfig()).clearance)
        problem = TrajectoryProblem(
            model,
            initial,
            qadr,
            refs,
            p,
            R,
            masks,
            fps,
            config=config,
            orientation_weight=(config or ContinuityConfig()).orientation_weight if allow_infeasible else 2.0,
            angular_guard=angular_guard,
            midpoint_collisions=allow_infeasible if midpoint_collisions is None else midpoint_collisions,
        )
        before, _, old_angles = problem.problem.measure(initial)
        before["orientation_p95_deg"] = float(np.nanpercentile(old_angles, 95) * 180 / np.pi)
        if not before["accepted"] and not allow_infeasible:
            raise ValueError("Posture refinement requires a valid continuous input")
        if allow_infeasible:
            # Positive contact margins can generate discontinuous box contact
            # manifolds. Optimize actual penetration with zero margins; restore
            # the original validation margins before measuring any candidate.
            validation_margin = model.geom_margin.copy()
            model.geom_margin[:] = 0.0
            problem.problem.collision_residual_clearance = 0.0
            problem.problem.stable_box_clearance = True
            problem.problem.box_pair_clearance = (
                {
                    pair: max(
                        problem.problem.cfg.clearance, float(validation_margin[pair[0]] + validation_margin[pair[1]])
                    )
                    for pair in problem.problem.box_pairs
                }
                if margin_safe
                else {}
            )
        x = np.asarray(initial)[:, qadr].ravel()
        with _frame_pool(problem, frame_workers):
            initial_residual = problem.evaluate(x)[0]
            initial_cost = float(initial_residual @ initial_residual / 2)
            result = least_squares(
                lambda x: problem.evaluate(x)[0],
                x,
                jac=lambda x: problem.evaluate(x)[1],
                bounds=(np.tile(problem.problem.lower, problem.n), np.tile(problem.problem.upper, problem.n)),
                max_nfev=max_nfev,
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-7,
                x_scale=1.0 if allow_infeasible else "jac",
                tr_solver="lsmr",
                tr_options={"maxiter": 300, "atol": 1e-8, "btol": 1e-8},
            )
        candidate = np.array(initial, copy=True)
        candidate[:, qadr] = result.x.reshape(problem.n, problem.j)
        # Remove residual numerical speed violations before strict FK validation.
        for t in range(1, len(candidate)):
            candidate[t, qadr] = np.clip(
                candidate[t, qadr],
                candidate[t - 1, qadr] - problem.problem.step,
                candidate[t - 1, qadr] + problem.problem.step,
            )
        attempts = []
        model.geom_margin[:] = np.maximum(original, (config or ContinuityConfig()).clearance)
        selected = (np.array(initial, copy=True), before)
        before_angles = np.asarray(before["orientation_mean_deg"], dtype=float)
        observed = np.isfinite(before_angles)
        for fraction in (1.0, 0.5, 0.25, 0.125):
            track = np.asarray(initial) + fraction * (candidate - initial)
            report, _, angles = problem.problem.measure(track)
            report["orientation_p95_deg"] = float(np.nanpercentile(angles, 95) * 180 / np.pi)
            if candidate_callback is not None:
                candidate_callback(track.copy(), dict(report))
            allowed = report["accepted"] and (
                not before["accepted"]
                or (
                    report["velocity_rms_rad_s"] <= before["velocity_rms_rad_s"] * 1.05 + 1e-6
                    and report["acceleration_rms_rad_s2"] <= before["acceleration_rms_rad_s2"] * 1.05 + 1e-6
                    and report["orientation_p95_deg"] <= float(np.nanpercentile(old_angles, 95) * 180 / np.pi) + 1e-6
                    and np.all(
                        np.asarray(report["orientation_mean_deg"], dtype=float)[observed]
                        <= before_angles[observed] + 0.1
                    )
                    and np.nanmean(np.asarray(report["orientation_mean_deg"], dtype=float))
                    < np.nanmean(np.asarray(selected[1]["orientation_mean_deg"], dtype=float))
                )
            )
            if allowed and selected[1]["accepted"] and not before["accepted"]:
                # Once recovery finds a feasible track, retain the smoother
                # accepted fraction instead of comparing against a bad seed.
                allowed = report["acceleration_rms_rad_s2"] < selected[1]["acceleration_rms_rad_s2"]
            attempts.append(dict(fraction=fraction, selected_eligible=bool(allowed), **report))
            if allowed:
                selected = (track, report)
        q, report = selected
        _, position, rotation = problem.problem.measure(q)
        return (
            q,
            dict(
                before=before,
                after=report,
                attempts=attempts,
                changed=bool(not np.array_equal(q, initial)),
                nfev=result.nfev,
                initial_cost=initial_cost,
                final_cost=float(result.cost),
                optimality=float(result.optimality),
                step_norm=float(np.linalg.norm(result.x - x)),
                optimizer_success=bool(result.success),
                optimizer_message=result.message,
            ),
            position,
            rotation,
        )
    finally:
        model.geom_margin[:] = original


def refine_recovery_stages(
    model,
    initial,
    qadr,
    refs,
    p,
    R,
    masks,
    fps,
    max_nfev=160,
    config=None,
    candidate_callback=None,
    angular_guard=None,
    frame_workers=1,
):
    """Continuation from frame constraints to margin-safe midpoint constraints.

    Warm starts never redefine the angular baseline supplied by the caller.
    Both phases retain the independent final physical validation.
    """
    first = []
    _, phase1, _, _ = refine_posture(
        model,
        initial,
        qadr,
        refs,
        p,
        R,
        masks,
        fps,
        max_nfev=max_nfev,
        config=config,
        allow_infeasible=True,
        angular_guard=angular_guard,
        midpoint_collisions=False,
        margin_safe=False,
        frame_workers=frame_workers,
        candidate_callback=lambda q, r: first.append((q, r)),
    )
    # Full optimized track is a numerical seed, even when its midpoint check fails.
    warm = first[0][0]
    q, phase2, position, rotation = refine_posture(
        model,
        warm,
        qadr,
        refs,
        p,
        R,
        masks,
        fps,
        max_nfev=min(80, max_nfev),
        config=config,
        allow_infeasible=True,
        angular_guard=angular_guard,
        candidate_callback=candidate_callback,
        midpoint_collisions=True,
        margin_safe=True,
        frame_workers=frame_workers,
    )
    phase2["frame_phase"] = phase1
    phase2["total_nfev"] = phase1["nfev"] + phase2["nfev"]
    phase2["method"] = "frame_then_margin_safe_midpoint"
    return q, phase2, position, rotation

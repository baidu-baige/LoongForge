# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Batched bounded damped least-squares native IK for seed selection."""

import torch
from scipy.spatial.transform import Rotation


def fit(kin, initial, baseP, baseR, targetP, targetR, iterations=130, callback=None):
    q = initial.clone()
    dtype = q.dtype
    device = q.device
    identity = torch.eye(kin.joint_count, device=device, dtype=dtype)
    I3 = torch.eye(3, device=device, dtype=dtype)
    lower = kin.ranges[:, :, 0] + 1e-6
    upper = kin.ranges[:, :, 1] - 1e-6
    damping = torch.full(q.shape[:-1], 0.01, device=device, dtype=dtype)

    def errors(P, R):
        matrix = targetR.transpose(-1, -2) @ R
        rot = kin.tensor(
            Rotation.from_matrix(matrix.detach().cpu().numpy().reshape(-1, 3, 3)).as_rotvec().reshape(*q.shape[:-1], 3)
        )
        position = P - targetP
        res = torch.cat([150 * position, 10 * rot * kin.orientation_axes], dim=-1)
        cost = res.square().sum(-1) + 0.002 * (q - initial).square().sum(-1)
        return res, rot, cost

    with torch.no_grad():
        for iteration in range(iterations):
            P, R, _, Jp, Jw = kin.forward(q, baseP, baseR, return_jacobians=True)
            res, rot, cost = errors(P, R)
            theta = torch.linalg.vector_norm(rot, dim=-1)
            x, y, z = rot.unbind(-1)
            zero = torch.zeros_like(x)
            skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(*rot.shape[:-1], 3, 3)
            coefficient = torch.where(
                theta < 1e-5,
                torch.full_like(theta, 1 / 12),
                (1 - 0.5 * theta / torch.tan(0.5 * theta.clamp_min(1e-8))) / theta.square().clamp_min(1e-16),
            )
            logJ = I3 - 0.5 * skew + coefficient[..., None, None] * (skew @ skew)
            Jr = kin.orientation_axes[:, None] * (logJ @ targetR.transpose(-1, -2) @ Jw)
            J = torch.cat([150 * Jp, 10 * Jr], dim=-2)
            H = J.transpose(-1, -2) @ J + (damping[..., None, None] + 0.002) * identity
            gradient = (J.transpose(-1, -2) @ res[..., None]).squeeze(-1) + 0.002 * (q - initial)
            step = torch.linalg.solve(H, gradient[..., None]).squeeze(-1)
            frozen = ((q <= lower + 1e-5) & (step > 0)) | ((q >= upper - 1e-5) & (step < 0))
            free = (~frozen).to(dtype)
            Jfree = J * free[..., None, :]
            H = Jfree.transpose(-1, -2) @ Jfree + (damping[..., None, None] + 0.002) * identity
            gradient = (Jfree.transpose(-1, -2) @ res[..., None]).squeeze(-1) + 0.002 * (q - initial) * free
            step = torch.linalg.solve(H, gradient[..., None]).squeeze(-1) * free
            step *= torch.clamp(0.25 / step.abs().amax(-1, keepdim=True).clamp_min(1e-15), max=1.0)
            accepted = torch.zeros_like(cost, dtype=torch.bool)
            updated = q.clone()
            for fraction in [1.0, 0.5, 0.25, 0.125]:
                trial = torch.maximum(torch.minimum(q - fraction * step, upper), lower)
                tp, tr, _ = kin.forward(trial, baseP, baseR)
                trial_res, _, _ = errors(tp, tr)
                newcost = trial_res.square().sum(-1) + 0.002 * (trial - initial).square().sum(-1)
                take = (newcost < cost - 1e-10) & ~accepted
                updated = torch.where(take[..., None], trial, updated)
                accepted |= take
            q = updated
            damping = torch.where(accepted, (damping * 0.8).clamp_min(1e-6), (damping * 2).clamp_max(1000.0))
            if callback and iteration % 25 == 24:
                callback(iteration, float(cost.mean()), int(accepted.sum()))
            if iteration > 25 and not bool(accepted.any()):
                break
    return q


def block_tridiagonal_solve(diagonal, lower, upper, rhs):
    """Parallel cyclic reduction along time, with batched small joint blocks."""
    count = diagonal.shape[1]
    B = diagonal.clone()
    A = lower.clone()
    C = upper.clone()
    D = rhs.clone()
    stride = 1
    index = torch.arange(count, device=B.device)
    while stride < count:
        previous = (index - stride).clamp_min(0)
        following = (index + stride).clamp_max(count - 1)
        alpha = -torch.linalg.solve(B[:, previous].transpose(-1, -2), A.transpose(-1, -2)).transpose(-1, -2)
        beta = -torch.linalg.solve(B[:, following].transpose(-1, -2), C.transpose(-1, -2)).transpose(-1, -2)
        alpha = torch.where((index >= stride)[None, :, None, None, None], alpha, 0.0)
        beta = torch.where((index + stride < count)[None, :, None, None, None], beta, 0.0)
        newB = B + alpha @ C[:, previous] + beta @ A[:, following]
        newD = D + alpha @ D[:, previous] + beta @ D[:, following]
        A, C = alpha @ A[:, previous], beta @ C[:, following]
        B, D = newB, newD
        stride *= 2
    return torch.linalg.solve(B, D)


def fit_with_base(
    kin,
    initial,
    initialP,
    initialR,
    targetP,
    targetR,
    iterations=100,
    callback=None,
    times=None,
    speed_weight=0.0,
    worst_weight=0.0,
    base_prior_scale=1.0,
    base_layout=None,
):
    """Fit frames jointly with one shared static base per candidate and arm."""
    k, t, s, _ = initial.shape
    q = initial.clone()
    bp = initialP.clone()
    br = initialR.clone()
    dtype = q.dtype
    device = q.device
    I7 = torch.eye(kin.joint_count, device=device, dtype=dtype)
    I6 = torch.eye(6, device=device, dtype=dtype)
    I3 = torch.eye(3, device=device, dtype=dtype)
    lower = kin.ranges[:, :, 0] + 1e-6
    upper = kin.ranges[:, :, 1] - 1e-6
    damping = torch.full((k, s), 0.01, device=device, dtype=dtype)
    base_weight = base_prior_scale * kin.tensor([100.0, 100.0, 100.0, 2.0, 2.0, 2.0])

    def hat(v):
        x, y, z = v.unbind(-1)
        zero = torch.zeros_like(x)
        return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(*v.shape[:-1], 3, 3)

    def log(matrix):
        return kin.tensor(
            Rotation.from_matrix(matrix.detach().cpu().numpy().reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(*matrix.shape[:-2], 3)
        )

    def exp(v):
        angle = torch.linalg.vector_norm(v, dim=-1)
        A = torch.where(angle < 1e-6, 1 - angle.square() / 6, torch.sin(angle) / angle.clamp_min(1e-15))
        B = torch.where(
            angle < 1e-6, 0.5 - angle.square() / 24, (1 - torch.cos(angle)) / angle.square().clamp_min(1e-15)
        )
        K = hat(v)
        return I3 + A[..., None, None] * K + B[..., None, None] * (K @ K)

    dt = None if times is None else (times[1:] - times[:-1])[None, :, None, None]

    def temporal(values):
        gradient = torch.zeros_like(values)
        diagonal = torch.zeros_like(values)
        edge = torch.zeros_like(values[:, :-1])
        cost = torch.zeros((k, s), device=device, dtype=dtype)
        if dt is not None and speed_weight:
            delta = values[:, 1:] - values[:, :-1]
            cap = 0.95 * 3 * dt
            excess = delta - torch.maximum(torch.minimum(delta, cap), -cap)
            weight = speed_weight / (3 * dt).square()
            edge = weight * (excess.abs() > 1e-12)
            force = weight * excess
            gradient[:, 1:] += force
            gradient[:, :-1] -= force
            diagonal[:, 1:] += edge
            diagonal[:, :-1] += edge
            cost = (weight * excess.square()).sum((1, 3))
        return cost, gradient, diagonal, edge

    def evaluate(values, position, rotation, jac=False):
        worldP = position[:, None].expand(-1, t, -1, -1).reshape(k * t, s, 3)
        worldR = rotation[:, None].expand(-1, t, -1, -1, -1).reshape(k * t, s, 3, 3)
        result = kin.forward(values.reshape(k * t, s, kin.joint_count), worldP, worldR, return_jacobians=jac)
        P, A = result[:2]
        P = P.reshape(k, t, s, 3)
        A = A.reshape(k, t, s, 3, 3)
        rot = log(targetR.transpose(-1, -2) @ A)
        res = torch.cat([150 * (P - targetP), 10 * rot * kin.orientation_axes], dim=-1)
        base_delta = torch.cat([position - initialP, log(rotation @ initialR.transpose(-1, -2))], dim=-1)
        squared = res.square().sum(-1)
        cost = (
            (squared + worst_weight * squared.square()).sum(1)
            + 0.002 * (values - initial).square().sum((-1, 1))
            + (base_weight * base_delta.square()).sum(-1)
            + temporal(values)[0]
        )
        return result, P, rot, res, base_delta, cost

    with torch.no_grad():
        for iteration in range(iterations):
            result, P, rot, res, base_delta, cost = evaluate(q, bp, br, True)
            Jp, Jw = result[-2:]
            Jp = Jp.reshape(k, t, s, 3, kin.joint_count)
            Jw = Jw.reshape(k, t, s, 3, kin.joint_count)
            theta = torch.linalg.vector_norm(rot, dim=-1)
            skew = hat(rot)
            coefficient = torch.where(
                theta < 1e-5,
                torch.full_like(theta, 1 / 12),
                (1 - 0.5 * theta / torch.tan(0.5 * theta.clamp_min(1e-8))) / theta.square().clamp_min(1e-16),
            )
            L = kin.orientation_axes[:, None] * (
                (I3 - 0.5 * skew + coefficient[..., None, None] * (skew @ skew)) @ targetR.transpose(-1, -2)
            )
            J = torch.cat([150 * Jp, 10 * L @ Jw], dim=-2)
            Jbase = torch.cat(
                [
                    torch.cat([150 * I3.expand(k, t, s, 3, 3), -150 * hat(P - bp[:, None])], dim=-1),
                    torch.cat([torch.zeros_like(L), 10 * L], dim=-1),
                ],
                dim=-2,
            )
            if worst_weight:
                scale = torch.sqrt(1 + worst_weight * res.square().sum(-1))
                D = scale[..., None, None] * I6 + (worst_weight / scale)[..., None, None] * (
                    res[..., None] * res[..., None, :]
                )
                J = D @ J
                Jbase = D @ Jbase
                res = res * scale[..., None]

            def arrow(free):
                _, tg, td, edge = temporal(q)
                Jq = J * free[..., None, :]
                Hq = (
                    Jq.transpose(-1, -2) @ Jq
                    + (damping[:, None, :, None, None] + 0.002) * I7
                    + torch.diag_embed(td * free.square())
                )
                cross = Jq.transpose(-1, -2) @ Jbase
                gq = (Jq.transpose(-1, -2) @ res[..., None]).squeeze(-1) + (0.002 * (q - initial) + tg) * free
                if dt is not None and speed_weight:
                    lower = torch.zeros_like(Hq)
                    upper = torch.zeros_like(Hq)
                    off = torch.diag_embed(-edge * free[:, :-1] * free[:, 1:])
                    lower[:, 1:] = off
                    upper[:, :-1] = off
                    solved = block_tridiagonal_solve(Hq, lower, upper, torch.cat([gq[..., None], cross], dim=-1))
                    inv_g = solved[..., :1]
                    inv_cross = solved[..., 1:]
                else:
                    inv_cross = torch.linalg.solve(Hq, cross)
                    inv_g = torch.linalg.solve(Hq, gq[..., None])
                schur = (
                    (Jbase.transpose(-1, -2) @ Jbase - cross.transpose(-1, -2) @ inv_cross).sum(1)
                    + torch.diag(base_weight)
                    + damping[..., None, None] * I6
                )
                rhs = ((Jbase.transpose(-1, -2) @ res[..., None]) - cross.transpose(-1, -2) @ inv_g).sum(1).squeeze(
                    -1
                ) + base_weight * base_delta
                root = torch.linalg.solve(schur, rhs[..., None]).squeeze(-1)
                joint = (inv_g - inv_cross @ root[:, None, :, :, None]).squeeze(-1) * free
                return joint, root

            joint, root = arrow(torch.ones_like(q))
            frozen = ((q <= lower + 1e-5) & (joint > 0)) | ((q >= upper - 1e-5) & (joint < 0))
            joint, root = arrow((~frozen).to(dtype))
            scale = torch.minimum(
                torch.ones((k, s), device=device, dtype=dtype), 0.25 / joint.abs().amax((1, 3)).clamp_min(1e-15)
            )
            scale = torch.minimum(scale, 0.025 / torch.linalg.vector_norm(root[..., :3], dim=-1).clamp_min(1e-15))
            scale = torch.minimum(scale, 0.10 / torch.linalg.vector_norm(root[..., 3:], dim=-1).clamp_min(1e-15))
            joint *= scale[:, None, :, None]
            root *= scale[..., None]
            root[..., 3:5] = 0.0 if kin.backend.spec.base_orientation_mode == "upright" else root[..., 3:5]
            accepted = torch.zeros_like(cost, dtype=torch.bool)
            newq = q.clone()
            newp = bp.clone()
            newr = br.clone()
            for fraction in [1.0, 0.5, 0.25, 0.125]:
                trial = torch.maximum(torch.minimum(q - fraction * joint, upper), lower)
                tp = torch.maximum(torch.minimum(bp - fraction * root[..., :3], initialP + 0.3), initialP - 0.3)
                if base_layout is not None:
                    # Shorten the trial from a feasible point; preserve the box bounds as well.
                    right = tp.new_tensor(base_layout.right)
                    signs = tp.new_tensor([-1.0, 1.0])
                    room = ((bp - tp.new_tensor(base_layout.center)) @ right) * signs - base_layout.margin
                    inward = -((tp - bp) @ right) * signs
                    alpha = torch.where(inward > 0, (room.clamp_min(0) / inward.clamp_min(1e-15)).clamp(max=1), 1.0)
                    tp = bp + alpha[..., None] * (tp - bp)
                tr = exp(-fraction * root[..., 3:]) @ br
                _, _, _, _, _, trial_cost = evaluate(trial, tp, tr)
                take = (trial_cost < cost - 1e-9) & ~accepted
                newq = torch.where(take[:, None, :, None], trial, newq)
                newp = torch.where(take[..., None], tp, newp)
                newr = torch.where(take[..., None, None], tr, newr)
                accepted |= take
            q, bp, br = newq, newp, newr
            damping = torch.where(accepted, (damping * 0.8).clamp_min(1e-6), (damping * 2).clamp_max(1000.0))
            if callback and iteration % 20 == 19:
                callback(iteration, float(cost.mean()), int(accepted.sum()))
            if iteration > 25 and not bool(accepted.any()):
                break
    return q, bp, br

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Morphology-aware pose candidates ranked in the unchanged source camera."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


def layout_cost(world, base_position, target_position, head, camera_rotation, workspace, reach=0.9, radii=None):
    tensor = lambda x: torch.as_tensor(np.asarray(x).copy(), device=world.device, dtype=world.dtype)
    count = max(1, world.shape[-2] - 3)
    proximal = world[:, :, :, 1 : count + 1]
    radius = tensor(np.full(count, 0.075) if radii is None else np.asarray(radii)[:count])
    camera = torch.einsum("tij,tcsbi->tcsbj", camera_rotation, proximal - head[:, None, None, None, :])
    human = torch.einsum("tski,tij->tskj", workspace - head[:, None, None, :], camera_rotation)
    xy = human[..., :2] / human[..., 2:].clamp_min(0.05)
    valid = human[..., 2] > 0.05
    low = torch.where(valid, xy[..., 0], 100.0).amin((1, 2)) - 0.1
    high = torch.where(valid, xy[..., 0], -100.0).amax((1, 2)) + 0.1
    bottom = torch.where(valid, xy[..., 1], -100.0).amax((1, 2)) + 0.075
    x, y, z = camera.unbind(-1)
    escape = torch.stack(
        [
            x - low[:, None, None, None] * z + radius,
            -x + high[:, None, None, None] * z + radius,
            -y + bottom[:, None, None, None] * z + radius,
        ],
        dim=-1,
    ).amin(-1)
    view = torch.where((z > 0.03) & valid.any((1, 2))[:, None, None, None], torch.relu(escape) / 0.1, 0.0)
    distance = torch.linalg.vector_norm(proximal - head[:, None, None, None, :], dim=-1)
    keepout = torch.relu(radius + 0.18 - distance) / 0.1
    a = target_position[:, 0]
    ab = target_position[:, 1] - a
    fraction = (
        ((proximal - a[:, None, None, None, :]) * ab[:, None, None, None, :]).sum(-1)
        / (ab * ab).sum(-1).clamp_min(1e-12)[:, None, None, None]
    ).clamp(0, 1)
    work = (
        torch.relu(
            radius
            + 0.1
            - torch.linalg.vector_norm(
                proximal - (a[:, None, None, None, :] + fraction[..., None] * ab[:, None, None, None, :]), dim=-1
            )
        )
        / 0.1
    )
    excess = torch.relu(torch.linalg.vector_norm(base_position[None] - target_position[:, None], dim=-1) - reach) / 0.1
    return (
        5 * (keepout.square().mean((0, 3)) + keepout.square().amax((0, 3)))
        + 5 * (work.square().mean((0, 3)) + work.square().amax((0, 3)))
        + view.square().mean((0, 3))
        + view.square().amax((0, 3))
        + 10 * (excess.square().mean(0) + excess.square().amax(0))
    )


def candidates(kin, targetP, targetR, head_poses, workspace_points, anchor, extended=False, base_layout=None):
    backend = kin.backend
    joints = kin.joint_count
    limits = kin.ranges[0].cpu().numpy()
    home = backend.home(kin.model, "left")
    samples = qmc.Sobol(joints, scramble=True, seed=20261116).random_base2(11 if extended else 9)
    homes = limits[:, 0] + samples * (limits[:, 1] - limits[:, 0])
    homes = np.vstack([home, homes])
    flags = np.zeros(len(homes), bool)
    if backend.jaw_symmetry:
        homes = np.concatenate([homes, homes])
        flags = np.r_[flags, np.ones(len(flags), bool)]
    q = kin.tensor(np.repeat(homes[:, None, :], 2, axis=1))
    tcp, rotation, body = kin.forward(q)
    goal = kin.tensor(targetR[anchor])[None].expand(len(homes), -1, -1, -1).clone()
    goal[flags] = goal[flags] @ kin.tensor(np.diag([-1.0, -1.0, 1.0]))
    baseR = goal @ rotation.transpose(-1, -2)
    if backend.spec.base_orientation_mode == "upright":
        array = baseR.cpu().numpy()
        yaw = np.arctan2(array[..., 1, 0], array[..., 0, 0])
        baseR = kin.tensor(Rotation.from_euler("z", yaw.ravel()).as_matrix().reshape(array.shape))
    baseP = kin.tensor(targetP[anchor])[None] - (baseR @ tcp[..., None]).squeeze(-1)
    if base_layout is not None:
        baseP = base_layout.project_tensor(baseP)
    world = baseP[:, :, None, :] + torch.einsum("csij,csbj->csbi", baseR, body)
    sample = np.linspace(0, len(targetP) - 1, min(64, len(targetP))).round().astype(int)
    head = kin.tensor(head_poses[sample, :3])
    cameraR = kin.tensor(Rotation.from_quat(head_poses[sample][:, [4, 5, 6, 3]]).as_matrix())
    cost = layout_cost(
        world[None].expand(len(sample), -1, -1, -1, -1),
        baseP,
        kin.tensor(targetP[sample]),
        head,
        cameraR,
        kin.tensor(workspace_points[sample]),
        reach=backend.spec.reach * 0.9,
    )
    cost += kin.tensor((0.01 * np.mean((homes - home) ** 2, axis=-1))[:, None])
    return homes, flags, baseP, baseR, cost

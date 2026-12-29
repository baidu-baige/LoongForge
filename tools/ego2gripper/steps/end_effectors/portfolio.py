# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Camera-aware native IK initialization, parameterized by the current episode."""

import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .parallel import cpu_pool, ordered_results, worker_count
from .base_layout import BaseLayout
from .morphology import get_backend
from .torch_kinematics import NativeKinematics
from .seed_grid import candidates
from .pose_fit import fit_with_base
from .policy import get_profile


def generate(
    q,
    times,
    positions,
    rotations,
    masks,
    head,
    workspace,
    output,
    review_profile="balanced",
    count=2,
    iterations=40,
    model_backend=None,
):
    """Return current-input seeds; cached benchmark solutions are never consulted."""
    native = get_backend(model_backend)
    profile = get_profile(review_profile)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    neutral = native.build({s: dict(pos=[0, 0, 0], quat=[1, 0, 0, 0]) for s in native.SIDES}).compile()
    kin = NativeKinematics(neutral, device=device, model_backend=native)
    n = len(q)
    active_frames = np.flatnonzero(np.asarray(masks).any(axis=1))
    anchor = int(active_frames[len(active_frames) // 2])
    kin.set_gripper_reference(q[anchor : anchor + 1])
    base_layout = BaseLayout.from_head(head)
    homes, flags, bp, br, costs = candidates(
        kin, positions, rotations, head, workspace, anchor, base_layout=base_layout
    )
    selected = []
    for side in range(2):
        chosen = []
        for index in np.argsort(costs[:, side].detach().cpu().numpy()):
            if any(np.linalg.norm(homes[index] - homes[j]) < 0.8 and flags[index] == flags[j] for j in chosen):
                continue
            chosen.append(int(index))
            if len(chosen) == count:
                break
        selected.append(chosen)
    count = min(map(len, selected))
    indices = np.stack([x[:count] for x in selected], axis=1)
    sides = torch.arange(2, device=device)[None]
    index_tensor = torch.as_tensor(indices, device=device)
    base_p, base_r = bp[index_tensor, sides], br[index_tensor, sides]
    initial = np.stack([homes[indices[:, side]] for side in range(2)], axis=1)
    values = kin.tensor(np.repeat(initial[:, None], n, axis=1))
    flips = flags[indices]
    target_r = np.repeat(rotations[None], count, axis=0)
    for candidate in range(count):
        for side in range(2):
            if flips[candidate, side]:
                target_r[candidate, :, side] = target_r[candidate, :, side] @ np.diag([-1.0, -1.0, 1.0])
    target_p = np.repeat(positions[None], count, axis=0)
    kin.set_gripper_reference(q)
    # Invalid targets do not become fitting constraints; fill them from current FK.
    with torch.no_grad():
        initial_p, initial_r, _ = kin.forward(
            values.reshape(count * n, 2, native.joint_count),
            base_p[:, None].expand(-1, n, -1, -1).reshape(count * n, 2, 3),
            base_r[:, None].expand(-1, n, -1, -1, -1).reshape(count * n, 2, 3, 3),
        )
    target_p[:, ~masks] = initial_p.reshape(count, n, 2, 3).cpu().numpy()[:, ~masks]
    target_r[:, ~masks] = initial_r.reshape(count, n, 2, 3, 3).cpu().numpy()[:, ~masks]
    logs = []
    for phase, speed_weight in [("pose", 0.0), ("continuous", 1000.0)]:

        def progress(iteration, cost, accepted):
            logs.append(dict(phase=phase, iteration=iteration, cost=cost, accepted=accepted))
            (output / "optimization.json").write_text(json.dumps(logs, indent=2))

        values, base_p, base_r = fit_with_base(
            kin,
            values,
            base_p,
            base_r,
            kin.tensor(target_p),
            kin.tensor(target_r),
            iterations=iterations,
            times=kin.tensor(times),
            speed_weight=speed_weight,
            worst_weight=0.2,
            base_prior_scale=0.001,
            callback=progress,
            base_layout=base_layout,
        )
    array = values.detach().cpu().numpy()
    base_p = base_p.detach().cpu().numpy()
    base_r = base_r.detach().cpu().numpy()

    def verify_seed(candidate):
        poses = {
            s: dict(
                pos=base_p[candidate, side], quat=Rotation.from_matrix(base_r[candidate, side]).as_quat()[[3, 0, 1, 2]]
            )
            for side, s in enumerate(native.SIDES)
        }
        spec = native.build(poses)
        model = spec.compile()
        track = q.copy()
        for side, s in enumerate(native.SIDES):
            track[:, native.arm_indices(model, s)] = array[candidate, :, side]
        projected = native.project_seed(model, track, times)
        projected[:, native.finger_indices(model)] = q[:, native.finger_indices(model)]
        # Independent native FK, not just a finite result from the initializer.
        model.opt.disableflags |= int(__import__("mujoco").mjtDisableBit.mjDSBL_CONTACT)
        actual_p, actual_r = native.track(model, projected)
        pe = float(np.linalg.norm(actual_p - positions, axis=-1)[masks].max())
        re = float(native.rotation_errors(target_r[candidate], actual_r)[masks].max())
        return poses, dict(
            qpos=projected,
            flips=flips[candidate].tolist(),
            positions_error_m=pe,
            rotations_error_rad=re,
            candidate_rank=max(pe / profile.position_m, re / profile.rotation_rad),
            initializer_only=True,
            native_fk_verified=True,
        )

    generated = []
    workers = worker_count("EGO2ROBOT_BASE_SEARCH_WORKERS", 4, count)
    with cpu_pool(verify_seed, workers) as pool:
        for poses, record in ordered_results(pool, verify_seed, range(count), workers):
            spec = native.build(poses)
            generated.append(dict(record, backend=native, spec=spec, model=spec.compile()))
    generated.sort(key=lambda row: row["candidate_rank"])
    (output / "selection.json").write_text(
        json.dumps(
            dict(
                anchor_source_frame=anchor,
                candidates=count,
                native_fk_verified=True,
                selections=[
                    {key: row[key] for key in ("flips", "positions_error_m", "rotations_error_rad", "candidate_rank")}
                    for row in generated
                ],
                acceptance_claimed=False,
            ),
            indent=2,
        )
    )
    return generated

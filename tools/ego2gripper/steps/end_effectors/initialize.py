# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Bounded native IK from a neutral elbow branch and static source-TCP base."""

import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .morphology import get_backend


def initialize(q, times, P, R, masks, output, branch="home", model_backend=None, base_layout=None):
    native = get_backend(model_backend)
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    neutral = {s: dict(pos=[0, 0, 0], quat=[1, 0, 0, 0]) for s in native.SIDES}
    model = native.build(neutral).compile()
    d = mujoco.MjData(model)
    home = native.home(model, "left")
    poses = {}
    anchors = {}
    for side, index in [("left", 0), ("right", 1)]:
        adr = native.arm_indices(model, side)
        d.qpos[adr] = home
        if branch == "elbow":
            d.qpos[adr[2]] = 1.1 if index else -1.1
        good = np.flatnonzero(masks[:, index])
        anchor = int(good[len(good) // 2]) if len(good) else len(q) // 2
        anchors[side] = anchor
        mujoco.mj_forward(model, d)
        point, rotation, *_ = native.pose_and_jac(model, d, side, [])
        baseR = R[anchor, index] @ rotation.T
        if native.spec.base_orientation_mode == "upright":
            baseR = Rotation.from_euler("z", np.arctan2(baseR[1, 0], baseR[0, 0])).as_matrix()
        poses[side] = dict(
            pos=P[anchor, index] - baseR @ point, quat=Rotation.from_matrix(baseR).as_quat()[[3, 0, 1, 2]]
        )
    if base_layout is not None:
        for side, sign in zip(native.SIDES, (-1, 1)):
            poses[side]["pos"] = base_layout.on_side(poses[side]["pos"], sign)
    spec = native.build(poses)
    model = spec.compile()
    track = q.copy()
    data = mujoco.MjData(model)
    for index, side in enumerate(native.SIDES):
        adr = native.arm_indices(model, side)
        jids = [model.joint(name).id for name in native.arm_joint_names(side)]
        va = model.jnt_dofadr[jids]
        lower = native.joint_bounds(model)[adr, 0] + 1e-7
        upper = native.joint_bounds(model)[adr, 1] - 1e-7
        seed = home.copy()
        if branch == "elbow":
            seed[2] = 1.1 if index else -1.1
        track[:, adr] = seed
        anchor = anchors[side]
        for t, previous in (
            [(anchor, None)]
            + [(t, t - 1) for t in range(anchor + 1, len(q))]
            + [(t, t + 1) for t in range(anchor - 1, -1, -1)]
        ):
            if not masks[t, index]:
                if previous is not None:
                    track[t, adr] = track[previous, adr]
                continue
            initial = seed if previous is None else track[previous, adr]
            lo = lower.copy()
            hi = upper.copy()
            if previous is not None:
                delta = 3 * abs(times[t] - times[previous]) - 1e-6
                lo = np.maximum(lo, initial - delta)
                hi = np.minimum(hi, initial + delta)
            data.qpos[:] = track[t]
            cache = None

            def evaluate(x):
                nonlocal cache
                if cache is not None and np.array_equal(x, cache[0]):
                    return cache[1], cache[2]
                data.qpos[adr] = x
                mujoco.mj_forward(model, data)
                point, rotation, Jp, Jr = native.pose_and_jac(model, data, side, va)
                rot = native.rotation_error(R[t, index], rotation)
                res = np.r_[150 * (point - P[t, index]), 10 * rot, 0.002 * (x - initial)]
                J = np.vstack(
                    [
                        150 * Jp,
                        10 * native.rotation_jacobian(R[t, index], rotation, Jr),
                        0.002 * np.eye(native.joint_count),
                    ]
                )
                cache = x.copy(), res, J
                return res, J

            solution = least_squares(
                lambda x: evaluate(x)[0],
                np.clip(initial, lo + 1e-10, hi - 1e-10),
                jac=lambda x: evaluate(x)[1],
                bounds=(lo, hi),
                max_nfev=35,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            track[t, adr] = solution.x
            if t % 80 == 0:
                print("NATIVE_HOME_INITIALIZER", side, t, len(q), flush=True)
    projected = native.project_seed(model, track, times)
    fingers = native.finger_indices(model)
    projected[:, fingers] = q[:, fingers]
    (output / "initialization.json").write_text(
        json.dumps(
            dict(
                branch=branch,
                anchors=anchors,
                static_bases={s: {k: np.asarray(v).tolist() for k, v in p.items()} for s, p in poses.items()},
                native_mount_unchanged=True,
                source_targets_unchanged=True,
            ),
            indent=2,
        )
    )
    return spec, model, projected

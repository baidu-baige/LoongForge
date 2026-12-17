# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Finish near-feasible static placement without changing joints or mounts."""

import json
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from steps.sharpa.task_tcp import track
from steps.sharpa.rigid_retarget import arm_contacts
from .panda_scene import build
from .mount_contract import audit_connection
from .view_constraints import ViewConstraints


def refine(result, P, R, masks, head, K, shape, output):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    old = result["record"]
    if (
        old["passed"]
        or old["eef_position_max_m"] > 0.008
        or old["eef_rotation_max_rad"] > 0.15
        or old["view_layout"]["proximal_layout_max_violation_m"] > 0.025
    ):
        return result
    m = result["model"]
    q = result["qpos"]
    d = mujoco.MjData(m)
    flags = int(m.opt.disableflags)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    ids = [m.body(s + "_link0").id for s in ["left", "right"]]
    assert all(m.body_parentid[i] == 0 for i in ids)
    positions = m.body_pos[ids].copy()
    view = ViewConstraints(head, K, shape, P, masks)
    actual, _ = track(m, q)
    errors = actual - P
    cache = None

    def constraint(u):
        nonlocal cache
        if cache is not None and np.array_equal(cache[0], u):
            return cache[1]
        delta = u.reshape(2, 3) * 0.001
        m.body_pos[ids] = positions + delta
        values = []
        for t, row in enumerate(q):
            d.qpos[:] = row
            mujoco.mj_forward(m, d)
            maximum = 0.0
            for value, _, k, kind in view.terms(m, d, t, []):
                maximum = max(maximum, float(value))
            values.append(1000 * (0.01399 - maximum))
        err = np.linalg.norm(errors + delta[None, :, :], axis=-1)[masks]
        values = np.r_[values, 1000 * (0.004995 - err)]
        cache = (u.copy(), values)
        return values

    try:
        fitted = minimize(
            lambda u: 0.5 * float(u @ u),
            np.zeros(6),
            jac=lambda u: u,
            method="SLSQP",
            bounds=[(-3, 3)] * 6,
            constraints=[dict(type="ineq", fun=constraint)],
            options=dict(maxiter=35, ftol=1e-10, eps=1e-4, disp=False),
        )
        feasible = float(np.min(constraint(fitted.x))) >= -1e-5
    finally:
        m.body_pos[ids] = positions
        m.opt.disableflags = flags
    record = dict(
        success=bool(fitted.success),
        message=str(fitted.message),
        near_feasible=feasible,
        translation_mm=fitted.x.reshape(2, 3).tolist(),
        changed_joints=False,
        changed_mounts=False,
        changed_camera=False,
        acceptance_thresholds_unchanged=True,
    )
    (output / "optimization.json").write_text(json.dumps(record, indent=2))
    if not feasible:
        return result
    data = mujoco.MjData(m)
    data.qpos[:] = q[0]
    mujoco.mj_forward(m, data)
    bases = {
        s: dict(
            pos=(data.xpos[m.body(s + "_link0").id] + fitted.x.reshape(2, 3)[i] * 0.001).tolist(),
            quat=data.xquat[m.body(s + "_link0").id].tolist(),
        )
        for i, s in enumerate(["left", "right"])
    }
    spec = build(base_poses=bases, include_floor=False)
    model = spec.compile()
    flag = int(model.opt.disableflags)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    cp, cR = track(model, q)
    position = float(np.max(np.linalg.norm(cp - P, axis=-1)[masks]))
    angle = float(
        np.max(
            Rotation.from_matrix((R.transpose(0, 1, 3, 2) @ cR).reshape(-1, 3, 3)).magnitude().reshape(len(q), 2)[masks]
        )
    )
    layout = ViewConstraints(head, K, shape, P, masks).audit(model, q)
    mount = audit_connection(model, q)
    model.opt.disableflags = flag
    contacts = arm_contacts(model, q)
    passed = bool(
        position <= 0.005
        and angle <= 0.15
        and layout["proximal_layout_max_violation_m"] <= 0.014
        and contacts["arm_collision_samples"] == 0
        and old["original_orientation_angular_gate_passed"] is not False
    )
    row = dict(
        old,
        label="static_base_translation_finish",
        passed=passed,
        eef_position_max_m=position,
        eef_rotation_max_rad=angle,
        task_tcp_position_max_m=position,
        task_tcp_rotation_max_rad=angle,
        view_layout=layout,
        arm_collision_samples=contacts["arm_collision_samples"],
        static_base_micro_refinement=record,
    )
    (output / "physical_validation.json").write_text(json.dumps(row, indent=2))
    print("STATIC_BASE_MICRO", passed, position, angle, layout["proximal_layout_max_violation_m"], flush=True)
    if not passed:
        return result
    return dict(result, spec=spec, model=model, qpos=q, bases=bases, record=row, connection=mount, collisions=contacts)

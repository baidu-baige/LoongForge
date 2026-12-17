# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Independent rotated-frame translation check on all eight assemblies."""

import json
import os
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .registry import NAMES
from .panda_scene import build
from .coupled_place import virtual_model

rows = []
for name in NAMES:
    os.environ["EGO2ROBOT_END_EFFECTOR"] = name
    bases = {}
    physical_bases = {}
    deltas = {}
    for i, s in enumerate(["left", "right"]):
        R = Rotation.from_euler("xyz", [0.25, -0.18, (-1 if i else 1) * 0.42])
        pos = np.array([0.15, 0.4 if i == 0 else -0.4, 0.12])
        quat = R.as_quat()[[3, 0, 1, 2]]
        delta = np.array([0.001, -0.002, 0.0015])
        bases[s] = dict(pos=pos, quat=quat)
        physical_bases[s] = dict(pos=pos + R.as_matrix() @ delta, quat=quat)
        deltas[s] = delta
    vm = virtual_model(bases, wide=True)
    m = build(base_poses=physical_bases, include_floor=False).compile()
    vm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    vd = mujoco.MjData(vm)
    d = mujoco.MjData(m)
    for s in ["left", "right"]:
        for i, a in enumerate("xyz"):
            vd.qpos[int(vm.joint(f"{s}_static_t{a}").qposadr[0])] = deltas[s][i]
        for i, v in enumerate([0, -0.4, 0, -2, 0, 1.6, 0.8], 1):
            vd.qpos[int(vm.joint(f"{s}_joint{i}").qposadr[0])] = v
            d.qpos[int(m.joint(f"{s}_joint{i}").qposadr[0])] = v
    mujoco.mj_forward(vm, vd)
    mujoco.mj_forward(m, d)
    root_error = body_error = 0.0
    for bid in range(1, m.nbody):
        name_body = m.body(bid).name
        other = vm.body(name_body).id
        err = float(np.linalg.norm(d.xpos[bid] - vd.xpos[other]))
        body_error = max(body_error, err)
        if name_body.endswith("_link0"):
            root_error = max(root_error, err)
    assert root_error < 1e-10 and body_error < 2e-6, (name, root_error, body_error)
    rows.append(
        dict(hand=name, passed=True, rotated_base_translation_error_m=root_error, max_body_fk_difference_m=body_error)
    )
Path("/batch/evidence/base_coordinate_audit.json").write_text(json.dumps(rows, indent=2))
print("ROTATED_BASE_COORDINATE_PASS", len(rows))

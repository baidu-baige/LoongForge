# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Recover an already computed physical candidate from retained checkpoints."""

import argparse
import ast
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np


def recover(folder, hand, case, log, destination=None):
    os.environ["EGO2ROBOT_END_EFFECTOR"] = hand
    folder = Path(folder)
    destination = Path(destination) if destination else folder
    destination.mkdir(exist_ok=True, parents=True)
    from .panda_scene import build, standalone
    from .coupled_place import virtual_model

    records = []
    full_records = []
    phase = "coarse"
    for line in Path(log).read_text().splitlines():
        if line == "STAGE all_original_frames_temporal_polish":
            phase = "full"
            continue
        if phase == "full" and line.startswith("STAGE continue_"):
            break
        if line.startswith("COUPLED_PHYSICAL "):
            try:
                (records if phase == "coarse" else full_records).append(ast.literal_eval(line.split(" ", 1)[1]))
            except (ValueError, SyntaxError):
                continue

    def rank(r):
        return (
            not r["passed"],
            float("inf") if r["arm_collision_samples"] is None else r["arm_collision_samples"],
            max(
                r["eef_position_max_m"] / 0.005,
                r["eef_rotation_max_rad"] / 0.15,
                r["view_layout"]["proximal_layout_max_violation_m"] / 0.014,
            ),
        )

    record = min(records, key=rank)
    x = np.load(folder / "placement" / (record["label"] + ".npz"))["x"]
    selection = json.loads(Path("/fix/view_repair_20261104/independent_view_selected.json").read_text())
    old = Path(next(r["root"] for r in selection if r["case"] == case))
    sm = mujoco.MjModel.from_xml_path(str(old / "scene.xml"))
    sd = mujoco.MjData(sm)
    sd.qpos[:] = np.load(old / "trajectory.npz")["qpos"][0]
    mujoco.mj_forward(sm, sd)
    bases = {
        s: dict(pos=sd.xpos[sm.body(s + "_link0").id].copy(), quat=sd.xquat[sm.body(s + "_link0").id].copy())
        for s in ["left", "right"]
    }
    vm = virtual_model(bases, wide=True)
    d = mujoco.MjData(vm)
    for i, (s, k, a) in enumerate((s, k, a) for s in ["left", "right"] for k in ["t", "r"] for a in "xyz"):
        d.qpos[int(vm.joint(f"{s}_static_{k}{a}").qposadr[0])] = x[-12 + i]
    mujoco.mj_forward(vm, d)
    bases = {
        s: dict(pos=d.xpos[vm.body(s + "_link0").id].copy(), quat=d.xquat[vm.body(s + "_link0").id].copy())
        for s in ["left", "right"]
    }
    spec = build(base_poses=bases, include_floor=False)
    refdir = Path("/orientation/references") / case
    ref = np.load(refdir / "hand_reference.npz")
    times = (ref["timestamps_ns"] - ref["timestamps_ns"][0]).astype(float) / 1e9
    if (folder / "task_tcp_mapping_result.json").exists():
        final = json.loads((folder / "task_tcp_mapping_result.json").read_text())
        q = np.load(folder / "all_frame_polish" / (final["label"] + ".npz"))["qpos"]
    elif full_records:
        final = min(full_records, key=rank)
        q = np.load(folder / "all_frame_polish" / (final["label"] + ".npz"))["qpos"]
    else:
        final = dict(record, passed=False, recovered_coarse_initializer_only=True)
        coarse = np.load(folder / "placement" / (record["label"] + ".npz"))["qpos"]
        sample = np.unique(np.r_[np.arange(0, len(times), 3), len(times) - 1]).astype(int)
        assert len(sample) == len(coarse)
        q = np.stack([np.interp(times, times[sample], coarse[:, j]) for j in range(coarse.shape[1])], axis=1)
    (destination / "solved_scene.xml").write_text(ET.tostring(standalone(spec), encoding="unicode"))
    np.savez_compressed(destination / "solved_track.npz", qpos=q, timestamp=times)
    (destination / "task_tcp_mapping_result.json").write_text(json.dumps(final, indent=2))
    manifest = json.loads((refdir / "manifest.json").read_text())
    ep = Path(manifest["episode"]).name
    seed = np.load(Path("/orientation/cache") / case / "output/06_retarget" / (ep + "_joint_pose_seed.npz"))
    np.savez_compressed(
        destination / "task_tcp_goals.npz", positions=seed["p"], rotations=seed["R"], masks=seed["masks"]
    )
    (destination / "checkpoint_recovery.json").write_text(
        json.dumps(
            dict(
                placement_label=record["label"],
                final_label=final["label"],
                original_log=str(log),
                no_computation_repeated=True,
            ),
            indent=2,
        )
    )
    print("SOLVER_CHECKPOINT_RECOVERED", hand, final["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--hand", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--destination")
    a = p.parse_args()
    recover(a.output, a.hand, a.case, a.log, a.destination)

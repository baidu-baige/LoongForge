# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Export independent command coordinates using the frozen dataset writer."""

import argparse
import json
import shutil
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def export(folder, output, case):
    from steps import lerobot_writer
    import pyarrow.parquet as pq

    folder = Path(folder)
    output = Path(output)
    validation = json.loads((folder / "independent_validation.json").read_text())
    assert validation["passed"]
    ref = Path("/orientation/references") / case
    manifest = json.loads((ref / "manifest.json").read_text())
    ep = Path(manifest["episode"]).name
    motors = np.load(folder / "motor_actions.npz")
    raw = np.load(folder / "trajectory.npz")
    staging = output / "_input"
    staging.mkdir(exist_ok=True, parents=True)
    import mujoco
    from steps.sharpa.task_tcp import track
    from scipy.spatial.transform import Rotation

    model = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    P, R = track(model, motors["physical_state"])
    goals = np.load(folder / "task_tcp_goals.npz")
    errp = np.linalg.norm(P - goals["positions"], axis=-1)
    errr = (
        Rotation.from_matrix((goals["rotations"].transpose(0, 1, 3, 2) @ R).reshape(-1, 3, 3))
        .magnitude()
        .reshape(len(P), 2)
    )
    ok = (errp <= 0.005) & (errr <= 0.15) & goals["masks"]
    np.savez_compressed(
        staging / (ep + "_ik.npz"),
        state=motors["motor_state"].astype(np.float32),
        qpos=motors["physical_state"],
        state_names=motors["motor_names"],
        physical_state_names=motors["physical_state_names"],
        robot_type="panda_" + validation["hand"] + "_independent_commands",
        timestamps_ns=raw["timestamps_ns"],
        ik_ok=ok,
        ik_err_pos=errp,
        ik_err_rot=errr,
    )
    shutil.copy2(folder / "robot_on_bg.mp4", staging / (ep + "_robot_on_bg.mp4"))
    lerobot_writer.run(
        SimpleNamespace(
            ik_dir=str(staging),
            state_dir=str(Path("/orientation/cache") / case / "output/02_align"),
            bg_video_dir=str(staging),
            output_dir=str(output / "dataset"),
            tmp_dir=str(output / "_tmp_av1"),
            episodes=[ep],
            fps=float(manifest["fps"]),
        )
    )
    frames = [pq.read_table(p) for p in sorted((output / "dataset/data").rglob("*.parquet"))]
    import pyarrow as pa

    table = pa.concat_tables(frames)
    state = np.array(table["observation.state"].to_pylist())
    action = np.array(table["action"].to_pylist())
    expected = motors["motor_state"].astype(np.float32)
    np.testing.assert_allclose(state, expected, atol=1e-7, rtol=0)
    delta = np.zeros_like(expected)
    delta[:-1] = np.diff(expected, axis=0)
    delta[-1] = delta[-2]
    np.testing.assert_allclose(action, delta, atol=1e-7, rtol=0)
    reconstructed = motors["physical_from_motor_offset"] + state @ motors["physical_from_motor_matrix"].T
    error = float(np.max(abs(reconstructed - motors["physical_state"])))
    assert error < 2e-6
    info = json.loads((output / "dataset/meta/info.json").read_text())
    assert info["total_frames"] == len(state) and info["features"]["action"]["shape"] == [state.shape[1]]
    report = dict(
        passed=True,
        hand=validation["hand"],
        case=case,
        frames=len(state),
        independent_action_dimension=state.shape[1],
        physical_state_dimension=motors["physical_state"].shape[1],
        physical_reconstruction_max_rad=error,
        action_semantics="independent command-space delta; final action repeats penultimate, as in frozen writer",
        original_timestamps_ns=raw["timestamps_ns"].tolist(),
        hardware_validated=False,
        training_validated=False,
    )
    report["input_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [folder / "trajectory.npz", folder / "robot_on_bg.mp4"]
    }
    (output / "export_validation.json").write_text(json.dumps(report, indent=2))
    shutil.rmtree(staging)
    shutil.rmtree(output / "_tmp_av1", ignore_errors=True)
    print("LEROBOT_INDEPENDENT_PASS", validation["hand"], len(state), state.shape[1], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--case", default="case_01")
    a = ap.parse_args()
    export(a.result, a.output, a.case)

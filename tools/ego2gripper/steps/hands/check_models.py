# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import os
import json
import traceback
from pathlib import Path
import mujoco
import numpy as np
from .registry import NAMES, project_seed, profile, whole_affine, speed_limits
from .panda_scene import build, standalone, mounting
from .mount_contract import audit_connection


def main():
    results = []
    out = Path("/batch/evidence/assembly")
    out.mkdir(exist_ok=True)
    for name in NAMES:
        os.environ["EGO2ROBOT_END_EFFECTOR"] = name
        try:
            spec = build(include_floor=False)
            path = out / (name + ".xml")
            path.write_text(
                __import__("xml.etree.ElementTree", fromlist=["tostring"]).tostring(
                    standalone(spec), encoding="unicode"
                )
            )
            m = mujoco.MjModel.from_xml_path(str(path))
            q = np.tile(m.qpos0, (20, 1))
            times = np.arange(20) / 30
            assert m.nq == 14 + sum(profile(s)["physical_joint_count"] for s in ["left", "right"])
            assert all(profile(s)["name"] == name for s in ["left", "right"])
            for side in ["left", "right"]:
                for j, v in enumerate([0, -0.4, 0, -2, 0, 1.6, 0.8], 1):
                    q[:, int(m.joint(f"{side}_joint{j}").qposadr[0])] = v
            q = project_seed(m, q, times)
            b, M, motors = whole_affine(m)
            rng = np.random.default_rng(421)
            # Probe independent commanded coordinates at small bounded motion.
            z = np.linalg.lstsq(M, (q[0] - b), rcond=None)[0]
            proposals = (
                b
                + (z[None, :] + 0.03 * np.sin(np.linspace(0, 2 * np.pi, 20))[:, None] * rng.uniform(-1, 1, len(z)))
                @ M.T
            )
            q = project_seed(m, proposals, times)
            audit = audit_connection(m, q)
            # Verify compiled equality coefficients match JSON linkage.
            for side in ["left", "right"]:
                p = profile(side)
                for joint, c in p["mimic"].items():
                    eqs = [i for i in range(m.neq) if int(m.eq_obj1id[i]) == m.joint(side + "_hand_" + joint).id]
                    assert len(eqs) == 1
                    eq = eqs[0]
                    assert int(m.eq_obj2id[eq]) == m.joint(side + "_hand_" + c["joint"]).id
                    np.testing.assert_allclose(m.eq_data[eq, :5], [c["offset"], c["multiplier"], 0, 0, 0], atol=1e-12)
            limits = float(max(0.0, np.max(m.jnt_range[:, 0] - q), np.max(q - m.jnt_range[:, 1])))
            speed = float(np.max(abs(np.diff(q, axis=0) / np.diff(times)[:, None]) / speed_limits(m)))
            assert limits < 1e-7 and speed < 1 + 1e-6
            row = dict(
                name=name,
                passed=True,
                physical_state_dimension=m.nq,
                independent_action_dimension=len(motors),
                mounting={s: mounting(name, s) for s in ["left", "right"]},
                assembly=audit,
                compile_and_reload=True,
                limits_max_rad=limits,
                speed_to_cap_max_ratio=speed,
            )
            np.savez_compressed(out / (name + ".npz"), qpos=q, timestamp=times)
            print("ASSEMBLY_PASS", name, m.nq, len(motors), flush=True)
        except Exception as exc:
            traceback.print_exc()
            row = dict(name=name, passed=False, error=str(exc))
        results.append(row)
        (out / "report.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Sequential isolation tests with a tiny MuJoCo scene and stub optimizers."""

import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from . import ability_scheme as schemes, task_mapping as task


class AbilitySchemes(unittest.TestCase):
    def test_mount_constraints_in_rotated_camera_and_mount_frames(self):
        from scipy.spatial.transform import Rotation
        from steps.retarget.base_layout import BaseLayout

        camera = Rotation.from_euler("z", 73, degrees=True)
        head = np.r_[[2.0, -3.0, 1.0], camera.as_quat()[[3, 0, 1, 2]]]
        layout = BaseLayout.from_head([head, head])
        rolled = Rotation.from_euler("y", 90, degrees=True).as_quat()[[3, 0, 1, 2]]
        vertical = BaseLayout.from_head([np.r_[head[:3], rolled]])
        np.testing.assert_allclose(vertical.right, [0.0, -1.0, 0.0], atol=1e-8)
        mounts = {}
        for side, sign, yaw in [("left", -1, 22), ("right", 1, -48)]:
            rotation = Rotation.from_euler("z", yaw, degrees=True)
            wrong = head[:3] - sign * layout.right
            mounts[side] = dict(pos=layout.on_side(wrong, sign), quat=rotation.as_quat()[[3, 0, 1, 2]])
        self.assertTrue(layout.audit([v["pos"] for v in mounts.values()])["passed"])
        for stride in (3, 6):
            A, b = layout.translation_bounds(mounts, stride)
            for sign in (-1, 1):
                step = np.zeros(2 * stride)
                positions = []
                for i, base in enumerate(mounts.values()):
                    rotation = Rotation.from_quat(base["quat"][[1, 2, 3, 0]])
                    segment = slice(i * stride, i * stride + 3)
                    step[segment] = rotation.inv().apply(sign * (1 - 2 * i) * 0.02 * layout.right)
                    positions.append(base["pos"] + rotation.apply(step[segment]))
                self.assertEqual(layout.audit(positions)["passed"], bool(np.all(A @ step <= b + 1e-9)))
                self.assertEqual(layout.audit(positions)["passed"], sign == -1)

    def test_entry_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(schemes.scheme_root("/out", "ability"), Path("/out"))
            self.assertEqual(schemes.solver_options(None, "palm_in", "v28-v29", 2), ("palm_in", "v28-v29", 2))
            os.environ["EGO2ROBOT_ABILITY_SCHEME"] = "baseline"
            self.assertEqual(schemes.scheme_root("/out", "ability"), Path("/out/ability_schemes/source"))
            self.assertEqual(schemes.scheme_root("/out", "leap"), Path("/out"))
            os.environ["EGO2ROBOT_ABILITY_SCHEME"] = "../source"
            with self.assertRaises(ValueError):
                schemes.scheme_root("/out", "ability")

    def test_disabled_recovery_policy(self):
        for scheme, policy in [("v28", "off"), ("v29", "off"), ("v29", "v28")]:
            with self.subTest(scheme=scheme, policy=policy), self.assertRaises(ValueError):
                schemes.solver_options(scheme, "source", policy, 2)

    def test_cached_entry_status(self):
        from types import SimpleNamespace
        from . import runner

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            cache = root / "cache"
            ref = root / "ref"
            out = root / "out"
            retarget = cache / "06_retarget"
            retarget.mkdir(parents=True)
            ref.mkdir()
            seed = retarget / "ep_joint_pose_seed.npz"
            seed.write_bytes(b"input")
            (ref / "manifest.json").write_text('{"episode":"ep"}')
            args = SimpleNamespace(
                output_dir=str(out),
                orientation_cache=str(cache),
                hand_reference_dir=str(ref),
                end_effector="ability",
                robot_type="panda",
                hand_depth_mode="alpha",
            )

            def prepare(cache_dir, ref_dir, destination, policy):
                destination.mkdir()
                return dict(
                    orientation_cache=cache_dir,
                    raw_seed=str(seed),
                    target_profile="original",
                    goal_sha256="test",
                    changed_frames=[],
                )

            def swap(cache_dir, ref_dir, directory, stage, **kwargs):
                self.assertTrue(kwargs["output_scoped"])
                self.assertEqual(directory, schemes.scheme_root(out, "ability"))
                stage("fixture")
                return dict(rigid_arm_mapping=dict(passed=False))

            for path, side_effect in [
                ("rotation_targets.prepare", prepare),
                ("_runner_base.swap_grippers", swap),
                ("provenance.capture", lambda *a: None),
                ("validate_result.validate", lambda *a, **kw: dict(passed=False)),
            ]:
                stack.enter_context(patch(__package__ + "." + path, side_effect=side_effect))
            stack.enter_context(patch.dict(os.environ))
            for scheme in ("source", "palm_in"):
                os.environ["EGO2ROBOT_ABILITY_SCHEME"] = scheme
                report = runner.run_cached(args)
                self.assertFalse(report["independent_kinematic_and_video_passed"])
                scoped = schemes.scheme_root(out, "ability")
                status = json.loads((scoped / "status.json").read_text())
                self.assertTrue(status["generation_completed"])
                self.assertFalse(status["independent_kinematic_and_video_passed"])
                self.assertTrue((scoped / "_target_reference").is_dir())
                self.assertTrue((scoped / "replacement_report.json").is_file())
            self.assertFalse((out / "status.json").exists())
            self.assertEqual(args.output_dir, str(out))

    def test_solve_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            arm = root / "arm"
            arm.mkdir()
            stack.enter_context(
                patch.dict(
                    os.environ,
                    dict(
                        EGO2ROBOT_END_EFFECTOR="ability",
                        EGO2ROBOT_ARM_INITIALIZER=str(arm),
                        EGO2ROBOT_HAND_SOLVE="elastic",
                        EGO2ROBOT_HAND_INITIALIZER="v28-v29",
                        EGO2ROBOT_PARALLEL_INITIALIZATIONS="1",
                        EGO2ROBOT_FRAMEWISE_INITIALIZER="0",
                    ),
                    clear=True,
                )
            )
            sides = ("left", "right")
            xml = ET.fromstring("<mujoco><worldbody/></mujoco>")
            for s in sides:
                body = ET.SubElement(xml[0], "body", name=s + "_link0", pos="-.2 0 0" if s == "left" else ".2 0 0")
                for i in range(1, 8):
                    body = ET.SubElement(body, "body")
                    ET.SubElement(body, "joint", name=f"{s}_joint{i}")
                    ET.SubElement(body, "geom", size=".01")
                palm = ET.SubElement(body, "body", name=f"{s}_hand_{s}_hand_C_MC")
                for i in range(5):
                    ET.SubElement(palm, "body", name=f"{s}_hand_tip{i}", pos=".01 0 0")
            spec = mujoco.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
            model = spec.compile()
            n = 4
            rows = np.tile(model.qpos0, (n, 1))
            (arm / "scene.xml").write_text(spec.to_xml())
            np.savez(arm / "trajectory.npz", qpos=rows)
            (arm / "independent_validation.json").write_text('{"passed":true}')
            seed, ref = root / "ep_joint_pose_seed.npz", root / "hand_reference.npz"
            times = np.arange(n, dtype=float)
            rng = np.random.default_rng(7)
            points = {s: rng.uniform(size=(n, 21, 3)) for s in sides}
            valid = {s: np.ones(n, dtype=bool) for s in sides}
            P, R = np.zeros((n, 2, 3)), np.tile(np.eye(3), (n, 2, 1, 1))
            np.savez(seed, p=P, R=R, masks=np.ones((n, 2)))
            np.savez(ref, intrinsics=np.eye(3), obs_head_pose=np.tile([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (n, 1)))
            (root / "ep_joint_pose.json").write_text('{"before":{}}')
            manifest = root / "manifest.json"
            manifest.write_text('{"episode":"ep","height":12,"width":12}')
            stages = []

            def optimizer(m, q, t, output, **kwargs):
                output.mkdir(parents=True, exist_ok=True)
                (output / "checkpoint").write_text("checkpoint")
                return dict(
                    spec=spec,
                    model=m,
                    qpos=q,
                    record=dict(
                        passed=schemes.scheme_name("ability") == "source",
                        eef_position_max_m=0.5 if "continue_1" in output.parts else 1.0,
                        eef_rotation_max_rad=0.0,
                        view_layout={"proximal_layout_max_violation_m": 0.0},
                    ),
                )

            def recovery(name):
                def stub(result, *args, **kwargs):
                    directory = args[-3] / (name + "_recovery")
                    directory.mkdir()
                    (directory / "checkpoint").write_text(name)
                    return result

                return stub

            def stub(name, **kwargs):
                return stack.enter_context(patch(name, **kwargs))

            module = __package__ + "."
            stub(module + "task_mapping.build", return_value=spec)
            stub(module + "task_mapping.project_seed", side_effect=lambda m, q, t: q.copy())
            stub(
                module + "task_mapping.indices",
                side_effect=lambda m, s: {"arm_qadr": range(7) if s == "left" else range(7, 14)},
            )
            stub(
                module + "task_mapping.profile",
                side_effect=lambda s: dict(
                    palm=s + "_hand_C_MC", tips=[f"tip{i}" for i in range(5)], digits=list(range(5))
                ),
            )
            stub(module + "task_mapping.pose_and_jac", return_value=(np.zeros(3), np.eye(3), None, None))
            stub(module + "task_mapping.finish", side_effect=lambda result, *a: (result, {}))
            stub(module + "panda_scene.mounting", return_value={"palm_anatomy_rotation": np.eye(3)})
            stub(module + "panda_scene.standalone", return_value=xml)
            stub(module + "mount_contract.audit_connection")
            stub("steps.sharpa.task_tcp.track", return_value=(P, R))
            place = stub(module + "elastic_mapping.remap_arms", side_effect=optimizer)
            stub(module + "conic_finish.refine", side_effect=lambda result, *a, **kw: result)
            stub(module + "v28_recovery.recover", side_effect=recovery("v28"))
            stub(module + "v29_recovery.recover", side_effect=recovery("v29"))
            out = root / "out"

            def solve(name):
                os.environ["EGO2ROBOT_ABILITY_SCHEME"] = name
                stages.clear()
                task.solve_fixed_tool(model, rows, times, points, valid, seed, ref, out, stages.append)
                return schemes.scheme_root(out, "ability")

            for name in schemes.SCHEMES:
                folder = solve(name)
                for f in (
                    *schemes.FILES,
                    schemes.RECEIPT,
                    "placement/checkpoint",
                    "v28_recovery.json",
                    "v29_recovery.json",
                ):
                    self.assertTrue((folder / f).is_file(), (name, f))
                self.assertEqual((folder / "v28_recovery/checkpoint").exists(), name in ("v28", "v29"))
                self.assertEqual((folder / "v29_recovery/checkpoint").exists(), name == "v29")
                self.assertEqual((folder / "continue_2/placement/checkpoint").exists(), name == "continue")
                self.assertNotIn("v28_arm_and_static_base_recovery_parallel", stages)

            def snapshot():
                return {p: (p.stat().st_mtime_ns, schemes.file_hash(p)) for p in out.rglob("*") if p.is_file()}

            original = snapshot()
            count = place.call_count
            folder = solve("baseline")
            self.assertEqual(place.call_count, count)
            self.assertIn("reuse_saved_physical_solution", stages)
            self.assertEqual(snapshot(), original)
            # A corrupt scene must miss before the XML parser sees it.
            (folder / "solved_scene.xml").write_text("invalid")
            solve("source")
            self.assertNotIn("reuse_saved_physical_solution", stages)
            (folder / schemes.RECEIPT).write_text("{}")
            solve("source")
            self.assertNotIn("reuse_saved_physical_solution", stages)
            np.savez(seed, p=P + 0.01, R=R, masks=np.ones((n, 2)))
            solve("source")
            self.assertNotIn("reuse_saved_physical_solution", stages)
            os.environ["EGO2ROBOT_TEMPORAL_WEIGHT"] = "9"
            solve("source")
            self.assertNotIn("reuse_saved_physical_solution", stages)
            manifest.write_text('{"episode":"other","height":12,"width":12}')
            solve("source")
            self.assertNotIn("reuse_saved_physical_solution", stages)
            for p, signature in snapshot().items():
                if folder not in p.parents:
                    self.assertEqual(signature, original[p])

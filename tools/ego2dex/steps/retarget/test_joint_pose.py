# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import multiprocessing
import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from steps.robot_registry import get_robot_spec
from .candidate_map import bounded_candidates
from .joint_pose import symmetric_targets, eligible, joint_pose_search, _overlap_repair


class JointPoseTests(unittest.TestCase):
    def test_symmetry_preserves_tcp_and_approach_but_swaps_fingers(self):
        spec = get_robot_spec("panda")
        R = Rotation.from_rotvec(np.arange(18).reshape(6, 3) * 0.1).as_matrix().reshape(3, 2, 3, 3)
        p = np.arange(18).reshape(3, 2, 3) * 0.01
        p2, R2 = symmetric_targets(p, R, spec, [True, True])
        offset = np.array(spec.tcp_pos_body)
        np.testing.assert_allclose(
            p + np.einsum("nsij,j->nsi", R, offset), p2 + np.einsum("nsij,j->nsi", R2, offset), atol=1e-12
        )
        np.testing.assert_allclose(R[:, :, :, 2], R2[:, :, :, 2], atol=1e-12)
        np.testing.assert_allclose(R[:, :, :, 1], -R2[:, :, :, 1], atol=1e-12)
        p3, R3 = symmetric_targets(p2, R2, spec, [True, True])
        np.testing.assert_allclose(p3, p, atol=1e-12)
        np.testing.assert_allclose(R3, R, atol=1e-12)

    def test_unsupported_asymmetric_gripper_rejected(self):
        spec = replace(get_robot_spec("panda"), gripper_mode="asymmetric")
        with self.assertRaises(ValueError):
            symmetric_targets(np.zeros((3, 2, 3)), np.tile(np.eye(3), (3, 2, 1, 1)), spec, [True, False])

    def test_better_mean_cannot_hide_other_arm_or_tail_regression(self):
        b = dict(
            accepted=True,
            velocity_rms_rad_s=1.0,
            acceleration_rms_rad_s2=10.0,
            symmetry_orientation_mean_deg=[2.0, 50.0],
            approach_mean_deg=[1.0, 20.0],
            opening_line_mean_deg=[1.0, 20.0],
            symmetry_orientation_p95_deg=80.0,
        )
        self.assertTrue(eligible(b, b))
        self.assertFalse(eligible({**b, "symmetry_orientation_mean_deg": [8.0, 20.0]}, b))
        self.assertFalse(eligible({**b, "accepted": False}, b))
        self.assertFalse(eligible({**b, "symmetry_orientation_p95_deg": 85.0}, b))

    def test_bounded_tradeoff_requires_large_pose_gain_and_smoothness(self):
        b = dict(
            accepted=True,
            velocity_rms_rad_s=1.0,
            acceleration_rms_rad_s2=10.0,
            max_acceleration_rad_s2=100.0,
            symmetry_orientation_mean_deg=[2.0, 50.0],
            approach_mean_deg=[1.0, 20.0],
            opening_line_mean_deg=[1.0, 20.0],
            symmetry_orientation_p95_deg=80.0,
        )
        good = {
            **b,
            "velocity_rms_rad_s": 1.15,
            "acceleration_rms_rad_s2": 8.0,
            "max_acceleration_rad_s2": 70.0,
            "symmetry_orientation_mean_deg": [3.5, 20.0],
        }
        self.assertTrue(eligible(good, b))
        self.assertFalse(eligible({**good, "velocity_rms_rad_s": 1.26}, b))
        self.assertFalse(eligible({**good, "symmetry_orientation_mean_deg": [3.5, 49.0]}, b))
        self.assertFalse(eligible({**good, "max_acceleration_rad_s2": 110.0}, b))

    def test_invalid_seed_is_not_a_relative_quality_baseline(self):
        # Recovery cannot inherit artificially low velocities from a stuck
        # seed, but must never admit a candidate failing the absolute guards.
        invalid = dict(
            accepted=False,
            velocity_rms_rad_s=0.0,
            symmetry_orientation_mean_deg=[3.0, 4.0],
            approach_mean_deg=[2.0, 3.0],
            opening_line_mean_deg=[1.0, 2.0],
            symmetry_orientation_p95_deg=8.0,
        )
        self.assertTrue(eligible({**invalid, "accepted": True}, invalid))
        self.assertFalse(eligible(invalid, invalid))
        self.assertFalse(eligible({**invalid, "accepted": True, "opening_line_mean_deg": [60.0, 2.0]}, invalid))

    @patch.dict(os.environ, EGO2ROBOT_CANDIDATE_WORKERS="1")
    def test_recovery_searches_past_shortlist_and_never_exports_failed_seed(self):
        model = SimpleNamespace(geom_margin=np.zeros(1), cam_fovy=np.array([80.0]))
        track = np.zeros((4, 2))
        invalid = dict(
            accepted=False,
            self_collision_frames=0,
            cross_arm_collision_frames=0,
            midpoint_collision_intervals=0,
            position_max_m=0.1,
            position_failed_frames=4,
        )
        problem = SimpleNamespace(
            measure=lambda q: (dict(invalid), None, None),
            lower=np.full(2, -2.0),
            upper=np.full(2, 2.0),
            frame=lambda *a: None,
            solve=lambda q, **kw: q,
            evaluate=lambda q: (np.zeros(16), None),
        )
        metrics = dict(
            symmetry_orientation_mean_deg=[1.0, 1.0],
            approach_mean_deg=[1.0, 1.0],
            opening_line_mean_deg=[1.0, 1.0],
            symmetry_orientation_p95_deg=1.0,
        )
        args = (
            model,
            track,
            [0, 1],
            [],
            np.zeros((4, 2, 3)),
            np.tile(np.eye(3), (4, 2, 1, 1)),
            np.ones((4, 2), bool),
            30,
            get_robot_spec("panda"),
            np.array([[-0.3, 0, 0], [0.3, 0, 0]]),
            np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]]),
        )
        for success_at in (6, None):
            calls = []

            def reconstruct(*a, **kw):
                calls.append(1)
                return track.copy(), {**invalid, "accepted": len(calls) == success_at}, None, None

            with (
                patch("steps.retarget.joint_pose.ContinuousProblem", return_value=problem),
                patch("steps.retarget.joint_pose.pose_metrics", return_value=metrics),
                patch("steps.retarget.joint_pose.build_dual_model", return_value=model),
                patch("steps.retarget.joint_pose.mujoco.mj_name2id", return_value=0),
                patch("steps.retarget.joint_pose.reconstruct_continuous_trajectory", side_effect=reconstruct),
                patch("steps.retarget.joint_pose.refine_posture", return_value=(track.copy(), {}, None, None)),
            ):
                selected, report = joint_pose_search(*args)
            self.assertEqual(len(calls), success_at or 20)
            self.assertEqual(report["recovered"], success_at is not None)
            self.assertEqual(report["search_exhausted"], success_at is None)
            if success_at:
                self.assertTrue(selected["report"]["accepted"])
            else:
                self.assertIsNone(selected)
                self.assertIsNone(report["after"])

    @patch.dict(os.environ, EGO2ROBOT_CANDIDATE_WORKERS="2", EGO2ROBOT_ELASTIC_WORKERS="7")
    def test_fork_window_stops_with_unconsumed_exception(self):
        ctx = multiprocessing.get_context("fork")
        second = ctx.Event()
        started = ctx.Array("i", 10)
        children_before = set(multiprocessing.active_children())

        def work(rank):
            started[rank] = os.getpid()
            if rank == 1:
                second.set()
                raise ValueError("speculative result")
            self.assertTrue(second.wait(5))
            return rank, os.environ["EGO2ROBOT_ELASTIC_WORKERS"]

        with bounded_candidates(work, range(10)) as results:
            self.assertEqual(next(results), (0, "1"))
        self.assertEqual(len({os.getpid(), *started[:2]}), 3)
        self.assertEqual(started[2:], [0] * 8)
        self.assertEqual(os.environ["EGO2ROBOT_ELASTIC_WORKERS"], "7")
        with self.assertRaisesRegex(ValueError, "speculative result"):
            with bounded_candidates(work, range(2)) as results:
                list(results)
        self.assertEqual(set(multiprocessing.active_children()), children_before)

    @patch.dict(os.environ, EGO2ROBOT_CANDIDATE_WORKERS="2")
    def test_overlap_error_precedence_and_cleanup(self):
        ctx = multiprocessing.get_context("fork")
        children = set(multiprocessing.active_children())
        for mode in ("success", "miss", "error", "exit", "alternate_exit", "interrupt"):
            with self.subTest(mode=mode):
                started = ctx.Event()
                repair_pid = ctx.Value("i", 0)

                def repair():
                    repair_pid.value = os.getpid()
                    self.assertTrue(started.wait(5))
                    if mode == "error":
                        raise ValueError("primary error")
                    if mode == "exit":
                        os._exit(7)
                    if mode == "interrupt":
                        ctx.Event().wait(10)
                    return (1 if mode == "success" else None, None, {})

                def fail(rank):
                    self.assertEqual(os.getppid(), parent)
                    started.set()
                    if mode == "alternate_exit":
                        os._exit(9)
                    raise RuntimeError("alternate error")

                def search(window, emit):
                    self.assertEqual(os.getpid(), parent)
                    if mode == "interrupt":
                        started.set()
                        raise KeyboardInterrupt
                    with window(fail, [0, 1]) as results:
                        list(results)

                parent = os.getpid()
                if mode == "success":
                    self.assertEqual(_overlap_repair(repair, search)[0][0], 1)
                else:
                    error, message = {
                        "miss": (RuntimeError, "alternate error"),
                        "error": (ValueError, "primary error"),
                        "exit": (RuntimeError, "exitcode=7"),
                        "alternate_exit": (RuntimeError, "candidate worker exited"),
                        "interrupt": (KeyboardInterrupt, ""),
                    }[mode]
                    with self.assertRaisesRegex(error, message):
                        _overlap_repair(repair, search)
                self.assertEqual(set(multiprocessing.active_children()), children)
                if mode != "interrupt":
                    self.assertNotIn(repair_pid.value, (0, parent))

    def test_overlap_frame_worker_failure_and_interrupt_cleanup(self):
        from .posture import _frame_pool

        ctx = multiprocessing.get_context("fork")
        for mode in ("interrupt", "exception", "hard_exit"):
            ready = ctx.Barrier(2)
            started = ctx.Event()
            pids = ctx.Array("i", 2)

            def block(lo, hi, q):
                pids[lo] = os.getpid()
                ready.wait(5)
                started.set()
                if lo == 0 and mode == "hard_exit":
                    os._exit(8)
                if lo == 0 and mode == "exception":
                    raise ValueError("frame failure")
                ctx.Event().wait(10)

            def repair():
                problem = SimpleNamespace(n=2, frame_block=block)
                with _frame_pool(problem, 2):
                    problem.collect_blocks(np.zeros((2, 1)))

            def search(window, emit):
                self.assertTrue(started.wait(5))
                if mode == "interrupt":
                    raise KeyboardInterrupt

            error = {"interrupt": KeyboardInterrupt, "exception": ValueError, "hard_exit": RuntimeError}[mode]
            with self.subTest(mode=mode), self.assertRaises(error):
                _overlap_repair(repair, search)
            for pid in pids:
                self.assertGreater(pid, 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)

    @patch.dict(os.environ, EGO2ROBOT_CANDIDATE_WORKERS="2", EGO2ROBOT_INITIAL_REPAIR_FRAME_WORKERS="3")
    def test_overlap_matches_serial_repair_fallback_and_exhaustion(self):
        ctx = multiprocessing.get_context("fork")
        parent = os.getpid()
        children = set(multiprocessing.active_children())
        q = np.zeros((4, 2))
        p = np.zeros((4, 2, 3))
        R = np.tile(np.eye(3), (4, 2, 1, 1))
        positions = np.array([[-0.3, 0, 0], [0.3, 0, 0]])
        quats = np.array([[1.0, 0, 0, 0]] * 2)

        def model():
            return SimpleNamespace(cam_fovy=np.array([80.0]), geom_margin=np.array([0.0001, 0.05]))

        def physical(tag, accepted=False):
            return dict(
                accepted=accepted,
                tag=tag,
                self_collision_frames=0,
                cross_arm_collision_frames=0,
                midpoint_collision_intervals=0,
                position_failed_frames=1,
                position_max_m=0.02,
                acceleration_rms_rad_s2=1.0 if tag > 1 else 2.0,
            )

        metrics = dict(
            symmetry_orientation_mean_deg=[1.0, 1.0],
            approach_mean_deg=[1.0, 1.0],
            opening_line_mean_deg=[1.0, 1.0],
            symmetry_orientation_p95_deg=1.0,
        )

        def initial_repair(m, *args, candidate_callback, **kwargs):
            self.assertEqual(os.getpid() != parent, overlap)
            self.assertEqual(kwargs["frame_workers"], 3)
            if overlap:
                self.assertTrue(started.wait(5), "no simultaneous alternate reconstruction")
            for tag in (1, 2, 3):
                candidate_callback(q + tag, physical(tag, stage == "initial"))
            return None, {"initial": True}, None, None

        def screen(task, *, context):
            i, offset, yaw, flips, _ = task
            return dict(
                candidate_id=i,
                seeds=q + i,
                p=p,
                R=R,
                positions=positions + i,
                quaternions=quats,
                flips=list(flips),
                offset=offset,
                yaw=yaw,
                screen_failed=0,
                screen_loss=float(i),
            )

        def reconstruct(m, seeds, *args):
            self.assertEqual(os.getppid(), parent)
            self.assertGreater(m.geom_margin[0], 0.0001)
            started.set()
            if stage == "initial":
                # A primary winner must cancel an in-flight alternate.
                ctx.Event().wait(5)
                delayed.value = 1
            tag = int(seeds[0, 0])
            return seeds, physical(tag, stage == "alternate" and tag == 3), None, None

        for stage in ("initial", "alternate", "exhausted"):
            serial_report = None
            for overlap in (False, True):
                started = ctx.Event()
                delayed = ctx.Value("i", 0)
                original = model()
                with (
                    self.subTest(stage=stage, overlap=overlap),
                    patch.dict(os.environ, EGO2ROBOT_JOINT_POSE_REPAIR_OVERLAP=str(int(overlap))),
                    patch.multiple(
                        "steps.retarget.joint_pose",
                        refine_recovery_stages=initial_repair,
                        _joint_pose_screen_worker=screen,
                        pose_metrics=lambda *a: metrics,
                        build_dual_model=lambda *a: model(),
                        reconstruct_continuous_trajectory=reconstruct,
                        ContinuousProblem=lambda *a: SimpleNamespace(measure=lambda t: (physical(-1), None, None)),
                        refine_posture=lambda m, t, *a, **kw: (t, {}, None, None),
                    ),
                    patch("steps.retarget.joint_pose.mujoco.mj_name2id", return_value=0),
                ):
                    best, report = joint_pose_search(
                        original,
                        q,
                        [0, 1],
                        [],
                        p,
                        R,
                        np.ones((4, 2), bool),
                        30,
                        get_robot_spec("panda"),
                        positions,
                        quats,
                    )
                    self.assertEqual(set(multiprocessing.active_children()), children)
                    np.testing.assert_array_equal(original.geom_margin, [0.0001, 0.05])
                    self.assertEqual(delayed.value, 0)
                    if stage == "initial":
                        self.assertIs(best["model"], original)
                        self.assertEqual(report["screen"], [])
                        np.testing.assert_array_equal(best["qpos"], q + 2)
                    elif stage == "alternate":
                        np.testing.assert_array_equal(best["model"].geom_margin, original.geom_margin)
                        self.assertEqual([r["tag"] for r in report["attempts"]], list(range(4)))
                        np.testing.assert_array_equal(best["qpos"], q + 3)
                    else:
                        self.assertIsNone(best)
                        self.assertTrue(report["search_exhausted"])
                        self.assertEqual(len(report["recovery_refinements"]), 3)
                    if overlap:
                        self.assertEqual(serial_report, report)
                    else:
                        serial_report = report

    def test_fork_matches_serial_full_and_top3(self):
        # Tag tracks by candidate ID so outcomes are independent of process
        # scheduling. Local model objects deliberately cannot cross a queue.
        class Model:
            def __init__(self):
                self.cam_fovy = np.array([80.0])
                self.geom_margin = np.zeros(1)
                self.creator = os.getpid()

            def __reduce__(self):
                raise AssertionError("model crossed process boundary")

        parent = os.getpid()
        track = np.full((4, 2), -1.0)
        p = np.zeros((4, 2, 3))
        R = np.tile(np.eye(3), (4, 2, 1, 1))
        positions = np.array([[-0.3, 0, 0], [0.3, 0, 0]])
        quats = np.array([[1.0, 0, 0, 0]] * 2)
        spec = get_robot_spec("panda")

        def screen(task, *, context):
            i, offset, yaw, flips, _ = task
            return dict(
                candidate_id=i,
                seeds=np.full_like(track, i),
                p=p,
                R=R,
                positions=positions + i,
                quaternions=quats,
                flips=list(flips),
                offset=offset,
                yaw=yaw,
                screen_failed=0,
                screen_loss=0.0,
            )

        def physical(i, accepted):
            return dict(
                accepted=accepted,
                self_collision_frames=0,
                cross_arm_collision_frames=0,
                midpoint_collision_intervals=0,
                position_failed_frames=4,
                position_max_m={8: 0.01, 3: 0.02, 6: 0.03}.get(i, 0.1),
                tag=i,
                velocity_rms_rad_s=1.0,
                acceleration_rms_rad_s2=1.0,
            )

        def metrics(problem, q, *args):
            angle = 2.0 if q[0, 0] >= 100 else 4.0
            return dict(
                symmetry_orientation_mean_deg=[angle] * 2,
                approach_mean_deg=[angle] * 2,
                opening_line_mean_deg=[angle] * 2,
                symmetry_orientation_p95_deg=angle,
            )

        def measure(q):
            i = int(q[0, 0])
            return physical(i, i == 103 or (i == -1 and stage == "shortlist")), None, None

        def reconstruct(model, seeds, *args):
            self.assertEqual(model.creator, os.getpid())
            self.assertEqual(parent == os.getpid(), workers == 1)
            i = int(seeds[0, 0])
            accepted = stage == "shortlist" or (stage == "full" and i >= 5)
            return seeds.copy(), physical(i, accepted), None, None

        def refine(model, q, *args, **kwargs):
            self.assertEqual(model.creator, os.getpid())
            self.assertEqual(parent == os.getpid(), workers == 1)
            i = int(q[0, 0])
            if kwargs.get("allow_infeasible"):
                self.assertEqual(kwargs["max_nfev"], 160)
            else:
                kwargs["candidate_callback"](q + 100, physical(i + 100, True))
            return q + 100, {"optimizer_tag": i}, None, None

        for stage in ("shortlist", "full", "top3"):
            for workers in (1, 2, 4, 8):
                model = Model()
                with (
                    self.subTest(stage=stage, workers=workers),
                    patch.dict(os.environ, EGO2ROBOT_CANDIDATE_WORKERS=str(workers)),
                    patch.multiple(
                        "steps.retarget.joint_pose",
                        _joint_pose_screen_worker=screen,
                        ContinuousProblem=lambda *a: SimpleNamespace(measure=measure),
                        build_dual_model=lambda *a: Model(),
                        pose_metrics=metrics,
                        reconstruct_continuous_trajectory=reconstruct,
                        refine_posture=refine,
                    ),
                    patch("steps.retarget.joint_pose.mujoco.mj_name2id", return_value=0),
                ):
                    best, report = joint_pose_search(
                        model, track, [0, 1], [], p, R, np.ones((4, 2), bool), 30, spec, positions, quats
                    )
                    self.assertEqual(best["model"].creator, parent)
                    np.testing.assert_array_equal(best["model"].geom_margin, model.geom_margin)
                    winner = {"shortlist": 0, "full": 5, "top3": 3}[stage]
                    np.testing.assert_array_equal(best["positions"], positions + winner)
                    np.testing.assert_array_equal(best["qpos"], track * 0 + winner + 100)
                    if stage == "shortlist":
                        self.assertEqual([r["tag"] for r in report["attempts"]], [0, 100, 1, 101, 2, 102, 3, 103])
                    elif stage == "full":
                        self.assertEqual([r["tag"] for r in report["attempts"]], [0, 1, 2, 3, 4, 5, 105])
                        self.assertEqual(report["attempts"][-2]["refinement_diagnostics"], {"optimizer_tag": 5})
                    else:
                        self.assertEqual(len(report["attempts"]), 20)
                        self.assertEqual([r["before"]["tag"] for r in report["recovery_refinements"]], [8, 3])
                    if workers == 1:
                        serial_report = report
                    else:
                        self.assertEqual(report, serial_report)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import io
import multiprocessing
import os
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from steps.retarget import ik

from steps.retarget import base_search as retarget_base_search
from steps.retarget.targets import _quat_to_mat
from steps.robot_registry import ROBOT_SPECS, get_robot_spec
from steps.robot_retarget import (
    _is_known_baseline_self_contact,
    _base_visual_min_z,
    _snap_base_to_support,
    base_frame,
    build_single_arm_model,
    estimate_scene_support_surface,
    interp_failed_frames,
    repair_branch_jumps,
    refine_arm_ik_pose,
    search_base_pose,
    solve_arm_ik_position_first,
    _fill_invalid_keypoints,
    smooth_retarget_targets,
)


def _check_estimate_horizontal_support_surface_from_metric_depth():
    height, width = 48, 64
    depth = np.ones((6, height, width), dtype=np.float32)
    head = np.tile(
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        (len(depth), 1),
    )
    K = np.array(
        [
            [80.0, 0.0, width / 2.0],
            [0.0, 80.0, height / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    targets = np.array(
        [
            [-0.08, -0.05, 0.80],
            [0.08, 0.05, 0.85],
        ]
    )

    surface = estimate_scene_support_surface(depth, head, K, targets, reach=0.42)

    assert surface is not None
    np.testing.assert_allclose(surface["coefficients"], [0.0, 0.0, 1.0], atol=1e-6)
    assert surface["rmse"] < 1e-6
    assert surface["inlier_count"] >= 200


def _check_so_arm101_visual_sole_snaps_to_support_plane():
    spec = get_robot_spec("so_arm101")
    model, spec = build_single_arm_model(spec, return_spec=True)
    base_min_z = _base_visual_min_z(model, spec.base_body)
    surface = {
        "coefficients": np.array([0.0, 0.0, 0.75]),
        "points_xy": np.array([[0.1, -0.2]]),
        "base_min_z": base_min_z,
        "base_up_z": -1.0,
    }

    base_pos, gap = _snap_base_to_support(np.array([0.1, -0.2, 2.0]), surface)

    assert abs((base_pos[2] - base_min_z) - 0.75) < 1e-6
    assert gap == 0.0


def _check_base_frame_accepts_dataset_gravity_direction():
    _, rotation = base_frame(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))

    np.testing.assert_allclose(rotation[:, 0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, -1.0])
    assert np.linalg.det(rotation) > 0.999


def _check_scene_support_is_enabled_only_for_so_arm101():
    enabled = [name for name, spec in ROBOT_SPECS.items() if spec.scene_support_surface]
    assert enabled == ["so_arm101"]


def _check_base_search_snaps_every_candidate_to_support_surface():
    grid = np.linspace(-2.0, 2.0, 41)
    xx, yy = np.meshgrid(grid, grid)
    support = {
        "coefficients": np.array([0.1, 0.0, 0.2]),
        "points_xy": np.column_stack([xx.ravel(), yy.ravel()]),
        "base_min_z": -0.01,
        "max_local_gap": 0.16,
    }
    target_p = np.array([[0.0, 0.0, 0.5], [0.02, 0.01, 0.5]])
    target_R = np.repeat(np.eye(3)[None], len(target_p), axis=0)

    def position_solver(*args, **kwargs):
        return True, 0.0

    def pose_solver(*args, **kwargs):
        return np.zeros(1), True, 0.0, 0.0

    with (
        patch.object(retarget_base_search, "solve_arm_ik_position_only_dls", position_solver),
        patch.object(retarget_base_search, "solve_arm_ik_dls", pose_solver),
    ):
        candidates, _ = search_base_pose(
            object(),
            None,
            None,
            None,
            None,
            target_p,
            target_R,
            np.eye(3),
            np.array([1.0, 0.0, 0.0]),
            sign=1.0,
            reach=0.42,
            camera_pos=np.array([0.0, 0.0, 2.0]),
            search_mode="fast",
            ik_solver="dls",
            base_orientation_mode="upright",
            max_target_distance=2.0,
            support_surface=support,
        )

    assert candidates
    for candidate in candidates:
        x, _, z = candidate["base_pos"]
        assert abs(z - (0.1 * x + 0.21)) < 1e-9


def _check_balanced_base_orientation_search_modes():
    target_p = np.array([[0.0, 0.0, 0.5], [0.02, 0.01, 0.5]])
    target_R = np.repeat(np.eye(3)[None], len(target_p), axis=0)

    def position_solver(*args, **kwargs):
        return True, 0.0

    def pose_solver(*args, **kwargs):
        return np.zeros(1), True, 0.0, 0.0

    def run(trajectory_enabled, exhaustive=False):
        with (
            patch.object(retarget_base_search, "solve_arm_ik_position_only_dls", position_solver),
            patch.object(retarget_base_search, "solve_arm_ik_dls", pose_solver),
        ):
            return search_base_pose(
                object(),
                None,
                None,
                None,
                None,
                target_p,
                target_R,
                np.eye(3),
                np.array([1.0, 0.0, 0.0]),
                sign=1.0,
                reach=1.0,
                camera_pos=np.array([0.0, 0.0, 2.0]),
                search_mode="balanced",
                ik_solver="dls",
                max_target_distance=3.0,
                trajectory_orientation_search=trajectory_enabled,
                enable_base_orientation_search=exhaustive,
            )[0]

    fixed = run(False)
    searched = run(True)
    exhaustive = run(True, exhaustive=True)
    assert fixed
    assert all(candidate["orientation"] == (0.0, 0.0, 0.0) for candidate in fixed)
    assert any(candidate["orientation"] != (0.0, 0.0, 0.0) for candidate in searched)
    assert len({candidate["orientation"] for candidate in exhaustive}) >= len(
        {candidate["orientation"] for candidate in searched}
    )


def _check_interpolation_uses_position_success_not_pose_success():
    qpos = np.array(
        [
            [0.0, 10.0],
            [99.0, 99.0],
            [2.0, 12.0],
        ]
    )
    position_ok = np.array(
        [
            [True, True],
            [True, False],
            [True, True],
        ]
    )

    repaired = interp_failed_frames(qpos, position_ok, [0], [1])

    assert repaired == 1
    # An orientation-only failure is position-valid and therefore untouched.
    assert qpos[1, 0] == 99.0
    # The genuinely position-invalid right arm is interpolated.
    assert qpos[1, 1] == 11.0


def _check_branch_repair_accepts_position_only_solution():
    class FakeModel:
        nq = 1
        qpos0 = np.zeros(1)
        njnt = 0

    def position_only_solver(*args, **kwargs):
        q = np.asarray(kwargs["q_init"], dtype=float).copy()
        q[0] += 0.1
        return q, False, 0.001, 0.5

    joints = np.array([[0.0], [2.0]])
    pose_ok = np.array([True, False])
    position_ok = np.array([True, True])
    fixed, repaired_pose_ok, repaired_position_ok = repair_branch_jumps(
        FakeModel(),
        [0],
        [0],
        [0],
        None,
        joints,
        np.zeros((2, 3)),
        np.repeat(np.eye(3)[None], 2, axis=0),
        np.zeros(3),
        np.eye(3),
        pose_ok,
        position_ok_flags=position_ok,
        jump_thresh=0.45,
        n_sweeps=1,
        ik_solver=position_only_solver,
    )

    assert fixed == 1
    np.testing.assert_allclose(joints[:, 0], [0.0, 0.1])
    assert repaired_position_ok.tolist() == [True, True]
    assert repaired_pose_ok.tolist() == [True, False]


def _check_position_first_reports_position_and_pose_separately():
    class FakeContext:
        def solve(self, *args, **kwargs):
            assert kwargs["position_first"] is True
            assert kwargs["max_iterations"] == 500
            assert kwargs["tol_pos"] == 0.005
            return np.array([0.2]), True, 0.004, 0.5

    q, pose_ok, err_pos, err_rot = solve_arm_ik_position_first(
        object(), None, None, None, None, np.zeros(3), np.eye(3), mink_context=FakeContext()
    )

    np.testing.assert_allclose(q, [0.2])
    assert pose_ok is False
    assert err_pos == 0.004
    assert err_rot == 0.5


def _check_pose_refinement_only_accepts_safe_improvement():
    class FakeContext:
        def __init__(self, result):
            self.result = result

        def solve(self, *args, **kwargs):
            assert kwargs["position_first"] is False
            return self.result

    baseline = (np.array([0.1]), False, 0.004, 0.5)
    improved = refine_arm_ik_pose(
        object(),
        [0],
        None,
        None,
        None,
        np.zeros(3),
        np.eye(3),
        baseline,
        previous_q=np.array([0.0]),
        mink_context=FakeContext((np.array([0.2]), True, 0.003, 0.2)),
    )
    assert improved[-1] is True
    np.testing.assert_allclose(improved[0], [0.2])

    position_regression = refine_arm_ik_pose(
        object(),
        [0],
        None,
        None,
        None,
        np.zeros(3),
        np.eye(3),
        baseline,
        previous_q=np.array([0.0]),
        mink_context=FakeContext((np.array([0.2]), False, 0.006, 0.1)),
    )
    assert position_regression[-1] is False
    np.testing.assert_allclose(position_regression[0], baseline[0])

    branch_jump = refine_arm_ik_pose(
        object(),
        [0],
        None,
        None,
        None,
        np.zeros(3),
        np.eye(3),
        baseline,
        previous_q=np.array([0.0]),
        mink_context=FakeContext((np.array([0.5]), True, 0.003, 0.1)),
        continuity_max_step=0.35,
    )
    assert branch_jump[-1] is False
    np.testing.assert_allclose(branch_jump[0], baseline[0])


class SceneSupportSurfaceTest(unittest.TestCase):
    def test_retarget_target_smoothing_handles_invalid_frames_and_keeps_so3(self):
        positions = np.stack([np.array([0.01 * i, 0.0, 0.4]) for i in range(9)])
        positions[4] = np.nan
        rotations = np.repeat(np.eye(3)[None], len(positions), axis=0)
        rotations[4] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        widths = np.linspace(0.02, 0.06, len(positions))
        p, r, w = smooth_retarget_targets(positions, rotations, widths)
        assert np.isfinite(p).all()
        assert np.isfinite(w).all()
        np.testing.assert_allclose(np.linalg.det(r), np.ones(len(r)), atol=1e-6)
        np.testing.assert_allclose(np.einsum("nij,nkj->nik", r, r), np.broadcast_to(np.eye(3), r.shape), atol=1e-6)

    def test_invalid_keypoints_are_interpolated_without_sentinel_leak(self):
        values = np.array([[0.0, 1.0], [np.nan, 1e9], [2.0, 3.0]])
        filled = _fill_invalid_keypoints(values)
        np.testing.assert_allclose(filled[1], [1.0, 2.0])

    def test_estimate_horizontal_support_surface_from_metric_depth(self):
        _check_estimate_horizontal_support_surface_from_metric_depth()

    def test_so_arm101_visual_sole_snaps_to_support_plane(self):
        try:
            _check_so_arm101_visual_sole_snaps_to_support_plane()

        except FileNotFoundError:
            self.skipTest("SO-ARM101 model assets are not installed")

    def test_base_frame_accepts_dataset_gravity_direction(self):
        _check_base_frame_accepts_dataset_gravity_direction()

    def test_scene_support_is_enabled_only_for_so_arm101(self):
        _check_scene_support_is_enabled_only_for_so_arm101()

    def test_base_search_snaps_every_candidate_to_support_surface(self):
        _check_base_search_snaps_every_candidate_to_support_surface()

    def test_balanced_base_orientation_search_modes(self):
        _check_balanced_base_orientation_search_modes()

    def test_interpolation_uses_position_success_not_pose_success(self):
        _check_interpolation_uses_position_success_not_pose_success()

    def test_branch_repair_accepts_position_only_solution(self):
        _check_branch_repair_accepts_position_only_solution()

    def test_position_first_reports_position_and_pose_separately(self):
        _check_position_first_reports_position_and_pose_separately()

    def test_pose_refinement_only_accepts_safe_improvement(self):
        _check_pose_refinement_only_accepts_safe_improvement()

    def test_aloha_duplicated_arms_use_identical_tcp_axes(self):
        try:
            spec = get_robot_spec("aloha_agilex")

        except FileNotFoundError:
            self.skipTest("ALOHA model assets are not installed")
        self.assertIsNone(spec.tcp_rot_site_left)
        self.assertIsNone(spec.tcp_rot_site_right)
        R = _quat_to_mat(spec.tcp_rot_site)
        # Common TCP z is approach (site +x); signed TCP y selects site -y.
        np.testing.assert_allclose(R[:, 2], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(R[:, 1], [0.0, -1.0, 0.0], atol=1e-6)

    def test_aloha_nested_base_shoulder_contact_is_baseline(self):
        assert _is_known_baseline_self_contact("left_left/base_link", "left_left/shoulder_link")
        assert _is_known_baseline_self_contact("right_left/shoulder_link", "right_left/base_link")
        assert not _is_known_baseline_self_contact("left_left/gripper_base", "left_left/upper_forearm_link")


class BasePositionScreenTest(unittest.TestCase):
    def run_grid(self, backend="dls", mode="balanced", workers=1, warm=0, frames=1, max_dist=1.0):
        p = np.zeros((frames, 3))
        p[:, 2] = np.arange(frames) / 64
        rotations = np.repeat(np.eye(3)[None], frames, axis=0)
        env = {"EGO2ROBOT_BASE_SEARCH_WORKERS": str(workers), "EGO2ROBOT_BASE_POSITION_WARM_START": str(warm)}
        log = io.StringIO()
        with (
            patch.dict(os.environ, env),
            patch.multiple(
                retarget_base_search,
                BASE_LATERAL=(-0.25, 0, 0.25),
                BASE_VERTICAL=(0,),
                BASE_UPRIGHT_YAW_DEG=(0, 90),
                solve_arm_ik=self.pose,
                solve_arm_ik_dls=self.pose,
            ),
            redirect_stdout(log),
        ):
            records, _ = search_base_pose(
                SimpleNamespace(nq=1),
                None,
                None,
                None,
                None,
                p,
                rotations,
                np.eye(3),
                [1, 0, 0],
                1,
                1,
                ik_solver=backend,
                search_mode=mode,
                base_orientation_mode="upright",
                base_forward_offsets=(0,),
                max_target_distance=max_dist,
            )
        return records, log.getvalue()

    @staticmethod
    def pose(*args, **kwargs):
        return np.zeros(1), True, 0.0, 0.0

    def test_parallel_ties_preserve_grid_order_and_shortlist(self):
        parent = os.getpid()
        second = multiprocessing.get_context("fork").Event()
        for workers in (1, 2):

            def solve(*args, **kwargs):
                target = args[-1]
                self.assertNotIn("q_init", kwargs)
                if workers == 2:
                    self.assertNotEqual(parent, os.getpid())
                    if target[1] > 0:  # first grid point must wait for second
                        self.assertTrue(second.wait(5))
                    else:
                        second.set()
                return True, 0.0

            with (
                patch.object(retarget_base_search, "solve_arm_ik_position_only_dls", solve),
                patch.object(retarget_base_search, "BASE_POSITION_SHORTLIST_FAST", 1),
            ):
                records, log = self.run_grid(mode="fast", workers=workers)
            self.assertIn("2 translations, 2 frames, cold_retries=0", log)
            self.assertEqual([r["orientation"][1] for r in records], [0, 90])
            for r in records:
                np.testing.assert_array_equal(r["base_pos"], [0, -0.25, 0])
                self.assertEqual(r["position_rate"], 1.0)

    def test_slow_skips_position_ik_and_empty_grid_keeps_fallback(self):
        with patch.object(
            retarget_base_search, "_position_mink_result", side_effect=AssertionError("unexpected position IK")
        ):
            slow, log = self.run_grid("mink", "slow", workers=2, warm=1)
            self.assertIn("2 translations, 0 frames", log)
            self.assertIn("base_search refine", log)
            self.assertEqual([r["base_pos"][1] for r in slow], [-0.25] * 2 + [0.25] * 2)
            empty, log = self.run_grid("mink", max_dist=0.01, warm=1)
            self.assertIn("0 translations, 0 frames", log)
            np.testing.assert_array_equal(empty[0]["base_pos"], [-0.3, 0.4, 0.15])
            self.assertEqual(empty[0]["position_rate"], 0.0)

    def test_real_mink_and_dls_cold_retry_and_two_value_api(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body>
            <joint name="slide" type="slide" axis="1 0 0" range="-1 1"/>
            <geom type="sphere" size="0.02"/><site name="tip"/>
            </body></worldbody></mujoco>""")
        api = [
            (ik.solve_arm_ik_position_only, ik._position_mink_result, ("site", "tip")),
            (ik.solve_arm_ik_position_only_dls, ik._position_dls_result, ("site", 0)),
        ]
        for public, internal, ee in api:
            args = (model, [0], [0], [0], ee)
            with self.subTest(solver=public.__name__):
                target = np.zeros(3)
                cold_ok, cold_error = public(*args, target, max_iter=1)
                self.assertTrue(cold_ok)
                self.assertEqual(cold_error, 0.0)
                self.assertFalse(public(*args, target, q_init=[0.25], max_iter=1)[0])

                def solve(p, q_init):
                    return internal(*args, p, q_init=q_init, max_iter=1)

                seed, ok, error, retries = retarget_base_search._warm_position_frame(
                    solve, target, np.array([0.25]), model.nq
                )
                self.assertEqual((ok, error, retries), (True, cold_error, 1))
                np.testing.assert_array_equal(seed, model.qpos0)
                # If the same frame is unreachable from both seeds, carry no state.
                seed, ok, error, retries = retarget_base_search._warm_position_frame(
                    solve, np.array([2.0, 0.0, 0.0]), seed, model.nq
                )
                self.assertEqual((seed, ok, retries), (None, False, 1))

    def test_invalid_warm_residual_shape_or_exception_retries_once(self):
        for bad in [
            (np.zeros(2), True, 0.0),
            (np.zeros(1), True, np.nan),
            (np.zeros(1), True, 1.0),
            ValueError("invalid seed"),
        ]:

            def solve(target, q_init):
                if q_init is None:
                    return np.zeros(1), True, 0.0
                if isinstance(bad, Exception):
                    raise bad
                return bad

            _, ok, error, retries = retarget_base_search._warm_position_frame(solve, np.zeros(3), np.ones(1), 1)
            self.assertEqual((ok, error, retries), (True, 0.0, 1))

    def test_warm_sequence_and_retry_per_orientation_and_translation(self):
        for backend in ("mink", "dls"):
            calls = []

            def solve(*args, q_init, **kwargs):
                calls.append((args[-1].copy(), q_init))
                step = (len(calls) - 1) % 5
                if step == 2:  # failed warm on frame 2
                    return np.array([np.nan]), True, 0.0
                return np.array([float(step)]), True, 0.001

            with (
                self.subTest(backend=backend),
                patch.object(retarget_base_search, f"_position_{backend}_result", solve),
            ):
                records, log = self.run_grid(backend, frames=4, warm=1)
                self.assertEqual(len(calls), 20)  # 2 positions x 2 orientations x 5 calls
                for i in range(0, len(calls), 5):
                    seeds = [None if q is None else q.item() for _, q in calls[i : i + 5]]
                    self.assertEqual(seeds, [None, 0, 1, None, 3])
                    np.testing.assert_array_equal(calls[i + 2][0], calls[i + 3][0])
                self.assertTrue(all(r["position_rate"] == 1 for r in records))
                self.assertIn("16 frames, cold_retries=4", log)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for VLABench adapter, payload builders, planner, runner, and report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from loongforge.evaluation.embodied.adapters.vlabench import (
    VLABENCH_ROBOT_FRAME,
    VLABenchAdapter,
    decode_openpi_delta_ee_chunk,
    decode_xvla_ee6d_chunk,
    extract_canonical_obs,
    rotate6d_interleaved_to_euler_xyz,
    vlabench_euler_xyz_to_quat_wxyz,
    vlabench_quat_wxyz_to_euler_xyz,
)
from loongforge.evaluation.embodied.metrics.vlabench_report import (
    format_markdown,
    load_records,
    summarize_vlabench,
    wilson_ci_95,
)
from loongforge.evaluation.embodied.orchestrator.planning import benchmark_family, plan_shards
from loongforge.evaluation.embodied.orchestrator.runners.vlabench_runner import run_single_episode
from loongforge.evaluation.embodied.payload_builders.pi05 import Pi05PayloadBuilder
from loongforge.evaluation.embodied.payload_builders.xvla import XVLAPayloadBuilder


def _make_dummy_views() -> Dict[int, np.ndarray]:
    """Create distinct RGB images per VLABench camera ID (0=right, 1=left, 2=front, 3=wrist)."""
    return {
        0: np.full((16, 16, 3), 10, dtype=np.uint8),
        1: np.full((16, 16, 3), 20, dtype=np.uint8),
        2: np.full((16, 16, 3), 30, dtype=np.uint8),
        3: np.full((16, 16, 3), 40, dtype=np.uint8),
    }


def test_quat_euler_roundtrip_and_rot6d_parity() -> None:
    euler_in = np.array([0.25, -0.4, 1.1], dtype=np.float64)
    quat_wxyz = vlabench_euler_xyz_to_quat_wxyz(*euler_in)
    euler_out = vlabench_quat_wxyz_to_euler_xyz(quat_wxyz)
    np.testing.assert_allclose(euler_out, euler_in, atol=1e-6)

    # Interleaved 6D rotation round-trip matches vlabench_client.py::rotate6D_to_euler
    rot_mat = Rotation.from_euler("xyz", euler_in).as_matrix()
    rot6d = rot_mat[:, :2].reshape(1, 6)
    euler_from_6d = rotate6d_interleaved_to_euler_xyz(rot6d)[0]
    np.testing.assert_allclose(euler_from_6d, euler_in, atol=1e-6)


def test_camera_packing_and_proprio_xvla_vs_pi05() -> None:
    views = _make_dummy_views()
    ee_quat = np.array([0.8, 0.2, -0.4, 0.4], dtype=np.float64) / np.linalg.norm([0.8, 0.2, -0.4, 0.4])
    ee_state = np.array([0.1, -0.2, 1.0, *ee_quat, 0.04], dtype=np.float64)
    canonical = extract_canonical_obs(
        rgb_views={0: views[0], 2: views[2], 3: views[3]},
        ee_state=ee_state,
        instruction="select the apple",
    )

    # X-VLA expects [cam0_right(10), cam2_front(30), cam3_wrist(40)], domain_id=8, 20D proprio
    xvla_pb = XVLAPayloadBuilder(
        yaml_model={
            "state_encoding": "ee6d_vlabench",
            "action_encoding": "vlabench_ee",
            "view_layout": "vlabench",
        }
    )
    xvla_kwargs = xvla_pb.build(canonical, {"benchmark_name": "vlabench"})
    assert xvla_kwargs["domain_id"] == 8
    assert [int(img[0, 0, 0]) for img in xvla_kwargs["images"]] == [10, 30, 40]
    proprio = xvla_kwargs["state"]
    assert proprio.shape == (20,)
    np.testing.assert_allclose(proprio[:3], ee_state[:3] - VLABENCH_ROBOT_FRAME, atol=1e-6)
    expected_rot6d = Rotation.from_quat(ee_quat, scalar_first=False).as_matrix()[:, :2].reshape(6)
    np.testing.assert_allclose(proprio[3:9], expected_rot6d, atol=1e-6)
    np.testing.assert_allclose(proprio[9], 0.04, atol=1e-6)
    np.testing.assert_allclose(proprio[10:], 0.0, atol=1e-6)

    # Pi0.5 expects [cam2_front(30), cam0_right(10), cam3_wrist(40)], state=None (prompt_format=openpi)
    pi05_pb = Pi05PayloadBuilder(
        yaml_model={
            "state_encoding": "",
            "action_encoding": "vlabench_ee",
            "view_layout": "vlabench",
        }
    )
    pi05_kwargs = pi05_pb.build(canonical, {"benchmark_name": "vlabench"})
    assert pi05_kwargs["state"] is None
    assert [int(img[0, 0, 0]) for img in pi05_kwargs["images"]] == [30, 10, 40]


def test_decode_xvla_and_openpi_gripper_signs_and_offsets() -> None:
    rot6d = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()[:, :2].reshape(6)
    xvla_raw = np.array(
        [
            [0.05, 0.10, 0.20, *rot6d, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.10, 0.20, *rot6d, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    xvla_steps = decode_xvla_ee6d_chunk(xvla_raw)
    assert len(xvla_steps) == 2
    np.testing.assert_allclose(xvla_steps[0][0], np.array([0.05, 0.10, 0.20]) + VLABENCH_ROBOT_FRAME)
    np.testing.assert_allclose(xvla_steps[0][1], np.array([0.1, 0.2, 0.3]), atol=1e-6)
    # X-VLA: <= 0.5 is OPEN (0.04), > 0.5 is CLOSED (0.0)
    np.testing.assert_allclose(xvla_steps[0][2], np.array([0.04, 0.04]))
    np.testing.assert_allclose(xvla_steps[1][2], np.array([0.0, 0.0]))

    # OpenPi pi0.5: adds chunk_start_pose6 to dims 0..5, gripper >= 0.1 is OPEN (0.04), < 0.1 is CLOSED
    start_pose6 = np.array([0.1, 0.2, 0.3, 0.05, -0.05, 0.1], dtype=np.float64)
    pi05_raw = np.array(
        [
            [0.01, -0.02, 0.03, 0.01, 0.02, -0.01, 0.9],
            [0.02, -0.01, 0.04, 0.00, 0.00, 0.00, 0.05],
        ],
        dtype=np.float64,
    )
    pi05_steps = decode_openpi_delta_ee_chunk(pi05_raw, start_pose6)
    assert len(pi05_steps) == 2
    np.testing.assert_allclose(
        pi05_steps[0][0],
        start_pose6[:3] + np.array([0.01, -0.02, 0.03]) + VLABENCH_ROBOT_FRAME,
    )
    np.testing.assert_allclose(pi05_steps[0][1], start_pose6[3:6] + np.array([0.01, 0.02, -0.01]))
    np.testing.assert_allclose(pi05_steps[0][2], np.array([0.04, 0.04]))
    np.testing.assert_allclose(pi05_steps[1][2], np.array([0.0, 0.0]))


def test_plan_vlabench_clamps_uneven_tracks_and_partitions_cleanly(tmp_path: Path) -> None:
    tracks_dir = tmp_path / "configs" / "evaluation" / "tracks"
    tracks_dir.mkdir(parents=True)
    # Mirror track_2_cross_category having uneven per-task episode counts (<50)
    track_data = {
        "select_fruit": [{"ep": i} for i in range(50)],
        "select_toy": [{"ep": i} for i in range(30)],
    }
    (tracks_dir / "track_2_cross_category.json").write_text(json.dumps(track_data), encoding="utf-8")

    cfg = {
        "benchmark": {
            "name": "vlabench",
            "tracks": ["track_2_cross_category"],
            "episodes_per_task": 50,
            "episodes_per_chunk": 10,
            "vlabench_root": str(tmp_path),
        },
        "coordinator": {"plan_order": "lpt_long"},
    }
    assert benchmark_family(cfg) == "vlabench"
    shards = plan_shards(cfg, total_workers=4)
    assert sum(int(s["expected"]) for s in shards) == 80

    seen: Dict[str, List[int]] = {"select_fruit": [], "select_toy": []}
    for shard in shards:
        b = shard["overrides"]["benchmark"]
        assert b["track"] == "track_2_cross_category"
        off = int(b["episode_offset"])
        cnt = int(b["episodes_per_task"])
        seen[b["task_name"]].extend(range(off, off + cnt))
    assert sorted(seen["select_fruit"]) == list(range(50))
    assert sorted(seen["select_toy"]) == list(range(30))


class _FakeTimestep:
    def __init__(self, is_last: bool) -> None:
        self._last = is_last

    def last(self) -> bool:
        return self._last


class _FakeRobot:
    def __init__(self) -> None:
        self.qpos = np.zeros(7, dtype=np.float64)

    def get_ee_state(self, physics: Any) -> np.ndarray:
        return np.array([0.0, -0.4, 0.98, 1.0, 0.0, 0.0, 0.0, 0.04], dtype=np.float64)

    def get_qpos_from_ee_pos(self, physics: Any, pos: np.ndarray, quat: Any) -> Tuple[bool, np.ndarray]:
        return True, np.zeros(7, dtype=np.float64)

    def get_qpos(self, physics: Any) -> np.ndarray:
        return self.qpos


class _FakeTask:
    def __init__(self, robot: _FakeRobot) -> None:
        self.robot = robot

    def get_instruction(self) -> str:
        return "pick the apple"


class _FakeEnv:
    def __init__(self, succeed_at_step: int = 12) -> None:
        self.physics = object()
        self.robot = _FakeRobot()
        self.task = _FakeTask(self.robot)
        self.render_options = {"height": 16, "width": 16}
        self.render_cameras: List[int] = []
        self.get_obs_calls = 0
        self.step_calls = 0
        self._succeed_at = succeed_at_step

    def get_robot_frame_position(self) -> np.ndarray:
        return VLABENCH_ROBOT_FRAME.copy()

    def render(self, camera_id: int, **kwargs: Any) -> np.ndarray:
        self.render_cameras.append(int(camera_id))
        return np.full((16, 16, 3), camera_id * 10, dtype=np.uint8)

    def get_observation(self, require_pcd: bool = False) -> Dict[str, Any]:
        self.get_obs_calls += 1
        return {
            "rgb": np.stack([self.render(c) for c in range(4)], axis=0),
            "ee_state": self.robot.get_ee_state(self.physics),
        }

    def step(self, action: np.ndarray) -> _FakeTimestep:
        self.step_calls += 1
        return _FakeTimestep(self.step_calls >= self._succeed_at)

    def get_intention_score(self, threshold: float = 0.1) -> float:
        return 1.0

    def get_task_progress(self) -> float:
        return 1.0


def test_skip_intra_chunk_obs_and_selective_rgb_rendering() -> None:
    env = _FakeEnv(succeed_at_step=12)

    def _policy_fn(canonical: Dict[str, Any], ctx: Dict[str, Any]) -> Tuple[np.ndarray, float]:
        # Return a 5-step chunk -> 12 steps requires ceil(12/5) = 3 policy/render calls
        chunk = np.zeros((5, 7), dtype=np.float64)
        chunk[:, 6] = 0.5
        return chunk, 2.5

    res = run_single_episode(
        env,
        request_chunk_fn=_policy_fn,
        action_mode="openpi_delta_ee",
        max_steps=20,
        max_substeps=1,
        tolerance=1e-2,
        intention_score_threshold=0.1,
        skip_intra_chunk_obs=True,
        selective_rgb_only=True,
        save_video=False,
    )
    assert res["success"] is True
    assert res["steps"] == 12
    assert res["policy_calls"] == 3
    assert res["render_calls"] == 3
    assert env.get_obs_calls == 0
    # Only cameras (0, 2, 3) rendered, 3 times each = 9 renders total (vs 12 steps * 12 passes = 144!)
    assert env.render_cameras == [0, 2, 3, 0, 2, 3, 0, 2, 3]


def test_vlabench_report_macro_micro_and_reference(tmp_path: Path) -> None:
    w0 = tmp_path / "worker_0"
    w0.mkdir()
    records = [
        {
            "episode_id": "vlabench__track_1_in_distribution__add_condiment__ep0000",
            "track": "track_1_in_distribution",
            "task_name": "add_condiment",
            "success": True,
            "intention_score": 1.0,
            "progress_score": 1.0,
            "steps": 40,
            "wall_time_sec": 3.0,
        },
        {
            "episode_id": "vlabench__track_1_in_distribution__add_condiment__ep0001",
            "track": "track_1_in_distribution",
            "task_name": "add_condiment",
            "success": True,
            "intention_score": 1.0,
            "progress_score": 1.0,
            "steps": 50,
            "wall_time_sec": 4.0,
        },
        {
            "episode_id": "vlabench__track_1_in_distribution__select_fruit__ep0000",
            "track": "track_1_in_distribution",
            "task_name": "select_fruit",
            "success": False,
            "intention_score": 0.5,
            "progress_score": 0.25,
            "steps": 200,
            "wall_time_sec": 10.0,
        },
    ]
    (w0 / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_records(tmp_path)
    assert len(loaded) == 3
    summary = summarize_vlabench(loaded, reference_name="pi05_primitive_10task")
    tr = summary["tracks"]["track_1_in_distribution"]
    # Macro SR = (1.0 + 0.0) / 2 = 0.5; Micro SR = 2 / 3
    assert tr["macro_success_rate"] == pytest.approx(0.5)
    assert tr["micro_success_rate"] == pytest.approx(2.0 / 3.0)
    assert tr["ref_macro_success_rate"] == pytest.approx(0.406)
    lo, hi = wilson_ci_95(2, 3)
    assert 0.0 < lo < (2.0 / 3.0) < hi < 1.0
    md = format_markdown(summary)
    assert "track_1_in_distribution" in md
    assert "40.60%" in md


def test_adapter_eval_context() -> None:
    adapter = VLABenchAdapter(action_mode="xvla_ee6d", max_substeps=10)
    ctx = adapter.get_eval_context()
    assert ctx["benchmark"] == "vlabench"
    assert ctx["max_substeps"] == 10
    assert adapter.action_space == "vlabench_ee"


def test_make_policy_chunk_fn_uses_predict_action_with_episode_ctx() -> None:
    """_make_policy_chunk_fn must call PolicyClient.predict_action(**payload) with episode_id/step."""
    from loongforge.evaluation.embodied.orchestrator.runners.vlabench_runner import _make_policy_chunk_fn

    captured: dict = {}

    class _FakeBuilder:
        def build(self, canonical_obs, ctx):
            captured["builder_ctx"] = dict(ctx)
            return {"images": [], "instructions": [canonical_obs["instruction"]]}

    class _FakeClient:
        def predict_action(self, **payload):
            captured["rpc_payload"] = dict(payload)
            return {"ok": True, "data": {"actions": np.zeros((5, 7), dtype=np.float32)}}

    req = _make_policy_chunk_fn(
        _FakeClient(),
        _FakeBuilder(),
        lambda arr, _ctx: arr,
        episode_id="vlabench__track_1__select_fruit__ep0003",
        disable_action_cache=False,
        return_action_chunk=True,
    )
    chunk, latency_ms = req({"instruction": "Pick banana"}, {"step": 15, "benchmark_name": "vlabench"})
    assert chunk.shape == (5, 7)
    assert latency_ms >= 0.0
    assert captured["builder_ctx"]["episode_id"] == "vlabench__track_1__select_fruit__ep0003"
    assert captured["builder_ctx"]["episode_step"] == 15
    assert captured["rpc_payload"]["episode_id"] == "vlabench__track_1__select_fruit__ep0003"
    assert captured["rpc_payload"]["episode_step"] == 15
    assert captured["rpc_payload"]["return_action_chunk"] is True
    assert captured["rpc_payload"]["disable_action_cache"] is False


def test_vlabench_apply_config_maps_cuda_visible_devices() -> None:
    """_apply_config must map coordinator-assigned run.cuda_visible_devices for EGL pinning."""
    from loongforge.evaluation.embodied.orchestrator.runners import vlabench_runner

    args = vlabench_runner.build_argparser().parse_args([])
    cfg = {
        "benchmark": {"name": "vlabench", "task_name": "select_fruit"},
        "server": {"host": "127.0.0.1", "port": 6100},
        "run": {"cuda_visible_devices": "5"},
    }
    args = vlabench_runner._apply_config(args, cfg)
    assert args.cuda_visible_devices == "5"


def test_resolve_task_max_episode_length_and_lpt_cost(tmp_path: Path) -> None:
    """0 override reads per-task max_episode_length from task_config.json and orders LPT shards."""
    from loongforge.evaluation.embodied.adapters.vlabench import resolve_task_max_episode_length
    from loongforge.evaluation.embodied.orchestrator.runners.vlabench.planning import plan_vlabench

    cfg_dir = tmp_path / "configs"
    track_dir = cfg_dir / "evaluation" / "tracks"
    track_dir.mkdir(parents=True)
    (cfg_dir / "task_config.json").write_text(
        json.dumps(
            {
                "add_condiment_series": {"evaluation": {"max_episode_length": 300}},
                "select_painting_series": {"evaluation": {"max_episode_length": 100}},
                "select_poker_series": {"evaluation": {"max_episode_length": 100}},
                "select_book_series": {},
            }
        ),
        encoding="utf-8",
    )
    (track_dir / "track_1_in_distribution.json").write_text(
        json.dumps(
            {
                "select_poker": [{"id": i} for i in range(5)],
                "select_book": [{"id": i} for i in range(5)],
                "add_condiment": [{"id": i} for i in range(5)],
            }
        ),
        encoding="utf-8",
    )

    assert resolve_task_max_episode_length("add_condiment", vlabench_root=str(tmp_path)) == 300
    assert resolve_task_max_episode_length("select_painting", vlabench_root=str(tmp_path)) == 100
    assert resolve_task_max_episode_length("select_poker", vlabench_root=str(tmp_path)) == 100
    assert resolve_task_max_episode_length("select_book", vlabench_root=str(tmp_path)) == 200
    assert (
        resolve_task_max_episode_length("add_condiment", vlabench_root=str(tmp_path), max_steps_override=150)
        == 150
    )

    shards = plan_vlabench(
        {
            "benchmark": {
                "name": "vlabench",
                "track": "track_1_in_distribution",
                "episodes_per_task": 5,
                "episodes_per_chunk": 5,
                "max_steps": 0,
                "plan_order": "lpt_long",
                "vlabench_root": str(tmp_path),
            },
        },
        total_workers=4,
    )
    ordered_tasks = [s["overrides"]["benchmark"]["task_name"] for s in shards]
    assert ordered_tasks == ["add_condiment", "select_book", "select_poker"]


def test_vlabench_report_valid_vs_all_denominators() -> None:
    """summarize_vlabench reports both strict all-episode and Evaluator valid-episode metrics."""
    records = [
        {
            "episode_id": "ep0",
            "track": "track_1_in_distribution",
            "task_name": "select_book",
            "success": True,
            "intention_score": 1.0,
            "progress_score": 1.0,
            "error": "",
        },
        {
            "episode_id": "ep1",
            "track": "track_1_in_distribution",
            "task_name": "select_book",
            "success": False,
            "intention_score": 0.5,
            "progress_score": 0.5,
            "error": "",
        },
        {
            "episode_id": "ep2",
            "track": "track_1_in_distribution",
            "task_name": "select_book",
            "success": False,
            "intention_score": 0.0,
            "progress_score": 0.0,
            "error": "PhysicsError: mjWARN_BADQACC",
        },
    ]
    summary = summarize_vlabench(records)
    assert summary["episodes"] == 3
    assert summary["valid_episodes"] == 2
    assert summary["errors"] == 1
    assert summary["overall_macro_success_rate"] == pytest.approx(1.0 / 3.0)
    assert summary["overall_macro_valid_success_rate"] == pytest.approx(0.5)
    assert summary["overall_macro_progress_score"] == pytest.approx(0.5)
    assert summary["overall_macro_valid_progress_score"] == pytest.approx(0.75)
    assert summary["overall_micro_valid_success_rate"] == pytest.approx(0.5)


def test_vlabench_run_from_config_dispatches_single_and_multi_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_from_config dispatches single-task directly and aggregates multi-task runs."""
    from loongforge.evaluation.embodied.orchestrator.runners import vlabench_runner

    track_dir = tmp_path / "configs" / "evaluation" / "tracks"
    track_dir.mkdir(parents=True)
    (track_dir / "track_1_in_distribution.json").write_text(
        json.dumps({"select_book": [{"id": 0}], "select_fruit": [{"id": 0}, {"id": 1}]}),
        encoding="utf-8",
    )

    seen = []

    def _fake_run_eval(args):
        seen.append((args.track, args.task_name, args.episodes_per_task))
        return {"episodes": args.episodes_per_task, "successes": 1, "success_rate": 1.0 / args.episodes_per_task}

    monkeypatch.setattr(vlabench_runner, "run_evaluation", _fake_run_eval)

    res = vlabench_runner.run_from_config(
        {
            "benchmark": {
                "name": "vlabench",
                "track": "track_1_in_distribution",
                "episodes_per_task": 5,
                "vlabench_root": str(tmp_path),
            },
            "server": {"host": "127.0.0.1", "port": 6100},
            "run": {"output_dir": str(tmp_path / "out")},
        }
    )
    assert seen == [
        ("track_1_in_distribution", "select_book", 1),
        ("track_1_in_distribution", "select_fruit", 2),
    ]
    assert res["episodes"] == 3
    assert res["successes"] == 2

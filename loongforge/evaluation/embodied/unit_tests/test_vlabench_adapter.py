# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for VLABench adapter, payload builders, planner, runner, and report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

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
def test_xvla_ee6d_vlabench_non_identity_rotation_interleaved() -> None:
    """_encode_ee6d_vlabench reuses interleaved row-major rot6d, not LIBERO column-major."""
    from scipy.spatial.transform import Rotation

    from loongforge.evaluation.embodied.payload_builders.xvla import XVLAPayloadBuilder

    rot = Rotation.from_euler("xyz", [0.4, -0.7, 1.1])
    quat_xyzw = rot.as_quat()
    mat = rot.as_matrix()
    expected_interleaved = mat[:, :2].reshape(6).astype(np.float32)
    wrong_col_major = np.concatenate([mat[:, 0], mat[:, 1]]).astype(np.float32)
    assert not np.allclose(expected_interleaved, wrong_col_major)

    builder = XVLAPayloadBuilder(
        yaml_model={"state_encoding": "ee6d_vlabench", "view_layout": "vlabench", "domain_id": 8}
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    payload = builder.build(
        {
            "images": {"primary": img, "right": img, "wrist": img},
            "instruction": "pick object",
            "state_raw": {
                "ee_state": np.concatenate([[0.25, -0.15, 0.98], quat_xyzw, [0.0]]),
                "robot_frame": np.array([0.0, -0.4, 0.78]),
            },
        },
        {"benchmark_name": "vlabench"},
    )
    np.testing.assert_allclose(payload["state"][:3], np.array([0.25, 0.25, 0.20], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(payload["state"][3:9], expected_interleaved, atol=1e-6)
    assert float(payload["state"][9]) == 0.0
    assert np.all(payload["state"][10:] == 0.0)


def test_vlabench_view_layout_missing_view_raises() -> None:
    """Both Pi0.5 and X-VLA VLABench layouts raise clearly when a required view is missing."""
    from loongforge.evaluation.embodied.payload_builders.pi05 import Pi05PayloadBuilder
    from loongforge.evaluation.embodied.payload_builders.xvla import XVLAPayloadBuilder

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    obs = {"images": {"primary": img, "wrist": img}, "instruction": "pick"}

    pi_builder = Pi05PayloadBuilder(yaml_model={"view_layout": "vlabench"})
    with pytest.raises(ValueError, match="missing.*right"):
        pi_builder.build(obs, {"benchmark_name": "vlabench"})

    xvla_builder = XVLAPayloadBuilder(yaml_model={"view_layout": "vlabench"})
    with pytest.raises(ValueError, match="missing.*right"):
        xvla_builder.build(obs, {"benchmark_name": "vlabench"})


def test_xvla_image_processor_use_fast_isolated_to_explicit_eval_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default XVLAImageProcessorCore omits use_fast; explicit False passes it without swallowing TypeError."""
    import torch

    from loongforge.evaluation.embodied.servers.eval_server_config import parse_eval_server_config
    from loongforge.models.embodied.xvla import xvla_processor

    calls = []

    class _DummyProc:
        def __call__(self, pil_images, return_tensors="pt"):
            return {"pixel_values": torch.zeros((len(pil_images), 3, 4, 4), dtype=torch.float32)}

    def _fake_from_pretrained(path, **kwargs):
        calls.append((path, dict(kwargs)))
        return _DummyProc()

    monkeypatch.setattr(xvla_processor.AutoImageProcessor, "from_pretrained", _fake_from_pretrained)

    # 1. Default (training & non-VLABench eval): use_fast MUST NOT be passed at all.
    core_default = xvla_processor.XVLAImageProcessorCore(tokenizer_path="/dummy/ckpt", num_views=3)
    _ = core_default.image_processor
    assert len(calls) == 1
    assert "use_fast" not in calls[-1][1]

    # 2. Explicit False (VLABench eval): passes use_fast=False.
    core_slow = xvla_processor.XVLAImageProcessorCore(
        tokenizer_path="/dummy/ckpt", num_views=3, use_fast=False
    )
    _ = core_slow.image_processor
    assert len(calls) == 2
    assert calls[-1][1]["use_fast"] is False

    # 3. Non-bool use_fast fails immediately.
    with pytest.raises(TypeError, match="use_fast must be bool or None"):
        xvla_processor.XVLAImageProcessorCore(tokenizer_path="/dummy/ckpt", use_fast="false")  # type: ignore[arg-type]

    # 4. TypeError from AutoImageProcessor.from_pretrained must NOT be silently swallowed.
    def _raise_type_error(path, **kwargs):
        raise TypeError("unexpected keyword argument 'use_fast'")

    monkeypatch.setattr(xvla_processor.AutoImageProcessor, "from_pretrained", _raise_type_error)
    core_fail = xvla_processor.XVLAImageProcessorCore(
        tokenizer_path="/dummy/ckpt", num_views=3, use_fast=False
    )
    with pytest.raises(TypeError, match="use_fast"):
        _ = core_fail.image_processor

    # 5. EvalServerArgs config parsing: default None vs VLABench YAMLs False.
    generic_yaml = tmp_path / "generic_xvla.yaml"
    generic_yaml.write_text(
        "model:\n  model_type: xvla\nserver:\n  host: 127.0.0.1\n",
        encoding="utf-8",
    )
    generic_args, _ = parse_eval_server_config(str(generic_yaml))
    assert generic_args.eval_image_processor_use_fast is None

    repo_root = Path(__file__).resolve().parents[4]
    for rel in (
        "examples/xvla/eval/configs/vlabench/smoke.yaml",
        "examples/xvla/eval/configs/vlabench/vlabench_4tracks.yaml",
    ):
        vla_args, _ = parse_eval_server_config(str(repo_root / rel))
        assert vla_args.eval_image_processor_use_fast is False


def test_xvla_factory_wires_image_processor_use_fast_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """XVLAModelFactory leaves _image_transform unset by default and sets use_fast=False when configured."""
    import torch

    from loongforge.evaluation.embodied.factories import xvla_factory
    from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs
    from loongforge.models.embodied.xvla.model_configuration_xvla import XvlaModelConfig
    from loongforge.models.embodied.xvla.xvla_processor import XVLAImageProcessorCore

    class _FakeModel(torch.nn.Module):
        def predict_action(self, *args, **kwargs):
            return np.zeros((1, 30, 20), dtype=np.float32)

    monkeypatch.setattr(xvla_factory, "build_model", lambda cfg: _FakeModel())

    cfg = XvlaModelConfig()
    default_args = EvalServerArgs(
        model_type="xvla",
        tokenizer_path="/dummy/ckpt",
        device="cpu",
        random_init=True,
        use_bf16=False,
    )
    spec_default = xvla_factory.XVLAModelFactory.build(cfg, default_args)
    assert getattr(spec_default.model, "_image_transform", None) is None

    slow_args = EvalServerArgs(
        model_type="xvla",
        tokenizer_path="/dummy/ckpt",
        device="cpu",
        random_init=True,
        use_bf16=False,
        eval_image_processor_use_fast=False,
    )
    spec_slow = xvla_factory.XVLAModelFactory.build(cfg, slow_args)
    tf = getattr(spec_slow.model, "_image_transform", None)
    assert isinstance(tf, XVLAImageProcessorCore)
    assert tf.use_fast is False


def test_resolve_task_max_episode_length_errors_on_corrupt_json_and_warns_on_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Corrupted task_config.json raises loudly; missing entries log a warning with fallback value."""
    import logging

    from loongforge.evaluation.embodied.adapters.vlabench import resolve_task_max_episode_length

    bad_root = tmp_path / "bad"
    (bad_root / "configs").mkdir(parents=True)
    (bad_root / "configs" / "task_config.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        resolve_task_max_episode_length("add_condiment", vlabench_root=str(bad_root))

    list_root = tmp_path / "non_dict"
    (list_root / "configs").mkdir(parents=True)
    (list_root / "configs" / "task_config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        resolve_task_max_episode_length("add_condiment", vlabench_root=str(list_root))

    empty_root = tmp_path / "missing_cfg"
    empty_root.mkdir()
    with caplog.at_level(logging.WARNING):
        val = resolve_task_max_episode_length("select_book", vlabench_root=str(empty_root))
    assert val == 200
    assert any("select_book" in rec.message and "200" in rec.message for rec in caplog.records)


def test_vlabench_runner_rpc_error_vs_physics_error_vs_video_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RPC/code errors propagate (never masked as ok=True); only dm_control PhysicsError skips; video failure keeps score."""
    import sys
    import types

    from loongforge.evaluation.embodied.orchestrator import validation
    from loongforge.evaluation.embodied.orchestrator.runners import vlabench_runner

    # Fake VLABench package so run_evaluation executes offline without MuJoCo.
    PhysicsError = type("PhysicsError", (RuntimeError,), {"__module__": "dm_control.rl.control"})

    class _FakeEnv:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def reset(self) -> None:
            if self.mode == "physics_reset":
                raise PhysicsError("Physics state is invalid. Warning(s) raised: mjWARN_BADQACC")

        def get_robot_frame_position(self) -> np.ndarray:
            return np.array([0.0, -0.4, 0.78], dtype=np.float64)

        def get_intention_score(self, threshold: float = 0.1) -> float:
            return 1.0

        def get_task_progress(self) -> float:
            return 1.0

        def close(self) -> None:
            pass

    state = {"env_mode": "ok", "ep_res_mode": "ok"}

    def _fake_load_env(task_name, **kwargs):
        return _FakeEnv(state["env_mode"])

    fake_vlabench = types.ModuleType("VLABench")
    fake_envs = types.ModuleType("VLABench.envs")
    fake_envs.load_env = _fake_load_env
    fake_robots = types.ModuleType("VLABench.robots")
    fake_tasks = types.ModuleType("VLABench.tasks")
    monkeypatch.setitem(sys.modules, "VLABench", fake_vlabench)
    monkeypatch.setitem(sys.modules, "VLABench.envs", fake_envs)
    monkeypatch.setitem(sys.modules, "VLABench.robots", fake_robots)
    monkeypatch.setitem(sys.modules, "VLABench.tasks", fake_tasks)

    class _DummyBuilder:
        def reset(self, ep_id: str) -> None:
            pass

        def build(self, obs, ctx):
            return {"images": [], "instruction": "pick"}

    class _DummyDecoder:
        def reset(self) -> None:
            pass

        def __call__(self, arr, ctx):
            return arr

    monkeypatch.setattr(
        vlabench_runner._common,
        "build_policy_stack",
        lambda args, adapter: (_DummyBuilder(), "vlabench_ee", _DummyDecoder()),
    )

    def _fake_run_ep(env, **kwargs):
        if state["ep_res_mode"] == "decode_value_error":
            raise ValueError("bad action shape")
        return {
            "success": True,
            "steps": 5,
            "intention_score": 1.0,
            "progress_score": 1.0,
            "wall_time_sec": 0.2,
            "render_calls": 1,
            "policy_calls": 1,
            "avg_policy_latency_ms": 12.5,
            "frames": [np.zeros((4, 8, 8, 3), dtype=np.uint8)],
        }

    monkeypatch.setattr(vlabench_runner, "run_single_episode", _fake_run_ep)

    def _base_args(out_dir: Path, *, max_retries: int = 0, save_video: bool = False):
        args = vlabench_runner.build_argparser().parse_args([])
        args.task_name = "select_book"
        args.episodes_per_task = 1
        args.max_steps = 20
        args.max_retries = max_retries
        args.save_video = save_video
        args.output_dir = str(out_dir)
        args.raw_config = {"model": {"model_type": "pi05"}}
        return args

    # Case 1: client.reset raises request_id mismatch -> retries once, raises, writes zero records.
    mismatch_attempts = {"n": 0}

    class _MismatchClient:
        def __init__(self, **kwargs) -> None:
            pass

        def reset(self, ep_id: str):
            mismatch_attempts["n"] += 1
            raise RuntimeError("request_id mismatch: sent a, got b")

        def close(self) -> None:
            pass

    monkeypatch.setattr(vlabench_runner, "PolicyClient", _MismatchClient)
    out_rpc_root = tmp_path / "rpc_fail"
    out_rpc_worker = out_rpc_root / "worker_0"
    with pytest.raises(vlabench_runner.PolicyRPCError, match="request_id mismatch"):
        vlabench_runner.run_evaluation(_base_args(out_rpc_worker, max_retries=1))
    assert mismatch_attempts["n"] == 2
    assert load_records(out_rpc_worker) == []
    actual_records = validation.read_unit_records(out_rpc_root, 0)
    assert actual_records == []
    rep = validation.validate({"s0": 1}, ["s0"], [actual_records])
    assert rep["ok"] is False
    assert rep["missing"] == 1

    # Case 2: client.reset returns ok=False on attempt 0, ok=True on retry -> recovers cleanly.
    reset_calls = {"n": 0}

    class _FlakyResetClient:
        def __init__(self, **kwargs) -> None:
            pass

        def reset(self, ep_id: str):
            reset_calls["n"] += 1
            if reset_calls["n"] == 1:
                return {"ok": False, "error": {"message": "transient reset error"}}
            return {"ok": True}

        def close(self) -> None:
            pass

    monkeypatch.setattr(vlabench_runner, "PolicyClient", _FlakyResetClient)
    out_retry = tmp_path / "rpc_retry"
    res_retry = vlabench_runner.run_evaluation(_base_args(out_retry, max_retries=1))
    assert reset_calls["n"] == 2
    assert res_retry["successes"] == 1

    # Case 3: code/decode ValueError propagates immediately (never downgraded to sim failure).
    class _OkClient:
        def __init__(self, **kwargs) -> None:
            pass

        def reset(self, ep_id: str):
            return {"ok": True}

        def close(self) -> None:
            pass

    monkeypatch.setattr(vlabench_runner, "PolicyClient", _OkClient)
    state["ep_res_mode"] = "decode_value_error"
    with pytest.raises(ValueError, match="bad action shape"):
        vlabench_runner.run_evaluation(_base_args(tmp_path / "val_err", max_retries=2))
    state["ep_res_mode"] = "ok"

    # Case 4: dm_control PhysicsError is recorded as failure_reason="physics_error" (not "unknown").
    state["env_mode"] = "physics_reset"
    out_phys = tmp_path / "phys_err"
    res_phys = vlabench_runner.run_evaluation(_base_args(out_phys, max_retries=1))
    assert res_phys["episodes"] == 1
    assert res_phys["successes"] == 0
    recs_phys = load_records(out_phys)
    assert len(recs_phys) == 1
    assert recs_phys[0]["failure_reason"] == "physics_error"
    assert recs_phys[0]["error"].startswith("PhysicsError:")
    val_phys = validation.validate({"s0": 1}, ["s0"], [recs_phys])
    assert val_phys["ok"] is True
    assert val_phys["failures"] == {"physics_error": 1}
    state["env_mode"] = "ok"

    # Case 5: video write failure logs warning and preserves computed episode score.
    fake_mediapy = types.ModuleType("mediapy")

    def _boom_video(*args, **kwargs):
        raise OSError("ffmpeg write failed")

    fake_mediapy.write_video = _boom_video
    monkeypatch.setitem(sys.modules, "mediapy", fake_mediapy)
    out_vid = tmp_path / "vid_fail"
    res_vid = vlabench_runner.run_evaluation(_base_args(out_vid, save_video=True))
    assert res_vid["episodes"] == 1
    assert res_vid["successes"] == 1
    recs_vid = load_records(out_vid)
    assert recs_vid[0]["success"] is True
    assert recs_vid[0]["progress_score"] == 1.0


def test_vlabench_serial_and_parallel_episode_id_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Serial run_from_config and parallel plan_vlabench resolve identical episode_id sets even with tracks+task_name."""
    from loongforge.evaluation.embodied.orchestrator.runners import vlabench_runner
    from loongforge.evaluation.embodied.orchestrator.runners.vlabench.planning import plan_vlabench

    track_dir = tmp_path / "configs" / "evaluation" / "tracks"
    track_dir.mkdir(parents=True)
    for tname in ("track_a", "track_b"):
        (track_dir / f"{tname}.json").write_text(
            json.dumps({"select_book": [{"id": i} for i in range(5)], "select_fruit": [{"id": i} for i in range(5)]}),
            encoding="utf-8",
        )

    cfg = {
        "benchmark": {
            "name": "vlabench",
            "tracks": ["track_a", "track_b"],
            "task_name": "select_book",
            "episode_offset": 1,
            "episodes_per_task": 2,
            "episodes_per_chunk": 1,
            "max_steps": 200,
            "vlabench_root": str(tmp_path),
        },
        "server": {"host": "127.0.0.1", "port": 6100},
        "run": {"output_dir": str(tmp_path / "out")},
    }

    shards = plan_vlabench(cfg, total_workers=4)
    parallel_ids = set()
    for s in shards:
        ov = s["overrides"]["benchmark"]
        for i in range(ov["episodes_per_task"]):
            parallel_ids.add(vlabench_runner._episode_id(ov["track"], ov["task_name"], ov["episode_offset"] + i))

    serial_ids = set()

    def _fake_run_eval(args):
        for i in range(args.episodes_per_task):
            serial_ids.add(vlabench_runner._episode_id(args.track, args.task_name, args.episode_offset + i))
        return {"episodes": args.episodes_per_task, "successes": 0, "success_rate": 0.0}

    monkeypatch.setattr(vlabench_runner, "run_evaluation", _fake_run_eval)
    vlabench_runner.run_from_config(cfg)

    expected = {
        "vlabench__track_a__select_book__ep0001",
        "vlabench__track_a__select_book__ep0002",
        "vlabench__track_b__select_book__ep0001",
        "vlabench__track_b__select_book__ep0002",
    }
    assert parallel_ids == expected
    assert serial_ids == expected


def test_vlabench_public_results_csv_and_completed_keys_multi_task(tmp_path: Path) -> None:
    """Two tasks in one track keep distinct task_ids in metrics/results.py and resume keys."""
    from loongforge.evaluation.embodied.metrics.results import (
        completed_episode_keys,
        summarize_records,
        write_summary_csv,
    )
    from loongforge.evaluation.embodied.orchestrator.runners.vlabench.planning import resolve_vlabench_task_id
    from loongforge.evaluation.embodied.orchestrator.runners.vlabench_runner import _build_episode_record

    track_tasks = ["select_book", "select_fruit"]
    r0 = _build_episode_record(
        episode_id="vlabench__track_1__select_book__ep0000",
        track="track_1_in_distribution",
        task_id=resolve_vlabench_task_id("select_book", track_tasks=track_tasks),
        task_name="select_book",
        episode_idx=0,
        success=True,
        max_steps=200,
        action_mode="openpi_delta_ee",
        steps=40,
        avg_policy_latency_ms=25.0,
        avg_inference_latency_ms=18.0,
    )
    r1 = _build_episode_record(
        episode_id="vlabench__track_1__select_fruit__ep0000",
        track="track_1_in_distribution",
        task_id=resolve_vlabench_task_id("select_fruit", track_tasks=track_tasks),
        task_name="select_fruit",
        episode_idx=0,
        success=False,
        max_steps=200,
        action_mode="openpi_delta_ee",
        steps=200,
        avg_policy_latency_ms=30.0,
        avg_inference_latency_ms=20.0,
    )

    rows = summarize_records([r0, r1])
    assert len(rows) == 2
    assert [row["task_id"] for row in rows] == [0, 1]
    assert rows[0]["avg_inference_latency_ms"] == pytest.approx(18.0)
    assert rows[0]["avg_e2e_latency_ms"] == pytest.approx(25.0)
    assert rows[1]["failure_reasons"] == "not_successful_within_max_steps:1"

    keys = completed_episode_keys([r0, r1])
    assert keys == {
        ("vlabench", "track_1_in_distribution", 0, 0),
        ("vlabench", "track_1_in_distribution", 1, 0),
    }
    write_summary_csv(tmp_path / "summary.csv", [r0, r1])
    assert (tmp_path / "summary.csv").is_file()


def test_vlabench_report_numeric_worker_order_and_first_k_episodes(tmp_path: Path) -> None:
    """load_records sorts worker_* numerically (worker_10 overrides worker_9) and supports first_k_episodes."""
    # Stale root record + failed worker_9 + repaired succeeded worker_10
    (tmp_path / "results.jsonl").write_text(
        json.dumps({"episode_id": "ep0", "track": "t1", "task_name": "select_book", "episode_idx": 0, "success": False, "progress_score": 0.0, "error": "stale"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "worker_9").mkdir()
    (tmp_path / "worker_9" / "results.jsonl").write_text(
        json.dumps({"episode_id": "ep0", "track": "t1", "task_name": "select_book", "episode_idx": 0, "success": False, "progress_score": 0.0, "error": "PhysicsError: bad"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "worker_10").mkdir()
    (tmp_path / "worker_10" / "results.jsonl").write_text(
        json.dumps({"episode_id": "ep0", "track": "t1", "task_name": "select_book", "episode_idx": 0, "success": True, "progress_score": 1.0, "intention_score": 1.0, "error": ""}) + "\n"
        + json.dumps({"episode_id": "ep10", "track": "t1", "task_name": "select_book", "episode_idx": 10, "success": False, "progress_score": 0.0, "intention_score": 0.0, "error": ""}) + "\n",
        encoding="utf-8",
    )

    loaded = load_records(tmp_path)
    by_id = {r["episode_id"]: r for r in loaded}
    assert by_id["ep0"]["success"] is True
    assert by_id["ep0"]["error"] == ""

    full_sum = summarize_vlabench(loaded)
    assert full_sum["episodes"] == 2
    assert full_sum["overall_macro_valid_progress_score"] == pytest.approx(0.5)

    first10_sum = summarize_vlabench(loaded, first_k_episodes=10)
    assert first10_sum["episodes"] == 1
    assert first10_sum["overall_macro_valid_progress_score"] == pytest.approx(1.0)
def test_xvla_training_encode_image_transform_preserves_default_and_preencoded_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training XVLAEncodeImageTransform keeps default from_pretrained (no use_fast) and skips pre-encoded samples."""
    torch = pytest.importorskip("torch")
    try:
        from loongforge.data.embodied.xvla.transforms.xvla_transform import XVLAEncodeImageTransform
    except ImportError as exc:
        pytest.skip(f"training transform optional dep missing: {exc}")
    from loongforge.models.embodied.xvla import xvla_processor

    calls = []

    class _DummyProc:
        def __call__(self, pil_images, return_tensors="pt"):
            return {"pixel_values": torch.ones((len(pil_images), 3, 4, 4), dtype=torch.float32)}

    def _fake_from_pretrained(path, **kwargs):
        calls.append(dict(kwargs))
        return _DummyProc()

    monkeypatch.setattr(xvla_processor.AutoImageProcessor, "from_pretrained", _fake_from_pretrained)

    tf = XVLAEncodeImageTransform(tokenizer_path="/dummy/ckpt", num_views=3)

    # 1. Pre-encoded HDF5 sample with image_input already present -> complete no-op, processor not loaded.
    pre_tensor = torch.full((3, 3, 4, 4), 7.0)
    pre_sample = {"image_input": pre_tensor, "image_mask": torch.ones(3, dtype=torch.bool)}
    out_pre = tf.apply(pre_sample)
    assert out_pre["image_input"] is pre_tensor
    assert len(calls) == 0

    # 2. Raw-image training sample -> loads processor WITHOUT passing use_fast.
    raw_sample = {
        "observation.images.cam0": np.zeros((16, 16, 3), dtype=np.uint8),
        "observation.images.cam1": np.zeros((16, 16, 3), dtype=np.uint8),
    }
    out_raw = tf.apply(raw_sample)
    assert len(calls) == 1
    assert "use_fast" not in calls[0]
    assert out_raw["image_input"].shape == (3, 3, 4, 4)
    assert out_raw["image_mask"].tolist() == [True, True, False]
def test_vlabench_runner_explicit_connect_and_policy_call_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """server.connect_timeout_sec and timeouts.policy_call_ms bound real PolicyClient connect/reset/infer."""
    import sys
    import types

    from loongforge.evaluation.embodied.orchestrator.runners import vlabench_runner
    from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
    from loongforge.evaluation.embodied.transport import client as client_mod
    from loongforge.evaluation.embodied.transport import msgpack_numpy

    # Fake VLABench env with 1-step episode that issues one real PolicyClient reset + infer.
    class _FakeEnv:
        def reset(self) -> None:
            pass

        def get_robot_frame_position(self) -> np.ndarray:
            return np.array([0.0, -0.4, 0.78], dtype=np.float64)

        def get_intention_score(self, threshold: float = 0.1) -> float:
            return 1.0

        def get_task_progress(self) -> float:
            return 1.0

        def close(self) -> None:
            pass

    fake_vlabench = types.ModuleType("VLABench")
    fake_envs = types.ModuleType("VLABench.envs")
    fake_envs.load_env = lambda task_name, **kwargs: _FakeEnv()
    monkeypatch.setitem(sys.modules, "VLABench", fake_vlabench)
    monkeypatch.setitem(sys.modules, "VLABench.envs", fake_envs)
    monkeypatch.setitem(sys.modules, "VLABench.robots", types.ModuleType("VLABench.robots"))
    monkeypatch.setitem(sys.modules, "VLABench.tasks", types.ModuleType("VLABench.tasks"))

    class _DummyBuilder:
        def reset(self, ep_id: str) -> None:
            pass

        def build(self, obs, ctx):
            return {"images": [], "instruction": "pick"}

    class _DummyDecoder:
        def reset(self) -> None:
            pass

        def __call__(self, arr, ctx):
            return arr

    monkeypatch.setattr(
        vlabench_runner._common,
        "build_policy_stack",
        lambda args, adapter: (_DummyBuilder(), "vlabench_ee", _DummyDecoder()),
    )

    def _run_one_infer_ep(env, *, request_chunk_fn, **kwargs):
        chunk, latency_ms = request_chunk_fn({"instruction": "pick"}, {"step": 0, "benchmark_name": "vlabench"})
        assert chunk.shape == (1, 7)
        return {
            "success": True,
            "steps": 1,
            "intention_score": 1.0,
            "progress_score": 1.0,
            "wall_time_sec": 0.05,
            "render_calls": 1,
            "policy_calls": 1,
            "avg_policy_latency_ms": latency_ms,
            "frames": [],
        }

    monkeypatch.setattr(vlabench_runner, "run_single_episode", _run_one_infer_ep)

    # Simulate delayed WebSocket replies (100ms) against real PolicyClient + 20ms policy_call_ms + 2s connect_timeout_sec.
    trace: Dict[str, Any] = {
        "open_timeouts": [],
        "recv_timeouts": [],
        "delay_types": {"reset": 0.1, "infer": 0.1},
        "conn_count": 0,
        "fail_first_infer_only": False,
    }

    class _FakeWS:
        def __init__(self, conn_idx: int) -> None:
            self.conn_idx = conn_idx
            self._handshake_sent = False
            self._last_msg: Optional[Dict[str, Any]] = None
            self.closed = False

        def send(self, data: bytes) -> None:
            self._last_msg = msgpack_numpy.unpackb(data)

        def recv(self, timeout: Optional[float] = None) -> bytes:
            if not self._handshake_sent:
                self._handshake_sent = True
                assert timeout is not None and timeout <= 2.0
                return msgpack_numpy.packb({"protocol_version": PROTOCOL_VERSION})
            assert self._last_msg is not None
            msg_type = self._last_msg["type"]
            req_id = self._last_msg["request_id"]
            trace["recv_timeouts"].append((msg_type, timeout))

            simulated_delay = trace["delay_types"].get(msg_type, 0.0)
            if trace["fail_first_infer_only"] and msg_type == "infer" and self.conn_idx > 1:
                simulated_delay = 0.0
            if timeout is not None and simulated_delay > timeout:
                raise TimeoutError(f"simulated {msg_type} reply delay {simulated_delay}s > {timeout}s")

            if msg_type == "reset":
                return msgpack_numpy.packb({"ok": True, "request_id": req_id, "data": {}})
            return msgpack_numpy.packb(
                {
                    "ok": True,
                    "request_id": req_id,
                    "data": {
                        "actions": np.zeros((1, 7), dtype=np.float32),
                        "inference_latency_ms": 5.0,
                    },
                }
            )

        def close(self) -> None:
            self.closed = True

    def _fake_ws_connect(uri, *, open_timeout=None, **kwargs):
        trace["conn_count"] += 1
        trace["open_timeouts"].append(open_timeout)
        return _FakeWS(trace["conn_count"])

    monkeypatch.setattr(client_mod.websockets.sync.client, "connect", _fake_ws_connect)

    def _build_args(out_dir: Path, max_retries: int = 1):
        cfg = {
            "benchmark": {"name": "vlabench", "task_name": "select_book", "episodes_per_task": 1, "max_steps": 10},
            "server": {"host": "127.0.0.1", "port": 6100, "connect_timeout_sec": 2},
            "timeouts": {"policy_call_ms": 20},
            "run": {"output_dir": str(out_dir), "max_retries": max_retries},
            "model": {"model_type": "pi05"},
        }
        args = vlabench_runner.build_argparser().parse_args([])
        args = vlabench_runner._apply_config(args, cfg)
        args.raw_config = cfg
        return args

    # Scenario A: 100ms delayed reset against 20ms timeout -> reconnects with connect_timeout_sec=2, exhausts retries, writes 0 records.
    out_exhaust = tmp_path / "timeout_exhaust"
    args_a = _build_args(out_exhaust, max_retries=1)
    assert args_a.server_connect_timeout_sec == pytest.approx(2.0)
    assert args_a.policy_call_timeout_ms == pytest.approx(20.0)
    with pytest.raises(vlabench_runner.PolicyRPCError, match="TimeoutError"):
        vlabench_runner.run_evaluation(args_a)
    assert trace["conn_count"] == 2
    assert all(t is not None and t <= 2.0 for t in trace["open_timeouts"])
    assert trace["recv_timeouts"] == [("reset", pytest.approx(0.02)), ("reset", pytest.approx(0.02))]
    assert load_records(out_exhaust) == []

    # Scenario B: reset fast, first infer delayed 100ms (>20ms) -> times out, reconnects with 2s timeout, second infer succeeds.
    trace["open_timeouts"].clear()
    trace["recv_timeouts"].clear()
    trace["conn_count"] = 0
    trace["delay_types"] = {"reset": 0.0, "infer": 0.1}
    trace["fail_first_infer_only"] = True
    out_recover = tmp_path / "timeout_recover"
    res = vlabench_runner.run_evaluation(_build_args(out_recover, max_retries=1))
    assert res["episodes"] == 1
    assert res["successes"] == 1
    assert trace["conn_count"] == 2
    assert all(t is not None and t <= 2.0 for t in trace["open_timeouts"])
    assert trace["recv_timeouts"] == [
        ("reset", pytest.approx(0.02)),
        ("infer", pytest.approx(0.02)),
        ("reset", pytest.approx(0.02)),
        ("infer", pytest.approx(0.02)),
    ]
    assert len(load_records(out_recover)) == 1

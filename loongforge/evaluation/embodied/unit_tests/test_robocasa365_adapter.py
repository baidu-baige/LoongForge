# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboCasa365 adapter, payload builders, planning, and reporting."""

from __future__ import annotations

import numpy as np
import pytest

from loongforge.data.embodied.gr00t_n1_6.transforms.utils import (
    EMBODIMENT_STAT_CONFIGS,
    EMBODIMENT_TAG_TO_PROJECTOR_INDEX,
    MODALITY_CONFIGS,
)
from loongforge.evaluation.embodied.action_decoders import IdentityDecoder, build_action_decoder
from loongforge.evaluation.embodied.adapters.robocasa365 import (
    ROBOCASA365_ACTION_DIM,
    ROBOCASA365_TARGET50_SPLITS,
    ROBOCASA365_TARGET50_TASKS,
    ROBOCASA365_TASK_HORIZONS,
    ROBOCASA365_TASK_TO_SPLIT,
    RoboCasa365Adapter,
    convert_action_12d_to_dict,
    get_robocasa365_horizon,
    resolve_robocasa365_tasks,
)
from loongforge.evaluation.embodied.factories.gr00t_n1_6_factory import (
    _STATISTICS_TAG_ALIASES,
    _statistics_for_tag,
)
from loongforge.evaluation.embodied.metrics.robocasa365_report import (
    format_markdown_summary,
    summarize_robocasa365,
)
from loongforge.evaluation.embodied.orchestrator.config import resolve_action_decoder_key
from loongforge.evaluation.embodied.orchestrator.coordinator import GPU_SIM_FAMILIES
from loongforge.evaluation.embodied.orchestrator.planning import (
    benchmark_family,
    plan_shards,
)
from loongforge.evaluation.embodied.payload_builders.gr00t_n1_6 import GrootN1d6PayloadBuilder
from loongforge.evaluation.embodied.payload_builders.pi05 import Pi05PayloadBuilder


def _synthetic_gym_obs() -> dict:
    rng = np.random.default_rng(0)
    return {
        "video.robot0_agentview_left": np.full((256, 256, 3), 10, dtype=np.uint8),
        "video.robot0_agentview_right": np.full((256, 256, 3), 20, dtype=np.uint8),
        "video.robot0_eye_in_hand": np.full((256, 256, 3), 30, dtype=np.uint8),
        "state.end_effector_position_relative": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "state.end_effector_rotation_relative": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "state.gripper_qpos": np.array([0.04, -0.04], dtype=np.float32),
        "state.base_position": np.array([4.0, 5.0, 6.0], dtype=np.float32),
        "state.base_rotation": np.array([0.1, 0.2, 0.3, 0.9], dtype=np.float32),
        "annotation.human.task_description": "open the drawer",
        "unused_extra": rng.normal(size=(2,)).astype(np.float32),
    }


def test_target50_counts_and_horizons():
    assert len(ROBOCASA365_TARGET50_SPLITS["atomic_seen"]) == 18
    assert len(ROBOCASA365_TARGET50_SPLITS["composite_seen"]) == 16
    assert len(ROBOCASA365_TARGET50_SPLITS["composite_unseen"]) == 16
    assert len(ROBOCASA365_TARGET50_TASKS) == 50
    assert len(set(ROBOCASA365_TARGET50_TASKS)) == 50
    assert set(ROBOCASA365_TASK_HORIZONS.keys()) == set(ROBOCASA365_TARGET50_TASKS)
    assert get_robocasa365_horizon("OpenDrawer", fallback_to_pkg=False) == 750
    assert get_robocasa365_horizon("SearingMeat", fallback_to_pkg=False) == 4350
    assert get_robocasa365_horizon("ArrangeBreadBasket", fallback_to_pkg=False) == 4350
    assert resolve_robocasa365_tasks("target50") == list(ROBOCASA365_TARGET50_TASKS)
    assert resolve_robocasa365_tasks("atomic_seen") == list(ROBOCASA365_TARGET50_SPLITS["atomic_seen"])


def test_adapter_obs_and_action_roundtrip():
    adapter = RoboCasa365Adapter(task_name="OpenDrawer", split="pretrain")
    canonical = adapter.obs_to_canonical(_synthetic_gym_obs(), {"episode_id": "ep0", "episode_step": 3})

    assert canonical["instruction"] == "open the drawer"
    assert canonical["images"]["left"].shape == (256, 256, 3)
    assert int(canonical["images"]["left"][0, 0, 0]) == 10
    assert int(canonical["images"]["right"][0, 0, 0]) == 20
    assert int(canonical["images"]["wrist"][0, 0, 0]) == 30
    assert canonical["meta"]["task_split"] == "atomic_seen"

    action_12d = np.arange(ROBOCASA365_ACTION_DIM, dtype=np.float32)
    action_dict = adapter.action_from_canonical({"actions": action_12d})
    assert np.allclose(action_dict["action.end_effector_position"], [0, 1, 2])
    assert np.allclose(action_dict["action.end_effector_rotation"], [3, 4, 5])
    assert np.allclose(action_dict["action.gripper_close"], [6])
    assert np.allclose(action_dict["action.base_motion"], [7, 8, 9, 10])
    assert np.allclose(action_dict["action.control_mode"], [11])

    # 2D chunk input takes first step cleanly
    chunk_dict = convert_action_12d_to_dict(np.stack([action_12d, action_12d + 100.0], axis=0))
    assert np.allclose(chunk_dict["action.end_effector_position"], [0, 1, 2])


def test_groot_n1_6_robocasa365_contract():
    assert EMBODIMENT_TAG_TO_PROJECTOR_INDEX["robocasa365_panda_omron"] == 10
    assert EMBODIMENT_TAG_TO_PROJECTOR_INDEX["robocasa365_panda_omron"] == EMBODIMENT_TAG_TO_PROJECTOR_INDEX["new_embodiment"]
    assert "robocasa365_panda_omron" in MODALITY_CONFIGS
    assert "robocasa365_panda_omron" in EMBODIMENT_STAT_CONFIGS
    assert _STATISTICS_TAG_ALIASES["robocasa365_panda_omron"] == "new_embodiment"

    aliased = _statistics_for_tag({"new_embodiment": {"state": {}, "action": {}}}, "robocasa365_panda_omron")
    assert "robocasa365_panda_omron" in aliased

    adapter = RoboCasa365Adapter(task_name="OpenDrawer")
    canonical = adapter.obs_to_canonical(_synthetic_gym_obs(), {})
    builder = GrootN1d6PayloadBuilder(
        yaml_model={
            "view_layout": "robocasa365_wrist_first",
            "state_encoding": "robocasa365_groot16d",
            "action_encoding": "panda_omron_12d",
            "action_dim": 12,
            "action_horizon": 16,
        }
    )
    payload = builder.build(canonical, {})
    # Camera order: [wrist (30), left (10), right (20)]
    assert [int(img[0, 0, 0]) for img in payload["images"]] == [30, 10, 20]
    # State order: [eef_pos(3), eef_rot(4), gripper_qpos(2), base_pos(3), base_rot(4)]
    expected_state = np.array(
        [1, 2, 3, 0, 0, 0, 1, 0.04, -0.04, 4, 5, 6, 0.1, 0.2, 0.3, 0.9],
        dtype=np.float32,
    )
    assert payload["state"].shape == (16,)
    assert np.allclose(payload["state"], expected_state)
    decoder_key = resolve_action_decoder_key(builder, adapter)
    assert isinstance(build_action_decoder(decoder_key), IdentityDecoder)


def test_pi05_robocasa365_contract():
    adapter = RoboCasa365Adapter(task_name="OpenDrawer")
    canonical = adapter.obs_to_canonical(_synthetic_gym_obs(), {})
    builder = Pi05PayloadBuilder(
        yaml_model={
            "view_layout": "robocasa365",
            "state_encoding": "robocasa365_16d",
            "action_encoding": "panda_omron_12d",
            "action_dim": 12,
            "action_horizon": 50,
            "openpi_image_size": 224,
            "empty_cameras": 0,
        }
    )
    payload = builder.build(canonical, {})
    # Camera order: [left (10), wrist (30), right (20)], resized to 224x224
    assert [img.shape for img in payload["images"]] == [(224, 224, 3)] * 3
    assert [int(img[10, 10, 0]) for img in payload["images"]] == [10, 30, 20]
    assert "image_mask" not in payload
    # State order: [eef_pos(3), eef_rot(4), base_pos(3), base_rot(4), gripper_qpos(2)]
    expected_state = np.array(
        [1, 2, 3, 0, 0, 0, 1, 4, 5, 6, 0.1, 0.2, 0.3, 0.9, 0.04, -0.04],
        dtype=np.float32,
    )
    assert payload["state"].shape == (16,)
    assert np.allclose(payload["state"], expected_state)
    decoder_key = resolve_action_decoder_key(builder, adapter)
    assert isinstance(build_action_decoder(decoder_key), IdentityDecoder)


def test_planning_lpt_and_gpu_family():
    cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": "target50",
            "episodes_per_task": 50,
            "plan_order": "lpt",
        },
        "run": {"seed": 7},
    }
    assert benchmark_family(cfg) == "robocasa365"
    assert "robocasa365" in GPU_SIM_FAMILIES
    shards = plan_shards(cfg, total_workers=8)
    assert len(shards) == 50
    assert sum(s["expected"] for s in shards) == 2500
    # LPT orders longest horizons first (SearingMeat / ArrangeBreadBasket = 4350)
    first_two = {shards[0]["overrides"]["benchmark"]["task_name"], shards[1]["overrides"]["benchmark"]["task_name"]}
    assert first_two == {"SearingMeat", "ArrangeBreadBasket"}
    last_horizon = get_robocasa365_horizon(shards[-1]["overrides"]["benchmark"]["task_name"], fallback_to_pkg=False)
    assert last_horizon == 450


def test_robocasa365_report_aggregation():
    records = []
    official = {}
    for task in ROBOCASA365_TARGET50_TASKS:
        split = ROBOCASA365_TASK_TO_SPLIT[task]
        n_succ = 25 if split == "atomic_seen" else (5 if split == "composite_seen" else 1)
        official[task] = n_succ / 50.0
        for ep in range(50):
            records.append(
                {
                    "episode_id": f"robocasa365/pretrain/{task}/ep={ep}",
                    "env_name": task,
                    "success": int(ep < n_succ),
                    "steps": 100,
                }
            )
    report = summarize_robocasa365(
        records,
        reference_name="groot_n1_6_multitask",
        official_per_task=official,
    )
    assert report["tasks_present"] == 50
    assert report["episodes"] == 2500
    assert pytest.approx(report["splits"]["atomic_seen"]["task_mean_success_rate"]) == 0.50
    assert pytest.approx(report["splits"]["composite_seen"]["task_mean_success_rate"]) == 0.10
    assert pytest.approx(report["splits"]["composite_unseen"]["task_mean_success_rate"]) == 0.02
    assert pytest.approx(report["overall_task_mean"]) == (18 * 0.50 + 16 * 0.10 + 16 * 0.02) / 50.0
    assert pytest.approx(report["paired_official_comparison"]["mean_diff_pp"]) == 0.0
    md = format_markdown_summary(report)
    assert "atomic_seen" in md and "**Overall**" in md


def test_runner_apply_config_propagates_cuda_visible_devices():
    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    args = robocasa365_runner.build_argparser().parse_args([])
    cfg = {
        "benchmark": {
            "name": "robocasa365",
            "task_name": "OpenDrawer",
            "split": "pretrain",
            "episodes_per_task": 5,
            "terminate_on_success": False,
        },
        "server": {"host": "127.0.0.1", "port": 61200},
        "run": {"seed": 7, "cuda_visible_devices": "3", "output_dir": "/tmp/test_rc365"},
    }
    args = robocasa365_runner._apply_config(args, cfg)
    assert args.task_name == "OpenDrawer"
    assert args.episodes_per_task == 5
    assert args.terminate_on_success is False
    assert args.cuda_visible_devices == "3"


def test_groot_payload_builder_formalize_language_switch():
    from loongforge.evaluation.embodied.payload_builders.gr00t_n1_6 import GrootN1d6PayloadBuilder

    img = np.zeros((256, 256, 3), dtype=np.uint8)
    canonical = {
        "images": {"left": img, "right": img, "wrist": img},
        "instruction": "Open the left drawer.",
        "state_raw": {
            "end_effector_position_relative": np.zeros(3, dtype=np.float32),
            "end_effector_rotation_relative": np.array([0, 0, 0, 1], dtype=np.float32),
            "gripper_qpos": np.zeros(2, dtype=np.float32),
            "base_position": np.zeros(3, dtype=np.float32),
            "base_rotation": np.array([0, 0, 0, 1], dtype=np.float32),
        },
    }

    default_builder = GrootN1d6PayloadBuilder(
        yaml_model={
            "view_layout": "robocasa365_wrist_first",
            "state_encoding": "robocasa365_groot16d",
            "action_encoding": "panda_omron_12d",
            "action_dim": 12,
            "action_horizon": 50,
        }
    )
    assert default_builder.build(canonical, {})["instructions"] == ["Open the left drawer."]

    formal_builder = GrootN1d6PayloadBuilder(
        yaml_model={
            "view_layout": "robocasa365_wrist_first",
            "state_encoding": "robocasa365_groot16d",
            "action_encoding": "panda_omron_12d",
            "action_dim": 12,
            "action_horizon": 50,
            "formalize_language": True,
        }
    )
    assert formal_builder.build(canonical, {})["instructions"] == ["open the left drawer"]


def test_groot_n1_6_factory_statistics_tag_alias():
    from loongforge.evaluation.embodied.factories.gr00t_n1_6_factory import _statistics_for_tag

    raw_stats = {"new_embodiment": {"state": {"gripper_qpos": {"mean": [0.0]}}, "action": {}}}
    aliased = _statistics_for_tag(raw_stats, "robocasa365_panda_omron")
    assert "robocasa365_panda_omron" in aliased
    assert aliased["robocasa365_panda_omron"] == raw_stats["new_embodiment"]


def test_write_standard_outputs_incremental_no_duplicates(tmp_path):
    from loongforge.evaluation.embodied.metrics.results import append_jsonl
    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    records = [
        {
            "benchmark": "robocasa365",
            "task_suite": "atomic_seen",
            "task_id": 0,
            "episode_idx": i,
            "episode_id": f"robocasa365/pretrain/OpenDrawer/ep={i}",
            "env_name": "OpenDrawer",
            "success": i % 2,
            "steps": 100 + i,
            "episode_time_sec": 12.5,
        }
        for i in range(3)
    ]
    for rec in records:
        append_jsonl(tmp_path / "results.jsonl", rec)

    robocasa365_runner._write_standard_outputs(str(tmp_path), records, append_results=False)
    lines = (tmp_path / "results.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "suite_summary.csv").exists()


def test_robocasa365_scene_snapshots_roundtrip(tmp_path):
    import random

    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import scene_snapshots

    class _FakeKitchen:
        def __init__(self, seed: int) -> None:
            self.rng = np.random.default_rng(seed)
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _FakeGymEnv:
        def __init__(self, seed: int) -> None:
            self.env = _FakeKitchen(seed)
            self.unwrapped = self
            self.closed = False

        def reset(self):
            return float(self.env.rng.random()), float(np.random.random()), random.random()

        def close(self) -> None:
            self.closed = True

    def _make():
        np.random.seed(7)
        random.seed(7)
        return _FakeGymEnv(7)

    path = scene_snapshots.robocasa365_snapshot_path(tmp_path, "pretrain", "OpenDrawer", 7)
    info = scene_snapshots.dump_robocasa365_snapshots(_make, episodes=5, path=path)
    assert info["episodes"] == 5
    env_rngs, np_states, py_states = scene_snapshots.load_robocasa365_snapshots(path)
    assert len(env_rngs) == len(np_states) == len(py_states) == 5

    # Run sequential resets as reference
    seq_env = _make()
    seq_vals = [seq_env.reset() for _ in range(5)]

    # Jump straight to episode 3 on a fresh env using snapshot[3]
    np.random.seed(999)
    random.seed(999)
    jump_env = _FakeGymEnv(123)
    scene_snapshots.apply_robocasa365_snapshot(jump_env, env_rngs[3], np_states[3], py_states[3])
    assert jump_env.reset() == seq_vals[3]


def test_robocasa365_planning_episode_sharding_and_lpt_long(tmp_path):
    from loongforge.evaluation.embodied.orchestrator import coordinator
    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import (
        planning as robocasa365_planning,
    )

    # Without scene_snapshot_dir under per_task -> 1 shard per task (50 shards)
    unsharded_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": "target50",
            "episodes_per_task": 50,
            "env_seed_mode": "per_task",
            "episodes_per_chunk": 5,
            "plan_order": "lpt",
        },
        "run": {"seed": 7},
    }
    unsharded = plan_shards(unsharded_cfg, total_workers=96)
    assert len(unsharded) == 50
    assert all(s["expected"] == 50 and s["overrides"]["benchmark"]["episode_offset"] == 0 for s in unsharded)

    # Guard rejects hand-built split under per_task without snapshot dir
    bad_shards = [
        {"id": "OpenDrawer/eps=0-4", "overrides": {"benchmark": {"task_name": "OpenDrawer", "episode_offset": 0, "episodes_per_task": 5}}, "expected": 5},
        {"id": "OpenDrawer/eps=5-9", "overrides": {"benchmark": {"task_name": "OpenDrawer", "episode_offset": 5, "episodes_per_task": 5}}, "expected": 5},
    ]
    with pytest.raises(ValueError, match="per_task"):
        robocasa365_planning.assert_per_task_not_split(unsharded_cfg, bad_shards)

    # With scene_snapshot_dir + lpt_long + long_task_episodes_per_chunk -> exact 2,500 episodes
    sharded_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": "target50",
            "episodes_per_task": 50,
            "env_seed_mode": "per_task",
            "scene_snapshot_dir": str(tmp_path),
            "episodes_per_chunk": 5,
            "plan_order": "lpt_long",
            "long_task_steps": 2400,
            "long_task_episodes_per_chunk": 2,
        },
        "run": {"seed": 7},
    }
    shards = plan_shards(sharded_cfg, total_workers=96)
    assert sum(s["expected"] for s in shards) == 2500
    long_tasks = {t for t, h in ROBOCASA365_TASK_HORIZONS.items() if h >= 2400}
    short_tasks = set(ROBOCASA365_TARGET50_TASKS) - long_tasks
    # All long-task shards (2 eps each) appear before any short-task shard (5 eps each)
    n_long_shards = len(long_tasks) * 25
    assert all(s["overrides"]["benchmark"]["task_name"] in long_tasks and s["expected"] == 2 for s in shards[:n_long_shards])
    assert all(s["overrides"]["benchmark"]["task_name"] in short_tasks and s["expected"] == 5 for s in shards[n_long_shards:])
    # Repair splitter natively narrows RoboCasa365 episode shards via episode_offset
    repaired = coordinator._repair_shards(shards[-1], chunk=1)
    assert len(repaired) == 5
    assert [r["overrides"]["benchmark"]["episode_offset"] for r in repaired] == [
        shards[-1]["overrides"]["benchmark"]["episode_offset"] + i for i in range(5)
    ]


def test_robocasa365_calibrate_is_gpu_sim():
    from loongforge.evaluation.embodied.orchestrator.calibration.calibrate import is_gpu_sim

    assert is_gpu_sim({"benchmark": {"name": "robocasa365"}}) is True
    assert is_gpu_sim({"benchmark": {"name": "robolab"}}) is False


def test_robocasa365_runner_skip_intra_chunk_obs_and_offset(tmp_path, monkeypatch):
    import os
    import random

    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import scene_snapshots
    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    class _FakeObservable:
        def __init__(self, fill_val: int) -> None:
            self._data_shape = (256, 256, 3)
            self.calls = 0
            self._fill_val = fill_val

            def _sensor(obs_cache=None):
                self.calls += 1
                return np.full((256, 256, 3), self._fill_val, dtype=np.uint8)

            _sensor.__modality__ = "image"
            self._sensor = _sensor

    class _FakeInnerEnv:
        def __init__(self, seed: int) -> None:
            self.rng = np.random.default_rng(seed)
            self._observables = {
                "robot0_agentview_left_image": _FakeObservable(11),
                "robot0_agentview_right_image": _FakeObservable(22),
                "robot0_eye_in_hand_image": _FakeObservable(33),
            }

        def _get_observations(self, force_update: bool = False):
            out = {}
            for k, obs in self._observables.items():
                assert hasattr(obs._sensor, "__modality__")
                out[k] = obs._sensor(None)
            return out

        def close(self) -> None:
            pass

    class _FakeGymEnv:
        def __init__(self, seed: int) -> None:
            self.env = _FakeInnerEnv(seed)
            self.unwrapped = self

        def get_observation(self, raw_obs):
            return {
                "video.robot0_agentview_left": raw_obs["robot0_agentview_left_image"],
                "video.robot0_agentview_right": raw_obs["robot0_agentview_right_image"],
                "video.robot0_eye_in_hand": raw_obs["robot0_eye_in_hand_image"],
                "state.end_effector_position_relative": np.zeros(3, dtype=np.float32),
                "state.end_effector_rotation_relative": np.array([0, 0, 0, 1], dtype=np.float32),
                "state.gripper_qpos": np.zeros(2, dtype=np.float32),
                "state.base_position": np.zeros(3, dtype=np.float32),
                "state.base_rotation": np.array([0, 0, 0, 1], dtype=np.float32),
                "annotation.human.task_description": f"ep_tag={round(float(self._ep_val), 6)}",
            }

        def reset(self, seed=None):
            if seed is not None:
                self.env.rng = np.random.default_rng(seed)
            self._ep_val = float(self.env.rng.random())
            return self.get_observation(self.env._get_observations(force_update=True)), {"success": False}

        def step(self, action):
            return self.get_observation(self.env._get_observations()), 0.0, False, False, {"success": False}

        def close(self) -> None:
            pass

    # Pre-dump 4 snapshots
    snap_dir = tmp_path / "snaps"
    snap_path = scene_snapshots.robocasa365_snapshot_path(snap_dir, "pretrain", "OpenDrawer", 7)

    def _make_for_snap():
        np.random.seed(7)
        random.seed(7)
        return _FakeGymEnv(7)

    scene_snapshots.dump_robocasa365_snapshots(_make_for_snap, episodes=4, path=snap_path)
    ref_env = _make_for_snap()
    ref_descs = [ref_env.reset()[0]["annotation.human.task_description"] for _ in range(4)]

    # Fake PolicyClient returning 4-step chunks and recording every image it sees
    seen_left_means = []

    class _FakeClient:
        def __init__(self, host, port):
            self.metadata = {"chunk_execute_steps": 4, "action_dim": 12}

        def reset(self, ep_id):
            pass

        def predict_action(self, **payload):
            imgs = payload["images"]
            seen_left_means.append(float(np.mean(imgs[0])))
            return {"ok": True, "data": {"actions": np.zeros((4, 12), dtype=np.float32)}}

        def close(self):
            pass

    created_envs = []

    def _fake_make_env(task_name, split, seed, enable_render, cuda_visible_devices=""):
        e = _FakeGymEnv(seed if seed is not None else 0)
        created_envs.append(e)
        return e

    monkeypatch.setattr(robocasa365_runner, "_make_gym_env", _fake_make_env)
    monkeypatch.setattr(robocasa365_runner, "PolicyClient", _FakeClient)
    robocasa365_runner._SCENE_SNAPSHOT_CACHE.clear()

    args = robocasa365_runner.build_argparser().parse_args([])
    cfg = {
        "benchmark": {
            "name": "robocasa365",
            "task_name": "OpenDrawer",
            "split": "pretrain",
            "episode_offset": 2,
            "episodes_per_task": 2,
            "env_seed_mode": "per_task",
            "scene_snapshot_dir": str(snap_dir),
            "max_steps": 8,
            "return_action_chunk": True,
            "skip_intra_chunk_obs": True,
            "sim_cpu_threads": 1,
        },
        "model": {
            "backend": "loongforge",
            "model_type": "pi05",
            "action_dim": 12,
            "state_dim": 16,
            "action_horizon": 50,
            "view_layout": "robocasa365",
            "state_encoding": "robocasa365_16d",
            "action_encoding": "panda_omron_12d",
        },
        "server": {"host": "127.0.0.1", "port": 61999},
        "run": {"seed": 7, "output_dir": str(tmp_path / "out")},
    }
    args.raw_config = cfg
    args = robocasa365_runner._apply_config(args, cfg)
    res = robocasa365_runner.run_evaluation(args)

    assert os.environ.get("OMP_NUM_THREADS") == "1"
    assert res["episode_ids"] == [
        "robocasa365/pretrain/OpenDrawer/ep=2",
        "robocasa365/pretrain/OpenDrawer/ep=3",
    ]
    # Every policy call saw real rendered camera pixels (never the zero placeholder!)
    assert len(seen_left_means) == 4  # 2 episodes x (8 steps / 4 chunk)
    assert all(m > 0.0 for m in seen_left_means)
    # Camera sensor was skipped on intra-chunk steps: per 8-step episode, 1 reset + 2 boundary steps = 3 renders (vs 9 unskipped)
    left_obs = created_envs[0].env._observables["robot0_agentview_left_image"]
    assert left_obs.calls == 6  # 2 episodes * 3 renders instead of 18!
    # Check exact scene descriptions matched sequential episodes 2 & 3
    import json
    written = [json.loads(line) for line in (tmp_path / "out" / "results.jsonl").read_text().splitlines()]
    assert [w["task_description"] for w in written] == [ref_descs[2], ref_descs[3]]
    assert all(w["scene_snapshot"] == str(snap_path) for w in written)


def test_robocasa365_apply_config_parses_external_url():
    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    args = robocasa365_runner.build_argparser().parse_args([])
    cfg = {
        "benchmark": {"name": "robocasa365", "task_name": "OpenDrawer"},
        "server": {"host": "127.0.0.1", "port": 61220, "external_url": "ws://policy-a.example.com:7777"},
        "run": {"seed": 7},
    }
    applied = robocasa365_runner._apply_config(args, cfg)
    assert applied.host == "policy-a.example.com"
    assert applied.port == 7777

    args2 = robocasa365_runner.build_argparser().parse_args([])
    cfg2 = {
        "benchmark": {"name": "robocasa365", "task_name": "OpenDrawer"},
        "server": {"external_urls": ["ws://policy-b.example.com:8888", "ws://policy-c.example.com:8889"]},
        "run": {"seed": 7},
    }
    applied2 = robocasa365_runner._apply_config(args2, cfg2)
    assert applied2.host == "policy-b.example.com"
    assert applied2.port == 8888


def test_run_robocasa365_once_supports_benchmark_tasks_list(tmp_path, monkeypatch):
    from loongforge.evaluation.embodied.metrics.results import append_jsonl
    from loongforge.evaluation.embodied.orchestrator import run as orchestrator_run
    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    class _FakeServer:
        def __init__(self, _args):
            self.started = False
            self.stopped = False

        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

    seen_tasks = []

    def _fake_run_eval(args):
        seen_tasks.append(args.task_name)
        rec = {
            "benchmark": "robocasa365",
            "task_suite": "atomic_seen",
            "task_id": 0,
            "episode_idx": 0,
            "episode_id": f"robocasa365/pretrain/{args.task_name}/ep=0",
            "env_name": args.task_name,
            "success": 1 if args.task_name == "OpenDrawer" else 0,
            "steps": 10,
            "episode_time_sec": 1.0,
        }
        append_jsonl(tmp_path / "results.jsonl", rec)
        robocasa365_runner._write_standard_outputs(str(tmp_path), [rec], append_results=False)
        return {
            "benchmark": "robocasa365",
            "task_name": args.task_name,
            "episodes": 1,
            "successes": rec["success"],
            "success_rate": float(rec["success"]),
        }

    monkeypatch.setattr(orchestrator_run, "ManagedServer", _FakeServer)
    monkeypatch.setattr(robocasa365_runner, "run_evaluation", _fake_run_eval)

    cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer", "CloseFridge"],
            "episodes_per_task": 1,
        },
        "server": {"host": "127.0.0.1", "port": 61220},
        "run": {"seed": 7, "output_dir": str(tmp_path)},
    }
    res = orchestrator_run._run_robocasa365_once(cfg)
    assert seen_tasks == ["OpenDrawer", "CloseFridge"]
    assert res["episodes"] == 2
    assert res["successes"] == 1
    assert res["success_rate"] == pytest.approx(0.5)
    results_text = (tmp_path / "results.jsonl").read_text(encoding="utf-8")
    assert "OpenDrawer" in results_text and "CloseFridge" in results_text
    summary_text = (tmp_path / "summary.csv").read_text(encoding="utf-8")
    assert ",2,2,1,0.5," in summary_text


def test_repair_shards_preserves_unsharded_per_task_without_snapshots():
    from loongforge.evaluation.embodied.orchestrator import coordinator as coord

    rc_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer"],
            "episodes_per_task": 5,
            "env_seed_mode": "per_task",
        }
    }
    rc_shards = plan_shards(rc_cfg, total_workers=4)
    assert len(rc_shards) == 1
    assert rc_shards[0]["overrides"]["benchmark"]["env_seed_mode"] == "per_task"
    assert rc_shards[0]["overrides"]["benchmark"]["split"] == "pretrain"

    # Both with missing slots and without slots, repair must keep the whole shard intact.
    repaired_slots = coord._repair_shards(rc_shards[0], chunk=1, slots=[1, 3], config=rc_cfg)
    assert len(repaired_slots) == 1
    assert repaired_slots[0]["overrides"]["benchmark"]["episode_offset"] == 0
    assert repaired_slots[0]["overrides"]["benchmark"]["episodes_per_task"] == 5
    assert "repair_slot" not in repaired_slots[0]["overrides"]["benchmark"]

    repaired_no_cfg = coord._repair_shards(rc_shards[0], chunk=1)
    assert len(repaired_no_cfg) == 1
    assert repaired_no_cfg[0]["overrides"]["benchmark"]["episode_offset"] == 0

    # With scene_snapshot_dir configured, repair may split by missing slots.
    rc_snap_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer"],
            "episodes_per_task": 5,
            "env_seed_mode": "per_task",
            "scene_snapshot_dir": "/tmp/example_snapshots",
        }
    }
    rc_snap_shards = plan_shards(rc_snap_cfg, total_workers=1)
    repaired_snap = coord._repair_shards(rc_snap_shards[0], chunk=1, slots=[1, 3], config=rc_snap_cfg)
    assert [s["overrides"]["benchmark"]["episode_offset"] for s in repaired_snap] == [1, 3]
    assert [s["overrides"]["benchmark"]["repair_slot"] for s in repaired_snap] == [1, 3]

    # Issue #432: LIBERO per_task (top-level or suite_overrides) without snapshots stays unsplit.
    libero_shard = {
        "id": "libero_10/t0/eps=0-4",
        "overrides": {
            "benchmark": {
                "suite": "libero_10",
                "task_ids": [0],
                "episode_offset": 0,
                "episodes_per_task": 5,
            }
        },
        "expected": 5,
    }
    libero_per_task_cfg = {
        "benchmark": {
            "name": "libero",
            "suite_overrides": {"libero_10": {"env_seed_mode": "per_task"}},
        }
    }
    repaired_libero = coord._repair_shards(
        libero_shard, chunk=1, slots=[2], config=libero_per_task_cfg
    )
    assert len(repaired_libero) == 1
    assert repaired_libero[0]["overrides"]["benchmark"]["episode_offset"] == 0
    assert repaired_libero[0]["overrides"]["benchmark"]["episodes_per_task"] == 5

    libero_per_ep_cfg = {"benchmark": {"name": "libero", "env_seed_mode": "per_episode"}}
    repaired_libero_ep = coord._repair_shards(
        libero_shard, chunk=1, slots=[2], config=libero_per_ep_cfg
    )
    assert [s["overrides"]["benchmark"]["episode_offset"] for s in repaired_libero_ep] == [2]


def test_robocasa365_report_load_records_numeric_worker_order(tmp_path):
    import json

    from loongforge.evaluation.embodied.metrics.robocasa365_report import load_records

    ep_id = "robocasa365/pretrain/OpenDrawer/ep=0"
    w2 = tmp_path / "worker_2"
    w10 = tmp_path / "worker_10"
    w2.mkdir()
    w10.mkdir()
    (w2 / "results.jsonl").write_text(
        json.dumps({"episode_id": ep_id, "env_name": "OpenDrawer", "success": 0})
        + "\n"
        + json.dumps({"env_name": "OpenDrawer", "success": 0})
        + "\n",
        encoding="utf-8",
    )
    (w10 / "results.jsonl").write_text(
        json.dumps({"episode_id": ep_id, "env_name": "OpenDrawer", "success": 1}) + "\n",
        encoding="utf-8",
    )

    records = load_records(tmp_path)
    assert len(records) == 1
    assert records[0]["episode_id"] == ep_id
    assert records[0]["success"] == 1


def test_robocasa365_calibrate_caps_episodes_at_snapshot_count(tmp_path):
    from loongforge.evaluation.embodied.orchestrator.calibration import calibrate
    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import scene_snapshots

    class _MiniEnv:
        def __init__(self, seed: int) -> None:
            self.rng = np.random.default_rng(seed)

        def reset(self):
            return {"v": float(self.rng.random())}, {}

        def close(self) -> None:
            pass

    snap_dir = tmp_path / "snaps"
    snap_path = scene_snapshots.robocasa365_snapshot_path(snap_dir, "pretrain", "OpenDrawer", 7)
    scene_snapshots.dump_robocasa365_snapshots(lambda: _MiniEnv(7), episodes=4, path=snap_path)

    base_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer"],
            "split": "pretrain",
            "episodes_per_task": 4,
            "env_seed_mode": "per_task",
            "scene_snapshot_dir": str(snap_dir),
        },
        "run": {"seed": 7},
    }
    # 8 GPUs x N=8 => needed=64, must be capped at 4 available snapshots.
    point_cfg, _ = calibrate._point_config(
        base_cfg, n=8, root=tmp_path / "cal_full", index=0, gpu_sim=True, gpus=list(range(8))
    )
    assert point_cfg["benchmark"]["episodes_per_task"] == 4

    # Smaller initial episodes_per_task may grow up to snapshot count (4), never beyond.
    small_cfg = {
        "benchmark": {**base_cfg["benchmark"], "episodes_per_task": 2},
        "run": {"seed": 7},
    }
    point_small, _ = calibrate._point_config(
        small_cfg, n=8, root=tmp_path / "cal_grow", index=0, gpu_sim=True, gpus=list(range(8))
    )
    assert point_small["benchmark"]["episodes_per_task"] == 4

    # per_task without scene_snapshot_dir keeps original episodes_per_task.
    no_snap_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer"],
            "episodes_per_task": 4,
            "env_seed_mode": "per_task",
        },
        "run": {"seed": 7},
    }
    point_no_snap, _ = calibrate._point_config(
        no_snap_cfg, n=8, root=tmp_path / "cal_nosnap", index=0, gpu_sim=True, gpus=list(range(8))
    )
    assert point_no_snap["benchmark"]["episodes_per_task"] == 4

    # per_episode mode has no snapshot cap and scales up to needed=64.
    per_ep_cfg = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer"],
            "episodes_per_task": 2,
            "env_seed_mode": "per_episode",
        },
        "run": {"seed": 7},
    }
    point_per_ep, _ = calibrate._point_config(
        per_ep_cfg, n=8, root=tmp_path / "cal_perep", index=0, gpu_sim=True, gpus=list(range(8))
    )
    assert point_per_ep["benchmark"]["episodes_per_task"] == 64


def test_robocasa365_rejects_output_dir_reuse_across_splits(tmp_path):
    import json

    from loongforge.evaluation.embodied.orchestrator.runners import robocasa365_runner

    out_dir = tmp_path / "resume_out"
    w0 = out_dir / "worker_0"
    w0.mkdir(parents=True)
    (w0 / "results.jsonl").write_text(
        json.dumps(
            {
                "episode_id": "robocasa365/pretrain/OpenDrawer/ep=0",
                "env_split": "pretrain",
                "env_name": "OpenDrawer",
                "success": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_target = {
        "benchmark": {
            "name": "robocasa365",
            "tasks": ["OpenDrawer"],
            "split": "target",
            "episodes_per_task": 2,
        },
        "run": {"output_dir": str(out_dir), "resume": True, "seed": 7},
    }
    with pytest.raises(ValueError, match="output_dir"):
        plan_shards(cfg_target, total_workers=1)

    cfg_pretrain = {
        "benchmark": {**cfg_target["benchmark"], "split": "pretrain"},
        "run": dict(cfg_target["run"]),
    }
    shards = plan_shards(cfg_pretrain, total_workers=1)
    assert len(shards) == 1
    assert shards[0]["overrides"]["benchmark"]["split"] == "pretrain"

    # Direct runner entry also rejects split mismatch before touching envs.
    args = robocasa365_runner.build_argparser().parse_args(
        ["--task-name", "OpenDrawer", "--split", "target", "--output-dir", str(out_dir)]
    )
    with pytest.raises(ValueError, match="output_dir"):
        robocasa365_runner.run_evaluation(args)


def test_runtime_patch_egl_reads_display_initialized_after_patch(monkeypatch):
    import atexit
    import platform
    import sys
    import types

    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import runtime_patches

    calls = {"make_current": [], "destroy": [], "atexit": []}

    class _FakeCtxHandle:
        def __init__(self, address: int) -> None:
            self.address = address

    class _FakeEGL:
        EGL_OPENGL_API = 1
        EGL_DRAW = 2
        EGL_READ = 3
        EGL_NO_SURFACE = "NO_SURFACE"
        EGL_NO_CONTEXT = "NO_CONTEXT"

        def __init__(self) -> None:
            self.current_context = None

        def eglQueryAPI(self):
            return self.EGL_OPENGL_API

        def eglGetCurrentContext(self):
            return self.current_context

        def eglGetCurrentDisplay(self):
            return None

        def eglGetCurrentSurface(self, _which):
            return self.EGL_NO_SURFACE

        def eglBindAPI(self, _api):
            return True

        def eglMakeCurrent(self, display, draw, read, ctx):
            calls["make_current"].append((display, draw, read, ctx))
            self.current_context = None if ctx == self.EGL_NO_CONTEXT else ctx
            return True

        def eglDestroyContext(self, display, ctx):
            calls["destroy"].append((display, ctx))
            return True

        def eglReleaseThread(self):
            return True

    fake_egl = _FakeEGL()
    egl_mod = types.ModuleType("robosuite.renderers.context.egl_context")
    egl_mod.EGL = fake_egl
    egl_mod.EGL_DISPLAY = None

    class _FakeEGLGLContext:
        def __init__(self) -> None:
            if egl_mod.EGL_DISPLAY is None:
                egl_mod.EGL_DISPLAY = "DISP_LAZY_42"
            self._context = _FakeCtxHandle(101)
            fake_egl.current_context = self._context

        def free(self) -> None:
            self._context = None

    egl_mod.EGLGLContext = _FakeEGLGLContext

    pkg_robosuite = types.ModuleType("robosuite")
    pkg_renderers = types.ModuleType("robosuite.renderers")
    pkg_context = types.ModuleType("robosuite.renderers.context")
    pkg_context.egl_context = egl_mod
    pkg_renderers.context = pkg_context
    pkg_robosuite.renderers = pkg_renderers

    monkeypatch.setitem(sys.modules, "robosuite", pkg_robosuite)
    monkeypatch.setitem(sys.modules, "robosuite.renderers", pkg_renderers)
    monkeypatch.setitem(sys.modules, "robosuite.renderers.context", pkg_context)
    monkeypatch.setitem(sys.modules, "robosuite.renderers.context.egl_context", egl_mod)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setattr(atexit, "register", lambda fn: calls["atexit"].append(fn))

    # 1. Install patch while mod.EGL_DISPLAY is still None (unpatched robosuite 1.5.2).
    assert runtime_patches._patch_egl_context() == "patched_runtime"
    assert egl_mod.EGL_DISPLAY is None
    assert calls["atexit"] == []

    # 2. First EGLGLContext() lazily initializes mod.EGL_DISPLAY.
    ctx = egl_mod.EGLGLContext()
    assert egl_mod.EGL_DISPLAY == "DISP_LAZY_42"
    assert len(calls["atexit"]) == 1

    # 3. Teardown reads the live mod.EGL_DISPLAY rather than the cached None.
    with ctx.preserve_current():
        ctx.free()
    assert calls["destroy"] == [("DISP_LAZY_42", calls["destroy"][0][1])]
    assert all(entry[0] == "DISP_LAZY_42" for entry in calls["make_current"])


def test_runtime_patch_fixture_stack_preserves_base_config_rng(monkeypatch):
    import sys
    import types

    from loongforge.evaluation.embodied.orchestrator.runners.robocasa365 import runtime_patches

    seen = {}

    def _fake_initialize_fixture(config, fixtures, rng=None):
        config["rng"] = rng
        seen["rng"] = rng
        return config

    fs_mod = types.ModuleType("robocasa.models.fixtures.fixture_stack")
    fs_mod.initialize_fixture = _fake_initialize_fixture

    class _FakeFixtureStack:
        def _create_stack(self):
            base_config = {"rng": self.rng}
            return fs_mod.initialize_fixture(base_config, self.scene_fixtures)

    fs_mod.FixtureStack = _FakeFixtureStack

    pkg_robocasa = types.ModuleType("robocasa")
    pkg_models = types.ModuleType("robocasa.models")
    pkg_fixtures = types.ModuleType("robocasa.models.fixtures")
    pkg_fixtures.fixture_stack = fs_mod
    pkg_models.fixtures = pkg_fixtures
    pkg_robocasa.models = pkg_models

    monkeypatch.setitem(sys.modules, "robocasa", pkg_robocasa)
    monkeypatch.setitem(sys.modules, "robocasa.models", pkg_models)
    monkeypatch.setitem(sys.modules, "robocasa.models.fixtures", pkg_fixtures)
    monkeypatch.setitem(sys.modules, "robocasa.models.fixtures.fixture_stack", fs_mod)

    assert runtime_patches._patch_fixture_stack_rng() == "patched_runtime"
    assert runtime_patches._patch_fixture_stack_rng() == "already_patched"

    sentinel_rng = np.random.default_rng(123)
    out = fs_mod.initialize_fixture({"rng": sentinel_rng}, {})
    assert seen["rng"] is sentinel_rng
    assert out["rng"] is sentinel_rng

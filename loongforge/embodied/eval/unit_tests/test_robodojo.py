# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the RoboDojo adapter, XPolicyLab bridge, plugin deploy loop and runner."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import yaml

from loongforge.embodied.eval.adapters.robodojo import (
    ROBODOJO_CAMERAS,
    RoboDojoAdapter,
    joint14_to_action_dict,
    pack_joint_state,
)
from loongforge.embodied.eval.bridges import robodojo_policy
from loongforge.embodied.eval.bridges.robodojo_policy import (
    LINGBOT_VA_JOINT_CHANNELS,
    ChunkSchedule,
    RoboDojoPolicyModel,
    chunk_lengths_from_model,
)
from loongforge.embodied.eval.orchestrator import run as orchestrator_run
from loongforge.embodied.eval.orchestrator.runners import robodojo_runner

_EVAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _EVAL_ROOT.parents[2]
_DEPLOY_MODULE = _EVAL_ROOT / "bridges" / "robodojo_deploy.py"
_CONFIG_DIR = _REPO_ROOT / "examples" / "embodied" / "lingbot_va" / "eval" / "configs" / "robodojo"
# Optional: a RoboDojo checkout enables the parity tests against the official code.
_ROBODOJO_ROOT = pathlib.Path(os.environ.get("ROBODOJO_ROOT", "/nonexistent"))


def _obs(step: int = 0) -> dict:
    rng = np.random.default_rng(step)
    vision = {cam: {"color": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)} for cam in ROBODOJO_CAMERAS}
    state = {
        "left_arm_joint_state": np.arange(6, dtype=np.float64) * 0.1,
        "left_ee_joint_state": np.array([0.25]),
        "right_arm_joint_state": -np.arange(6, dtype=np.float64) * 0.1,
        "right_ee_joint_state": np.array([0.75]),
        "left_ee_pose": np.zeros(7),
        "right_ee_pose": np.zeros(7),
    }
    return {"vision": vision, "state": state, "instruction": "stack the bowls"}


def test_adapter_camera_order_and_joint_packing():
    obs = _obs()
    canonical = RoboDojoAdapter(task_name="stack_bowls").obs_to_canonical(
        obs, {"instruction": "stack the bowls", "episode_id": "e", "episode_step": 3}
    )
    images = canonical["images"]
    assert images["head"] is images["primary"]
    np.testing.assert_array_equal(images["head"], obs["vision"]["cam_head"]["color"])
    np.testing.assert_array_equal(images["left"], obs["vision"]["cam_left_wrist"]["color"])
    np.testing.assert_array_equal(images["right"], obs["vision"]["cam_right_wrist"]["color"])
    joint = canonical["state_raw"]["joint"]
    assert joint.dtype == np.float64 and joint.shape == (14,)
    np.testing.assert_array_equal(joint[:6], obs["state"]["left_arm_joint_state"])
    assert joint[6] == 0.25 and joint[13] == 0.75
    np.testing.assert_array_equal(joint[7:13], obs["state"]["right_arm_joint_state"])
    assert canonical["meta"]["episode_step"] == 3


def test_pack_joint_state_rejects_wrong_dims():
    state = _obs()["state"]
    state["left_ee_joint_state"] = np.array([0.1, 0.2])
    with pytest.raises(ValueError):
        pack_joint_state(state)


def test_action_from_canonical_selects_lingbot_va_joint_channels():
    raw = np.arange(30, dtype=np.float32) / 100.0
    action = RoboDojoAdapter(action_channel_ids=LINGBOT_VA_JOINT_CHANNELS).action_from_canonical(raw)
    assert action["left_arm_joint_state"] == pytest.approx(raw[14:20].tolist())
    assert action["left_ee_joint_state"] == pytest.approx([raw[28]])
    assert action["right_arm_joint_state"] == pytest.approx(raw[21:27].tolist())
    assert action["right_ee_joint_state"] == pytest.approx([raw[29]])


def test_lingbot_va_channels_match_official_client():
    model_py = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "LingBot_VA" / "model.py"
    if not model_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    text = model_py.read_text(encoding="utf-8")
    start = text.index("JOINT_CONTROL_INDICES")
    block = text[start:text.index("]", start) + 1]
    official = [int(x) for x in block.split("[", 1)[1].rstrip("]").replace("\n", " ").split(",") if x.strip()]
    assert official == LINGBOT_VA_JOINT_CHANNELS


def test_joint14_dict_matches_xpolicylab_unpack():
    process_data = _ROBODOJO_ROOT / "XPolicyLab" / "utils" / "process_data.py"
    if not process_data.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    import sys

    sys.path.insert(0, str(_ROBODOJO_ROOT))
    sys.path.insert(0, str(_ROBODOJO_ROOT / "XPolicyLab"))
    from XPolicyLab.utils.process_data import get_robot_action_dim_info, unpack_robot_state

    vector = np.linspace(-1.0, 1.0, 14)
    official = unpack_robot_state(vector, "joint", get_robot_action_dim_info("arx_x5"))
    ours = joint14_to_action_dict(vector)
    assert set(official) == set(ours)
    for key, value in official.items():
        np.testing.assert_allclose(np.asarray(value), np.asarray(ours[key]))


def test_chunk_schedule_matches_lingbot_va_rollout():
    first, rest = chunk_lengths_from_model({"frame_chunk_size": 2, "action_per_frame": 12})
    assert (first, rest) == (12, 24)
    schedule = ChunkSchedule(first, rest)
    ends = [step for step in range(84) if schedule.is_chunk_end(step)]
    assert ends == [11, 35, 59, 83]


class _FakeEnv:
    """Records the env call order of a deploy loop; the episode ends after ``n_actions``."""

    def __init__(self, n_actions: int) -> None:
        self.n_actions = n_actions
        self.taken = 0
        self.calls = []

    def is_episode_end(self):
        self.calls.append("end?")
        return self.taken >= self.n_actions

    def get_obs(self):
        self.calls.append("obs")
        return {"t": self.taken}

    def take_action(self, action):
        self.calls.append(f"act{action['i']}")
        self.taken += 1


class _ChunkClient:
    """Official adapter style: get_action returns a whole chunk (``first``, then ``rest``)."""

    def __init__(self, first=12, rest=24):
        self.next_i = 0
        self.first = True
        self.lengths = (first, rest)

    def call(self, func_name, obs=None):
        if func_name != "get_action":
            return None
        n = self.lengths[0] if self.first else self.lengths[1]
        self.first = False
        chunk = [{"i": self.next_i + k} for k in range(n)]
        self.next_i += n
        return chunk


class _StepClient:
    """LoongForge bridge style: one action per call plus the chunk_end flag."""

    def __init__(self, first=12, rest=24):
        self.schedule = ChunkSchedule(first, rest)
        self.i = 0

    def call(self, func_name, obs=None):
        if func_name != "get_action":
            return None
        out = {"actions": [{"i": self.i}], "chunk_end": self.schedule.is_chunk_end(self.i)}
        self.i += 1
        return out


def _load_module(path: pathlib.Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("n_actions", [5, 12, 13, 36, 50])
def test_plugin_deploy_replays_official_env_call_order(n_actions):
    ours = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy")
    env_ours = _FakeEnv(n_actions)
    ours.eval_one_episode(env_ours, _StepClient())

    official_path = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "LingBot_VA" / "deploy.py"
    if not official_path.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    official = _load_module(official_path, "official_lingbot_va_deploy")
    env_official = _FakeEnv(n_actions)
    official.eval_one_episode(env_official, _ChunkClient())
    assert env_ours.calls == env_official.calls
    assert env_ours.taken == n_actions


class _FakePolicyClient:
    def __init__(self, host="127.0.0.1", port=0, timeout=0):
        self.resets = []
        self.calls = []

    def reset(self, episode_id):
        self.resets.append(episode_id)
        return {"ok": True}

    def predict_action(self, **payload):
        self.calls.append(payload)
        return {"ok": True, "data": {"actions": [np.arange(30, dtype=np.float32).tolist()]}}

    def close(self):
        pass


def _bridge(monkeypatch, tmp_path=None):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakePolicyClient)
    cfg = {"task_name": "stack_bowls", "seed": 1, "first_chunk_len": 12, "chunk_len": 24, "lf_port": 1}
    if tmp_path is not None:
        cfg["trace_dir"] = str(tmp_path / "trace")
    return RoboDojoPolicyModel(cfg)


def test_bridge_episode_boundaries_and_payload(monkeypatch, tmp_path):
    model = _bridge(monkeypatch, tmp_path)
    assert model.disable_action_cache  # lingbot_va must see every step
    # RoboDojo resets twice before each episode.
    model.reset()
    model.reset()
    out0 = model.get_action(_obs(0))
    out1 = model.get_action(_obs(1))
    assert model.client.resets == ["robodojo/stack_bowls/seed1/ep0000"]
    steps = [call["episode_step"] for call in model.client.calls]
    assert steps == [0, 1]
    first = model.client.calls[0]
    assert len(first["images"]) == 3 and first["instructions"] == ["stack the bowls"]
    assert first["state"] is None
    assert out0["chunk_end"] is False and len(out0["actions"]) == 1
    assert out1["actions"][0]["right_ee_joint_state"] == pytest.approx([29.0])
    model.reset()
    model.get_action(_obs(2))
    assert model.client.resets[-1] == "robodojo/stack_bowls/seed1/ep0001"
    assert model.client.calls[-1]["episode_step"] == 0
    lines = (tmp_path / "trace" / "ep0000.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == [0, 1]


def test_bridge_update_obs_then_get_action(monkeypatch):
    model = _bridge(monkeypatch)
    model.update_obs(_obs(0))
    assert model.get_action()["actions"][0]["left_ee_joint_state"] == pytest.approx([28.0])
    with pytest.raises(RuntimeError):
        model.get_action()


def _runner_args(tmp_path: pathlib.Path) -> argparse.Namespace:
    config = yaml.safe_load((_CONFIG_DIR / "stack_bowls_smoke.yaml").read_text(encoding="utf-8"))
    config["run"]["output_dir"] = str(tmp_path / "out")
    args = robodojo_runner.build_argparser().parse_args([])
    return robodojo_runner._apply_config(args, config)


def test_runner_config_mapping(tmp_path):
    args = _runner_args(tmp_path)
    assert args.task_name == "stack_bowls" and args.seed == 0 and args.eval_num == 2
    assert (args.first_chunk_len, args.chunk_len) == (12, 24)
    assert args.device_id == 0 and args.port == 62101
    assert args.action_channel_ids == LINGBOT_VA_JOINT_CHANNELS
    args.policy_server_port = 62300
    cfg = robodojo_runner.write_policy_deploy_config(args, tmp_path / "deploy.yml")
    loaded = yaml.safe_load((tmp_path / "deploy.yml").read_text(encoding="utf-8"))
    assert loaded == cfg and loaded["policy_name"] == "LoongForge" and loaded["lf_port"] == 62101
    args.robodojo_root = str(tmp_path / "rd")
    args.additional_info = "ckpt_name=x,action_type=joint"
    args.run_id = "rid"
    command = robodojo_runner.build_sim_command(args)
    assert command[:2] == ["bash", str((tmp_path / "rd").resolve() / "scripts" / "eval_policy.sh")]
    assert command[command.index("--policy_name") + 1] == "LoongForge"
    assert command[command.index("--seed") + 1] == "0"
    assert robodojo_runner.result_dir(args).parts[-7:] == (
        "eval_result", "RoboDojo", "stack_bowls", "LoongForge", "arx_x5", "0_ckpt_name=x,action_type=joint", "rid"
    )


def test_runner_records_from_official_result(tmp_path):
    args = _runner_args(tmp_path)
    args.run_id = "rid"
    result = {
        "success_rate": 0.5,
        "score": 70.0,
        "eval_time": 2,
        "details": {"1": {"layout_id": 4, "success": False, "score": 0.4}, "0": {"layout_id": 3, "success": True, "score": 1.0}},
    }
    records = robodojo_runner.build_records(args, result, 0, 10.0)
    assert [r["episode_idx"] for r in records] == [0, 1]
    assert [r["success"] for r in records] == [1, 0]
    assert [r["score"] for r in records] == [1.0, 0.4]
    assert records[1]["layout_id"] == 4 and records[1]["failure_reason"] == "not_successful"
    assert np.mean([r["score"] for r in records]) * 100 == pytest.approx(result["score"])


@pytest.mark.parametrize("batch,name", [(False, "LoongForge"), (True, "LoongForgeBatch")])
def test_generated_plugin_is_complete_and_idempotent(tmp_path, batch, name):
    package = robodojo_runner.ensure_plugin(tmp_path, batch=batch)
    assert package == tmp_path / "XPolicyLab" / "policy" / name
    assert sorted(p.name for p in package.iterdir()) == ["__init__.py", "deploy.py", "deploy.yml", "model.py"]
    # RoboDojo reads eval_batch from this file, in the sim process, before any policy call.
    meta = yaml.safe_load((package / "deploy.yml").read_text(encoding="utf-8"))
    assert meta == {"policy_name": name, "protocol": "ws", "eval_batch": batch}
    # deploy.py is the reviewed module, copied verbatim; the sim env has no LoongForge.
    assert (package / "deploy.py").read_text(encoding="utf-8") == _DEPLOY_MODULE.read_text(encoding="utf-8")
    for filename in ("__init__.py", "deploy.py"):
        text = (package / filename).read_text(encoding="utf-8")
        assert "import loongforge" not in text and "from loongforge" not in text
    assert "RoboDojoPolicyModel as Model" in (package / "model.py").read_text(encoding="utf-8")

    stamps = {p.name: p.stat().st_mtime_ns for p in package.iterdir()}
    assert robodojo_runner.ensure_plugin(tmp_path, batch=batch) == package  # idempotent
    assert {p.name: p.stat().st_mtime_ns for p in package.iterdir()} == stamps  # no rewrite
    # An upgraded LoongForge refreshes a stale file.
    (package / "deploy.py").write_text("# stale\n", encoding="utf-8")
    robodojo_runner.ensure_plugin(tmp_path, batch=batch)
    assert (package / "deploy.py").read_text(encoding="utf-8") == _DEPLOY_MODULE.read_text(encoding="utf-8")


def test_generated_plugin_refuses_a_foreign_package(tmp_path):
    foreign = tmp_path / "XPolicyLab" / "policy" / "LoongForge"
    foreign.mkdir(parents=True)
    (foreign / "__init__.py").write_text("# someone else's plugin\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        robodojo_runner.ensure_plugin(tmp_path)
    # A symlink (the pre-generation layout) is foreign too: its target is not managed here.
    other = tmp_path / "elsewhere"
    other.mkdir()
    link = tmp_path / "XPolicyLab" / "policy" / "LoongForgeBatch"
    link.symlink_to(other, target_is_directory=True)
    with pytest.raises(FileExistsError):
        robodojo_runner.ensure_plugin(tmp_path, batch=True)


def test_orchestrator_dispatches_robodojo():
    assert orchestrator_run._benchmark_family({"benchmark": {"name": "robodojo"}}) == "robodojo"


def test_example_configs_match_official_lingbot_va_settings():
    smoke = yaml.safe_load((_CONFIG_DIR / "stack_bowls_smoke.yaml").read_text(encoding="utf-8"))
    model = smoke["model"]
    assert model["used_action_channel_ids"] == list(range(30))
    assert len(model["norm_q01"]) == len(model["norm_q99"]) == 30
    assert (model["height"], model["width"], model["camera_layout"]) == (256, 256, "width_concat")
    assert (model["frame_chunk_size"], model["action_per_frame"]) == (2, 12)
    full = yaml.safe_load((_CONFIG_DIR / "robodojo_all_tasks.yaml").read_text(encoding="utf-8"))
    tasks = full["sweep"]["benchmark.task_name"]
    assert len(tasks) == len(set(tasks)) == 54
    assert full["sweep"]["benchmark.seed"] == [0, 1, 2]
    assert full["model"] == model

    official_cfg = (
        _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "LingBot_VA" / "lingbot_va" / "wan_va" / "configs"
        / "va_robotwin30_train_cfg.py"
    )
    if not official_cfg.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the quantile parity check")
    import ast

    for node in ast.parse(official_cfg.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "attr", "") == "norm_stat":
            stats = ast.literal_eval(node.value)
            assert stats["q01"] == model["norm_q01"] and stats["q99"] == model["norm_q99"]
            break
    else:
        raise AssertionError("norm_stat not found in the official config")


def test_bridge_wiring_is_known():
    assert set(robodojo_policy._BRIDGE_WIRING) == {"lingbot_va_joint30", "pi05_joint14", "xvla_ee20", "fastwam_joint14", "gr00t_n17_joint14", "gr00t_n16_joint14", "dreamzero_joint14", "pi05_sf_joint14"}
    assert set(robodojo_policy._EPISODE_END_CHECK) <= set(robodojo_policy._BRIDGE_WIRING)
    assert json.loads(json.dumps(LINGBOT_VA_JOINT_CHANNELS)) == LINGBOT_VA_JOINT_CHANNELS


# ── X-VLA (official XPolicyLab/policy/X_VLA) ─────────────────────────────
def _official_xvla_funcs():
    """Pure helpers of the official X_VLA adapter, taken from source (no torch / xvla imports)."""
    import ast

    model_py = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "X_VLA" / "model.py"
    if not model_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the X-VLA parity check")
    from scipy.spatial.transform import Rotation

    wanted = {"quat_to_rotate6d", "rotate6d_to_quat", "build_xvla_proprio", "action_chunk_to_ee_dict_list"}
    tree = ast.parse(model_py.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    ns = {"np": np, "R": Rotation, "Any": object}
    exec(compile(ast.Module(nodes, []), str(model_py), "exec"), ns)
    return ns


def _ee_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    obs = _obs(seed)
    for side in ("left", "right"):
        quat = rng.normal(size=4)
        obs["state"][f"{side}_ee_pose"] = np.concatenate([rng.normal(size=3), quat / np.linalg.norm(quat)])
        obs["state"][f"{side}_ee_joint_state"] = np.array([rng.uniform()])
    return obs


@pytest.mark.parametrize("seed", range(8))
def test_xvla_robodojo_proprio_matches_official(seed):
    from loongforge.embodied.eval.payload_builders.xvla import build_robodojo_proprio

    official = _official_xvla_funcs()
    obs = _ee_obs(seed)
    canonical = RoboDojoAdapter(action_space="ee20").obs_to_canonical(obs, {"instruction": "x"})
    ours = build_robodojo_proprio(canonical["state_raw"])
    ref = official["build_xvla_proprio"](obs)
    assert ours.dtype == np.float32 and ours.shape == (20,)
    np.testing.assert_array_equal(ours, ref)


@pytest.mark.parametrize("seed", range(8))
def test_xvla_ee20_action_dict_matches_official(seed):
    official = _official_xvla_funcs()
    chunk = np.random.default_rng(100 + seed).normal(size=(30, 20)).astype(np.float32)
    ref = official["action_chunk_to_ee_dict_list"](chunk)
    adapter = RoboDojoAdapter(action_space="ee20")
    for row, expected in zip(chunk, ref):
        ours = adapter.action_from_canonical(row)
        assert set(ours) == set(expected)
        for key in expected:
            np.testing.assert_array_equal(np.asarray(ours[key], dtype=np.float32), expected[key])


@pytest.mark.parametrize("n_actions", [5, 30, 31, 61, 100])
def test_plugin_deploy_replays_official_xvla_env_call_order(n_actions):
    ours = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy")
    env_ours = _FakeEnv(n_actions)
    ours.eval_one_episode(env_ours, _StepClient(30, 30))

    official_path = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "X_VLA" / "deploy.py"
    if not official_path.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    official = _load_module(official_path, "official_xvla_deploy")
    env_official = _FakeEnv(n_actions)
    official.eval_one_episode(env_official, _ChunkClient(30, 30))
    assert env_ours.calls == env_official.calls
    assert env_ours.taken == n_actions


class _FakeXVLAClient(_FakePolicyClient):
    def predict_action(self, **payload):
        self.calls.append(payload)
        return {"ok": True, "data": {"actions": [np.linspace(-1, 1, 20, dtype=np.float32).tolist()]}}


def test_bridge_xvla_payload_and_ee_action(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakeXVLAClient)
    model = RoboDojoPolicyModel(
        {"task_name": "build_tower", "action_bridge": "xvla_ee20", "first_chunk_len": 30, "chunk_len": 30, "lf_port": 1}
    )
    assert not model.disable_action_cache  # one inference per chunk, the server cache serves the rest
    model.reset()
    outs = [model.get_action(_ee_obs(i)) for i in range(31)]
    call = model.client.calls[0]
    assert len(call["images"]) == 1 and call["images"][0] is not None  # head camera only
    assert call["domain_id"] == 0 and np.asarray(call["state"]).shape == (20,)
    assert [i for i, out in enumerate(outs) if out["chunk_end"]] == [29]
    action = outs[0]["actions"][0]
    assert set(action) == {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}
    assert len(action["left_ee_pose"]) == 7 and np.linalg.norm(action["left_ee_pose"][3:]) == pytest.approx(1.0, abs=1e-5)


def test_example_xvla_config_matches_official_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/embodied/xvla/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
    )
    assert cfg["benchmark"]["action_bridge"] == "xvla_ee20"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == cfg["model"]["num_actions"] == 30
    assert cfg["server"]["use_bf16"] is False and cfg["server"]["chunk_execute_steps"] < 0
    deploy = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "X_VLA" / "deploy.yml"
    if not deploy.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the deploy.yml check")
    official = yaml.safe_load(deploy.read_text())
    assert official["action_type"] == "ee" and int(official["domain_id"]) == 0 and int(official["steps"]) == 10


# ── pi0.5 (official XPolicyLab/policy/Pi_05, openpi aloha protocol, adapt_to_pi=False) ──
def test_pi05_robodojo_decoder_delta_to_absolute_with_chunk_anchor():
    from loongforge.embodied.eval.action_decoders import build_action_decoder

    dec = build_action_decoder("pi05_aloha_robodojo")
    state0 = np.arange(14, dtype=np.float32)
    delta = np.full((1, 32), 0.5, dtype=np.float32)
    out0 = dec(delta, {"pi_state": state0, "is_fresh_chunk": True})[0]
    expect = state0 + 0.5
    expect[[6, 13]] = 0.5  # grippers absolute (make_bool_mask(6, -1, 6, -1))
    np.testing.assert_allclose(out0, expect)
    # a cached step keeps the chunk's anchor even though the env state moved
    out1 = dec(delta, {"pi_state": state0 + 100, "is_fresh_chunk": False})[0]
    np.testing.assert_allclose(out1, expect)
    out2 = dec(delta, {"pi_state": state0 + 100, "is_fresh_chunk": True})[0]
    assert out2[0] == pytest.approx(100.5)


def test_pi05_robodojo_matches_official_openpi_output_transforms():
    """AbsoluteActions + AlohaOutputs(adapt_to_pi=False) of the vendored openpi, from source."""
    import ast

    tf_py = _ROBODOJO_ROOT / "XPolicyLab/policy/Pi_05/openpi/src/openpi/transforms.py"
    if not tf_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the openpi parity check")
    tree = ast.parse(tf_py.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "make_bool_mask"]
    ns = {}
    exec(compile(ast.Module(nodes, []), str(tf_py), "exec"), ns)
    mask = np.asarray(ns["make_bool_mask"](6, -1, 6, -1))
    from loongforge.embodied.eval.action_decoders.joint import _PI05_DELTA_JOINT_MASK

    np.testing.assert_array_equal(mask, _PI05_DELTA_JOINT_MASK)
    cfg = (_ROBODOJO_ROOT / "XPolicyLab/policy/Pi_05/openpi/src/openpi/training/config.py").read_text()
    start = cfg.index('name="pi05_base_aloha_full_sim_arx-x5_seed_0"')
    block = cfg[start:cfg.index("TrainConfig(", start)]
    assert "LeRobotAlohaDataConfig(" in block and "adapt_to_pi" not in block  # default False


class _FakePi05Client(_FakePolicyClient):
    def predict_action(self, **payload):
        self.calls.append(payload)
        latency = 5.0 if len(self.calls) % 50 == 1 else None  # server cache: fresh every 50 steps
        return {"ok": True, "data": {"actions": [np.zeros(32, dtype=np.float32).tolist()],
                                     "inference_latency_ms": latency}}


def test_bridge_pi05_payload_and_joint_action(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakePi05Client)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "pi05_joint14", "first_chunk_len": 50, "chunk_len": 50, "lf_port": 1}
    )
    assert not model.disable_action_cache
    model.reset()
    outs = [model.get_action(_obs(i)) for i in range(51)]
    call = model.client.calls[0]
    assert len(call["images"]) == 3
    np.testing.assert_allclose(call["state"], RoboDojoAdapter().obs_to_canonical(_obs(0), {"instruction": "x"})["state_raw"]["joint"])
    assert [i for i, o in enumerate(outs) if o["chunk_end"]] == [49]
    # zero delta -> the chunk anchor's joints (state of step 0), grippers 0
    act = outs[10]["actions"][0]
    assert act["left_arm_joint_state"] == pytest.approx(list(np.arange(6) * 0.1))
    assert act["left_ee_joint_state"] == pytest.approx([0.0])


def test_example_pi05_config_matches_official_adapter():
    cfg = yaml.safe_load((_REPO_ROOT / "examples/embodied/pi05/eval/configs/robodojo/stack_bowls.yaml").read_text())
    assert cfg["benchmark"]["action_bridge"] == "pi05_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == cfg["model"]["action_horizon"] == 50
    assert cfg["model"]["action_dim"] == cfg["model"]["state_dim"] == 14
    assert cfg["server"]["chunk_execute_steps"] == 0 and cfg["server"]["eval_normalization_mode"] == "q99"


def test_pi05_openpi_resize_with_pad_matches_openpi_layout():
    from loongforge.embodied.eval.payload_builders.pi05 import openpi_resize_with_pad

    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    out = openpi_resize_with_pad(img, 224)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert (out[:28] == 0).all() and (out[196:] == 0).all() and out[28:196].any()  # 168 rows, centered


# ── FastWAM (official XPolicyLab/policy/FastWAM, RoboTwin deploy_policy reused) ──
class _StepClientChunkCheck(_StepClient):
    """Bridge style with ``end_check: chunk`` (FastWAM)."""

    def call(self, func_name, obs=None):
        out = super().call(func_name, obs)
        if out is not None:
            out["end_check"] = "chunk"
        return out


@pytest.mark.parametrize("n_actions", [5, 23, 24, 25, 48, 60])
def test_plugin_deploy_replays_official_fastwam_env_call_order(n_actions):
    ours = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy")
    env_ours = _FakeEnv(n_actions)
    ours.eval_one_episode(env_ours, _StepClientChunkCheck(24, 24))

    official_path = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "FastWAM" / "deploy.py"
    if not official_path.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    official = _load_module(official_path, "official_fastwam_deploy")
    env_official = _FakeEnv(n_actions)
    official.eval_one_episode(env_official, _ChunkClient(24, 24))
    # is_episode_end only at chunk ends; the rest of a chunk is still sent (no-ops in the real env)
    assert env_ours.calls == env_official.calls
    assert "end?" not in env_ours.calls[2:2 + 2 * 23]


def _official_fastwam_standardize():
    import ast

    model_py = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "FastWAM" / "model.py"
    if not model_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the FastWAM parity check")
    import cv2

    tree = ast.parse(model_py.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_standardize_rgb"]
    ns = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(nodes, []), str(model_py), "exec"), ns)
    return ns["_standardize_rgb"]


@pytest.mark.parametrize("shape", [(480, 640, 3), (240, 320, 3), (720, 1280, 3)])
def test_fastwam_standardize_rgb_matches_official(shape):
    from loongforge.embodied.eval.payload_builders.fastwam import standardize_rgb

    official = _official_fastwam_standardize()
    img = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    np.testing.assert_array_equal(standardize_rgb(img, 320, 240), official(img))


class _FakeFastWAMClient(_FakePolicyClient):
    def predict_action(self, **payload):
        self.calls.append(payload)
        latency = 5.0 if len(self.calls) % 24 == 1 else None  # server cache: fresh every 24 steps
        return {"ok": True, "data": {"actions": [np.linspace(-1, 1, 14, dtype=np.float32).tolist()],
                                     "inference_latency_ms": latency}}


def test_bridge_fastwam_payload_and_joint_action(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakeFastWAMClient)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "fastwam_joint14", "first_chunk_len": 24, "chunk_len": 24, "lf_port": 1}
    )
    assert not model.disable_action_cache  # one inference per chunk, the server cache serves the rest
    model.reset()
    outs = [model.get_action(_obs(i)) for i in range(25)]
    call = model.client.calls[0]
    assert [np.asarray(v).shape for v in call["images"]] == [(240, 320, 3)] * 3  # head, left, right
    assert call["instructions"] == [
        "A video recorded from a robot's point of view executing the following instruction: stack the bowls"
    ]
    # the official adapter casts the packed state to float32 (``.astype(np.float32)``)
    np.testing.assert_array_equal(call["state"], pack_joint_state(_obs(0)["state"]).astype(np.float32))
    assert [i for i, o in enumerate(outs) if o["chunk_end"]] == [23]
    assert {o["end_check"] for o in outs} == {"chunk"}
    expected = joint14_to_action_dict(np.linspace(-1, 1, 14, dtype=np.float32))  # absolute joints, no decoder
    for key, value in expected.items():
        np.testing.assert_allclose(outs[0]["actions"][0][key], value)
    if (_ROBODOJO_ROOT / "XPolicyLab" / "utils" / "process_data.py").is_file():
        import sys

        sys.path.insert(0, str(_ROBODOJO_ROOT))
        sys.path.insert(0, str(_ROBODOJO_ROOT / "XPolicyLab"))
        from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state

        ref = pack_robot_state(_obs(0), "joint", get_robot_action_dim_info("arx_x5"), source_type="obs", state_type="state")
        np.testing.assert_array_equal(call["state"], np.asarray(ref, dtype=np.float32))


def test_example_fastwam_config_matches_official_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/embodied/fastwam/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
    )
    bench, model, server = cfg["benchmark"], cfg["model"], cfg["server"]
    assert bench["action_bridge"] == "fastwam_joint14"
    assert bench["first_chunk_len"] == bench["chunk_len"] == 24 and server["chunk_execute_steps"] == 0
    assert model["camera_layout"] == "robotwin_t" and model["norm_mode"] == "z-score" and model["variant"] == "uncond"
    assert model["noise_seed"] == bench["seed"] and model["redirect_common_files"] is True
    deploy = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "FastWAM" / "deploy.yml"
    if not deploy.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the deploy.yml check")
    official = yaml.safe_load(deploy.read_text())
    assert int(official["replan_steps"]) == bench["chunk_len"]
    assert int(official["num_inference_steps"]) == model["num_inference_steps"]
    assert official["mixed_precision"] == "bf16" and model["dtype"] == "bfloat16" and server["use_bf16"] is True
    assert official["sigma_shift"] is None and model["sigma_shift"] == 5.0  # scheduler infer_shift
    assert float(official["text_cfg_scale"]) == 1.0 and official["rand_device"] == "cpu"
    sim_task = yaml.safe_load(
        (_ROBODOJO_ROOT / "XPolicyLab/policy/FastWAM/FastWAM/configs/model/fastwam.yaml").read_text()
    )
    assert sim_task["action_scheduler"]["infer_shift"] == model["sigma_shift"]
    assert sim_task["model_id"] == model["model_id"] and sim_task["tokenizer_model_id"] == model["tokenizer_model_id"]


# ── GR00T-N1.7 (official XPolicyLab/policy/GR00T_N17) ──
def _official_gr00t_funcs():
    import ast

    model_py = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "GR00T_N17" / "model.py"
    if not model_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the GR00T_N17 parity check")
    wanted = {"_ensure_hwc_uint8", "_extract_image", "_to_rgb_hwc", "_as_1d", "_extract_prompt",
              "_pack_arm_state", "_encode_observation", "_gr00t_action_to_env"}
    tree = ast.parse(model_py.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    nodes += [n for n in tree.body if isinstance(n, ast.Assign) and any(
        getattr(t, "id", "") == "VIDEO_KEY_CANDIDATES" for t in n.targets)]
    ns = {"np": np, "Any": object}
    exec(compile(ast.Module(nodes, []), str(model_py), "exec"), ns)
    return ns


@pytest.mark.parametrize("n_actions", [5, 16, 17, 40])
def test_plugin_deploy_replays_official_gr00t_env_call_order(n_actions):
    ours = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy")
    env_ours = _FakeEnv(n_actions)
    ours.eval_one_episode(env_ours, _StepClient(16, 16))
    official_path = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "GR00T_N17" / "deploy.py"
    if not official_path.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    official = _load_module(official_path, "official_gr00t_deploy")
    env_official = _FakeEnv(n_actions)
    official.eval_one_episode(env_official, _ChunkClient(16, 16))
    assert env_ours.calls == env_official.calls
    assert env_ours.taken == n_actions


class _FakeGr00tClient(_FakePolicyClient):
    def predict_action(self, **payload):
        self.calls.append(payload)
        latency = 5.0 if len(self.calls) % 16 == 1 else None
        return {"ok": True, "data": {"actions": [np.linspace(-1, 1, 14, dtype=np.float32).tolist()],
                                     "inference_latency_ms": latency}}


def test_bridge_gr00t_payload_matches_official_encode(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakeGr00tClient)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "gr00t_n17_joint14", "first_chunk_len": 16, "chunk_len": 16, "lf_port": 1}
    )
    assert not model.disable_action_cache and model.episode_end_check == "action"
    model.reset()
    outs = [model.get_action(_obs(i)) for i in range(17)]
    call = model.client.calls[0]
    assert [i for i, o in enumerate(outs) if o["chunk_end"]] == [15]
    assert call["instructions"] == ["stack the bowls"]
    expected = joint14_to_action_dict(np.linspace(-1, 1, 14, dtype=np.float32))  # absolute joints, no decoder
    for key, value in expected.items():
        np.testing.assert_allclose(outs[0]["actions"][0][key], value)

    official = _official_gr00t_funcs()
    enc = official["_encode_observation"](_obs(0), "default")
    ref_state = np.concatenate([enc["state"]["left_arm"][0, 0], enc["state"]["right_arm"][0, 0]])
    assert call["state"].dtype == np.float32
    np.testing.assert_array_equal(call["state"], ref_state)
    import albumentations as A

    from loongforge.embodied.data.datasets.gr00t_n1_7.transforms.image_augmentations import LetterBoxPad

    # same order as the official video keys; letterboxed to 640x640 exactly as the official
    # (vendored) eval transform's first step LetterBoxPad does
    letterbox = A.Compose([LetterBoxPad()])
    for ours, key in zip(call["images"], ["front", "left_wrist", "right_wrist"]):
        native = enc["video"][key][0, 0]
        assert np.asarray(ours).shape == (640, 640, 3)
        np.testing.assert_array_equal(np.asarray(ours), letterbox(image=native)["image"])
    assert enc["language"]["annotation.human.task_description"] == [call["instructions"]]
    chunk = np.linspace(-1, 1, 28, dtype=np.float32).reshape(2, 14)
    ref_actions = official["_gr00t_action_to_env"]({"left_arm": chunk[None, :, :7], "right_arm": chunk[None, :, 7:]}, "joint")
    for step, ref in enumerate(ref_actions):
        ours = joint14_to_action_dict(chunk[step])
        assert set(ours) == set(ref)
        for key in ref:
            np.testing.assert_allclose(np.asarray(ours[key]), ref[key])


def test_gr00t_robodojo_modality_matches_official_checkpoint_layout():
    from loongforge.embodied.data.datasets.gr00t_n1_7.transforms.gr00t_transform import (
        EMBODIMENT_STAT_CONFIGS,
        EMBODIMENT_TAG_TO_PROJECTOR_INDEX,
        MODALITY_CONFIGS,
    )
    from loongforge.embodied.eval.factories.gr00t_n1_7_factory import _statistics_for_tag

    cfg = MODALITY_CONFIGS["robodojo_arx_x5"]
    assert EMBODIMENT_TAG_TO_PROJECTOR_INDEX["robodojo_arx_x5"] == EMBODIMENT_TAG_TO_PROJECTOR_INDEX["new_embodiment"]
    # The checkpoint trains under NEW_EMBODIMENT, so the eval factory exposes those statistics
    # under the RoboDojo tag; a tag that is already present is passed through untouched.
    stats = {"new_embodiment": {"state": {}, "action": {}}}
    assert _statistics_for_tag(stats, "robodojo_arx_x5")["robodojo_arx_x5"] is stats["new_embodiment"]
    assert _statistics_for_tag(stats, "new_embodiment") is stats
    assert _statistics_for_tag({"libero_sim": {}}, "libero_sim") == {"libero_sim": {}}
    meta = EMBODIMENT_STAT_CONFIGS["robodojo_arx_x5"]["modality_meta"]
    assert meta["state"] == meta["action"] == {"left_arm": {"start": 0, "end": 7}, "right_arm": {"start": 7, "end": 14}}
    ckpt = os.environ.get("GR00T_N17_ROBODOJO_CKPT")
    if not ckpt:
        pytest.skip("set GR00T_N17_ROBODOJO_CKPT to the checkpoint dir for the processor_config check")
    official = json.loads((pathlib.Path(ckpt) / "processor_config.json").read_text())
    official = official["processor_kwargs"]["modality_configs"]["new_embodiment"]
    for modality in ("video", "state", "action", "language"):
        assert list(cfg[modality].delta_indices) == official[modality]["delta_indices"]
        assert list(cfg[modality].modality_keys) == official[modality]["modality_keys"]
    reps = [str(getattr(c.rep, "name", c.rep)) for c in cfg["action"].action_configs]
    assert reps == [c["rep"] for c in official["action"]["action_configs"]]
    embodiment_ids = json.loads((pathlib.Path(ckpt) / "embodiment_id.json").read_text())
    assert embodiment_ids["new_embodiment"] == EMBODIMENT_TAG_TO_PROJECTOR_INDEX["robodojo_arx_x5"]


def test_example_gr00t_config_matches_official_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/embodied/gr00t_n1_7/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
    )
    assert cfg["benchmark"]["action_bridge"] == "gr00t_n17_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == 16
    assert cfg["server"]["embodiment_tag"] == "robodojo_arx_x5" and cfg["server"]["chunk_execute_steps"] == 0
    assert cfg["server"]["use_bf16"] is True and "action_horizon" not in cfg["model"]


def test_gr00t_official_vendored_eval_transform_always_letterboxes():
    """The vendored GR00T eval transform starts with LetterBoxPad unconditionally (no flag)."""
    src = _ROBODOJO_ROOT / "XPolicyLab/policy/GR00T_N17/gr00t_n17/gr00t/model/gr00t_n1d7/image_augmentations.py"
    if not src.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the GR00T_N17 source check")
    text = src.read_text()
    body = text[text.index("def build_image_transformations_albumentations"):]
    assert "letter_box_transform" not in body.split("):", 1)[0]  # no switch in the signature
    eval_block = body[body.index("eval_transform = A.Compose("):]
    assert eval_block.index("LetterBoxPad()") < eval_block.index("SmallestMaxSize")


# ── Spatial_Forcing (official XPolicyLab/policy/Spatial_Forcing, open_sf = openpi + SF) ──
def test_spatial_forcing_official_config_is_absolute_pi05():
    cfg_py = _ROBODOJO_ROOT / "XPolicyLab/policy/Spatial_Forcing/open_sf/src/openpi/external_config/pi05sf_jax_robodojo_v21_offcache.py"
    if not cfg_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the Spatial_Forcing config check")
    text = cfg_py.read_text()
    assert "Pi0Config(pi05=True)" in text and "LeRobotAlohaDataConfig(" in text
    assert "adapt_to_pi=False" in text and "use_delta_joint_actions=False" in text
    deploy = yaml.safe_load((_ROBODOJO_ROOT / "XPolicyLab/policy/Spatial_Forcing/deploy.yml").read_text())
    assert deploy["train_config_name"] == "pi05sf_jax_robodojo_v21_offcache" and deploy["action_type"] == "joint"
    official = _ROBODOJO_ROOT / "XPolicyLab/policy/Spatial_Forcing/deploy.py"
    assert official.read_text() == (_ROBODOJO_ROOT / "XPolicyLab/policy/Pi_05/deploy.py").read_text()


def test_bridge_pi05_sf_payload_and_absolute_joint_action(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakePi05Client)
    sf = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "pi05_sf_joint14", "first_chunk_len": 50, "chunk_len": 50, "lf_port": 1}
    )
    sf.reset()
    out = sf.get_action(_obs(0))
    call = sf.client.calls[0]
    assert len(call["images"]) == 3 and np.asarray(call["images"][0]).shape == (224, 224, 3)
    # zero raw action -> zero joints (absolute, no delta anchoring), unlike pi05_joint14
    act = out["actions"][0]
    assert act["left_arm_joint_state"] == pytest.approx([0.0] * 6)
    assert act["right_ee_joint_state"] == pytest.approx([0.0])
    assert sf.episode_end_check == "action"


def test_example_pi05_sf_config_matches_official_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/embodied/pi05/eval/configs/robodojo/stack_bowls_spatial_forcing.yaml").read_text()
    )
    assert cfg["benchmark"]["action_bridge"] == "pi05_sf_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == cfg["model"]["action_horizon"] == 50
    assert cfg["server"]["chunk_execute_steps"] == 0 and cfg["server"]["eval_normalization_mode"] == "q99"


def test_bridge_gr00t_n16_payload_matches_official_n17_encode(monkeypatch):
    """No official N1.6 plugin: N1.6 follows the official GR00T_N17 adapter's state / camera order;
    the N1.6 model letterboxes in its own eval image transform, so the views go out env-native."""
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakeGr00tClient)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "gr00t_n16_joint14", "first_chunk_len": 16, "chunk_len": 16, "lf_port": 1}
    )
    assert not model.disable_action_cache and model.episode_end_check == "action"
    model.reset()
    outs = [model.get_action(_obs(i)) for i in range(17)]
    call = model.client.calls[0]
    assert [i for i, o in enumerate(outs) if o["chunk_end"]] == [15]
    expected = joint14_to_action_dict(np.linspace(-1, 1, 14, dtype=np.float32))
    for key, value in expected.items():
        np.testing.assert_allclose(outs[0]["actions"][0][key], value)
    enc = _official_gr00t_funcs()["_encode_observation"](_obs(0), "default")
    ref_state = np.concatenate([enc["state"]["left_arm"][0, 0], enc["state"]["right_arm"][0, 0]])
    assert call["state"].dtype == np.float32
    np.testing.assert_array_equal(call["state"], ref_state)
    for ours, key in zip(call["images"], ["front", "left_wrist", "right_wrist"]):
        np.testing.assert_array_equal(np.asarray(ours), enc["video"][key][0, 0])
    assert enc["language"]["annotation.human.task_description"] == [call["instructions"]]


def test_gr00t_n16_robodojo_modality_matches_n17():
    from loongforge.embodied.data.datasets.gr00t_n1_6.transforms import utils as n16
    from loongforge.embodied.data.datasets.gr00t_n1_7.transforms import gr00t_transform as n17

    assert n16.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["robodojo_arx_x5"] == n16.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["new_embodiment"]
    from loongforge.embodied.eval.factories.gr00t_n1_6_factory import _statistics_for_tag as n16_alias
    from loongforge.embodied.eval.factories.gr00t_n1_7_factory import _statistics_for_tag as n17_alias

    stats = {"new_embodiment": {"state": {}, "action": {}}}
    assert n16_alias(stats, "robodojo_arx_x5") == n17_alias(stats, "robodojo_arx_x5")
    assert n16.EMBODIMENT_STAT_CONFIGS["robodojo_arx_x5"]["modality_meta"] == n17.ROBODOJO_ARX_X5_MODALITY_META
    ours, ref = n16.MODALITY_CONFIGS["robodojo_arx_x5"], n17.MODALITY_CONFIGS["robodojo_arx_x5"]
    for modality in ("video", "state", "action", "language"):
        assert list(ours[modality].delta_indices) == list(ref[modality].delta_indices)
        assert list(ours[modality].modality_keys) == list(ref[modality].modality_keys)
    reps = lambda cfg: [str(getattr(c.rep, "name", c.rep)) for c in cfg["action"].action_configs]
    assert reps(ours) == reps(ref) == ["RELATIVE", "RELATIVE"]


def test_gr00t_n16_eval_transform_starts_with_letterbox():
    """The transform GrootN1d6Policy.predict_action applies (modeling_gr00t_n1_6.py)."""
    from loongforge.embodied.data.datasets.gr00t_n1_6.transforms.eagle3_model.image_augmentations import (
        build_image_transformations_albumentations,
    )

    _, eval_tf = build_image_transformations_albumentations(None, None, None, None, 256, 0.95)
    assert type(eval_tf.transforms[0]).__name__ == "LetterBoxPad"


def test_example_gr00t_n16_config_matches_n17_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/embodied/gr00t_n1_6/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
    )
    assert cfg["benchmark"]["action_bridge"] == "gr00t_n16_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == 16
    assert cfg["server"]["embodiment_tag"] == "robodojo_arx_x5" and cfg["server"]["chunk_execute_steps"] == 0
    assert "action_horizon" not in cfg["model"] and cfg["model"]["action_dim"] == 14


# ── DreamZero-AgiBot (official XPolicyLab/policy/DreamZero) ──
_DZ_DIR = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "DreamZero"


def _official_dreamzero_ns():
    """Pure helpers of the official adapter and its vendored groot transforms, taken from source."""
    import ast

    import torch
    from einops import rearrange

    model_py = _DZ_DIR / "model.py"
    if not model_py.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the DreamZero parity check")
    ns = {"np": np, "torch": torch, "Any": object, "rearrange": rearrange}
    tree = ast.parse(model_py.read_text())
    wanted = {"_pad_or_trim", "_stack_recent_frames", "_agibot_arm_slot_targets",
              "_xpolicylab_packed_to_agibot_state", "_agibot_to_xpolicylab_packed"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    nodes += [n for n in tree.body if isinstance(n, ast.Assign) and any(
        getattr(t, "id", "") in {"AGIBOT_STATE_DIM", "DEFAULT_IMAGE_SIZE", "_AGIBOT_J3_LOCKED_PER_ARM_INDEX",
                                 "_ARX_X5_ARM_TO_AGIBOT_ARM_SLOTS"} for t in n.targets)]
    exec(compile(ast.Module(nodes, []), str(model_py), "exec"), ns)
    sa_py = _DZ_DIR / "dreamzero/groot/vla/data/transform/state_action.py"
    sa = ast.parse(sa_py.read_text())
    exec(compile(ast.Module([n for n in sa.body if isinstance(n, ast.ClassDef) and n.name == "Normalizer"], []),
                 str(sa_py), "exec"), ns)
    dt_py = _DZ_DIR / "dreamzero/groot/vla/model/dreamzero/transform/dreamzero_cotrain.py"
    dt = ast.parse(dt_py.read_text())
    cls = next(n for n in dt.body if isinstance(n, ast.ClassDef) and n.name == "DreamTransform")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_prepare_video")
    ns["EmbodimentTag"] = argparse.Namespace(OXE_DROID="oxe_droid")
    exec(compile(ast.Module([fn], []), str(dt_py), "exec"), ns)
    ns["dreamzero_cotrain_src"] = dt_py.read_text()
    return ns


_DZ_ROBOT_INFO = {"arm_dim": [6, 6], "ee_dim": [1, 1]}


def _dz_stats(rng):
    from loongforge.embodied.eval.factories.dreamzero_robodojo import AGIBOT_ACTION_KEYS, AGIBOT_STATE_KEYS

    def block(keys):
        out = {}
        for key, dim in keys:
            q01 = rng.normal(size=dim) - 1.0
            q99 = q01 + rng.uniform(0.5, 2.0, size=dim)
            if key == "waist_lift":
                q99 = q01.copy()  # degenerate dim: the official normalizer passes it through
            out[key] = {"q01": q01.tolist(), "q99": q99.tolist()}
        return out

    return {"state": block(AGIBOT_STATE_KEYS), "action": block(AGIBOT_ACTION_KEYS)}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dreamzero_agibot_state_and_action_mapping_matches_official(seed):
    import torch

    from loongforge.embodied.eval.factories import dreamzero_robodojo as dz

    official = _official_dreamzero_ns()
    rng = np.random.default_rng(seed)
    joint14 = rng.normal(size=14).astype(np.float32)
    ref20 = official["_xpolicylab_packed_to_agibot_state"](joint14, _DZ_ROBOT_INFO)
    ours20 = dz.joint14_to_agibot_state(joint14)
    np.testing.assert_array_equal(ours20, ref20)

    raw = _dz_stats(rng)
    stats = dz.AgibotQ99(raw)
    ref_parts = []
    for key, x in dz.split_keys(ref20, dz.AGIBOT_STATE_KEYS).items():
        norm = official["Normalizer"]("q99", {k: list(v) for k, v in raw["state"][key].items()})
        ref_parts.append(norm.forward(torch.from_numpy(x[None].astype(np.float32))).numpy()[0])
    np.testing.assert_array_equal(stats.normalize_state(ours20), np.concatenate(ref_parts))

    chunk = rng.uniform(-1, 1, size=(48, 32)).astype(np.float32)
    ours_actions = stats.unnormalize_action(chunk[:, :22])
    joints = dz.agibot_chunk_to_joint14(ours_actions, ours20, 24)
    assert joints.shape == (24, 14)
    raw_state = dz.split_keys(ref20, dz.AGIBOT_STATE_KEYS)
    for step in (0, 7, 23):
        ref = {}
        for key, x in dz.split_keys(chunk[step:step + 1, :22], dz.AGIBOT_ACTION_KEYS).items():
            norm = official["Normalizer"]("q99", {k: list(v) for k, v in raw["action"][key].items()})
            value = norm.inverse(torch.from_numpy(x)).numpy()[0]
            ref[key] = value + raw_state[key] if key in dz.AGIBOT_RELATIVE_ACTION_KEYS else value
        packed = official["_agibot_to_xpolicylab_packed"](
            ref["left_arm_joint_position"], ref["right_arm_joint_position"],
            ref["left_effector_position"], ref["right_effector_position"], "joint", _DZ_ROBOT_INFO)
        np.testing.assert_allclose(joints[step], packed, rtol=0, atol=1e-6)


def test_dreamzero_frame_history_and_grid_match_official():
    import torch
    import torchvision.transforms.v2 as T

    from loongforge.embodied.eval.factories import dreamzero_robodojo as dz

    official = _official_dreamzero_ns()
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(6)]
    for n in (1, 3, 6):
        np.testing.assert_array_equal(dz.stack_recent_frames(frames[:n], 4),
                                      official["_stack_recent_frames"](frames[:n], 4))
    # VideoToTensor -> VideoCrop(eval CenterCrop, 0.95 of the 640x480 metadata) -> VideoResize(176x320,
    # linear, antialias) -> VideoToNumpy, with the torchvision v2 classes the vendored transform builds.
    views = [dz.stack_recent_frames(frames[i:i + 4], 4) for i in range(3)]
    ref_views = []
    for v in views:
        x = torch.from_numpy(v).to(torch.float32).div(255.0).permute(0, 3, 1, 2)
        x = T.Resize((176, 320), interpolation=T.InterpolationMode.BILINEAR, antialias=True)(T.CenterCrop((456, 608))(x))
        ref_views.append((x.permute(0, 2, 3, 1) * 255).to(torch.uint8).numpy())
    ours = [dz.agibot_view_transform(v) for v in views]
    for a, b in zip(ours, ref_views):
        np.testing.assert_array_equal(a, b)
    # ConcatTransform order [top_head, hand_left, hand_right] -> (T, V, H, W, C) -> DreamTransform grid.
    stub = argparse.Namespace(embodiment_tag="agibot")
    ref_grid = official["_prepare_video"](stub, {"video": np.stack(ref_views, axis=1)})
    ref_grid = np.transpose(ref_grid[0], (0, 2, 3, 1))  # (1, T, C, 2H, 2W) -> (T, 2H, 2W, C)
    np.testing.assert_array_equal(dz.agibot_grid(*ours), ref_grid)
    assert ref_grid.shape == (4, 352, 640, 3)


def test_dreamzero_agibot_prompt_matches_official_template():
    from loongforge.embodied.eval.factories import dreamzero_robodojo as dz

    src = _official_dreamzero_ns()["dreamzero_cotrain_src"]
    head = '"A multi-view video shows that a robot " + str(item).lower() + " '
    start = src.index(head) + len(head)
    middle = src[start:src.index('" + str(item).lower()', start)]
    instruction = "Pick up the  Bottles and throw them into the dustbin."
    lowered = instruction.lower()
    expected = " ".join(("A multi-view video shows that a robot " + lowered + " " + middle + lowered).split())
    assert dz.agibot_prompt(instruction) == expected


class _FakeDreamZeroInfer:
    def __init__(self):
        self.calls, self.resets = [], 0

    def predict(self, **kw):
        self.calls.append(kw)
        return np.zeros((1, 48, 32), dtype=np.float32)

    def reset(self):
        self.resets += 1


def test_dreamzero_robodojo_eval_model_schedule_and_session():
    from loongforge.embodied.eval.factories import dreamzero_robodojo as dz

    rng = np.random.default_rng(5)
    stats = dz.AgibotQ99(_dz_stats(rng))
    infer = _FakeDreamZeroInfer()
    model = dz.DreamZeroRoboDojoEvalModel(infer, stats, negative_prompt="neg")
    state = rng.normal(size=14).astype(np.float32)
    views = lambda i: [np.full((480, 640, 3), 10 * i + k, dtype=np.uint8) for k in range(3)]
    for step in range(30):
        out = model.predict_action([views(step)], ["Stack"], state=state, episode_id="ep0", episode_step=step)
        assert out.shape == (1, 14)
    assert len(infer.calls) == 2  # steps 0 and 24
    first, second = infer.calls
    assert first["apply_eval_image_transform"] is False and first["video"].shape == (4, 352, 640, 3)
    assert (first["video"][:, :176, :320] == 0).all()  # four copies of the first head frame (value 0)
    assert second["video"][-1, 0, 0, 0] == 240 and second["video"][0, 0, 0, 0] == 210  # steps 21..24
    assert first["state"].shape == (64,) and not first["state"][20:].any()
    # zero normalized action -> q99 midpoint; relative keys add the raw state.
    mid = {k: (np.asarray(v[0]) + np.asarray(v[1])) / 2 for k, v in stats.action.items()}
    raw20 = dz.joint14_to_agibot_state(state)
    raw = dz.split_keys(raw20, dz.AGIBOT_STATE_KEYS)
    expected = dz.agibot_to_joint14(mid["left_arm_joint_position"] + raw["left_arm_joint_position"],
                                    mid["right_arm_joint_position"] + raw["right_arm_joint_position"],
                                    mid["left_effector_position"], mid["right_effector_position"])
    np.testing.assert_allclose(out[0], expected, atol=1e-6)
    model.predict_action([views(0)], ["Stack"], state=state, episode_id="ep1")
    assert infer.resets == 0 and len(infer.calls) == 3  # new episode: buffers cleared, session kept
    reset_model = dz.DreamZeroRoboDojoEvalModel(infer, stats, "neg", reset_session_on_new_episode=True)
    reset_model.predict_action([views(0)], ["Stack"], state=state, episode_id="a")
    reset_model.predict_action([views(0)], ["Stack"], state=state, episode_id="b")
    assert infer.resets == 1


class _FakeDreamZeroClient(_FakePolicyClient):
    def predict_action(self, **payload):
        self.calls.append(payload)
        return {"ok": True, "data": {"actions": [np.linspace(-1, 1, 14, dtype=np.float32).tolist()],
                                     "inference_latency_ms": 5.0}}


def test_bridge_dreamzero_payload_every_step_and_chunk_end(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakeDreamZeroClient)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "dreamzero_joint14", "first_chunk_len": 24, "chunk_len": 24, "lf_port": 1}
    )
    assert model.disable_action_cache and model.episode_end_check == "action"
    model.reset()
    outs = [model.get_action(_obs(i)) for i in range(49)]
    assert [i for i, o in enumerate(outs) if o["chunk_end"]] == [23, 47]
    assert len(model.client.calls) == 49 and all(c["disable_action_cache"] for c in model.client.calls)
    call = model.client.calls[0]
    for ours, cam in zip(call["images"], ["cam_head", "cam_left_wrist", "cam_right_wrist"]):
        np.testing.assert_array_equal(ours, _obs(0)["vision"][cam]["color"])
    ref_state = np.concatenate([np.arange(6) * 0.1, [0.25], -np.arange(6) * 0.1, [0.75]]).astype(np.float32)
    np.testing.assert_array_equal(call["state"], ref_state)
    assert call["state"].dtype == np.float32 and call["instructions"] == ["stack the bowls"]


def test_example_dreamzero_config_matches_official_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/embodied/dreamzero/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
    )
    model = cfg["model"]
    assert cfg["benchmark"]["action_bridge"] == "dreamzero_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == model["eval_action_horizon"] == 24
    assert model["eval_protocol"] == "robodojo_agibot" and model["backbone_variant"] == "wan21_14b"
    assert model["eval_video_history"] == 4 and model["eval_num_inference_timesteps"] == 4
    assert model["reset_session_on_new_episode"] is False
    official = yaml.safe_load((_DZ_DIR / "deploy.yml").read_text()) if (_DZ_DIR / "deploy.yml").is_file() else None
    if official:
        assert official["action_horizon"] == model["eval_action_horizon"] and official["video_history"] == model["eval_video_history"]
        assert official["skip_img_transform"] is False and official["native_dojo_action"] is False


# ── eval_batch: several envs per Isaac Sim process (LoongForgeBatch plugin) ──
class _FakeBatchEnv:
    """Batched env: env i ends after ``lengths[i]`` actions; records the call order."""

    def __init__(self, lengths):
        self.lengths = list(lengths)
        self.taken = [0] * len(lengths)
        self.calls = []

    def _running(self):
        return [i for i, n in enumerate(self.lengths) if self.taken[i] < n]

    def is_episode_end(self):
        self.calls.append("end?")
        return not self._running()

    def get_running_env_idx_list(self):
        return self._running()

    def get_obs_batch(self, env_idx_list=None):
        self.calls.append(("obs", tuple(env_idx_list)))
        return [{"env_idx": i, "t": self.taken[i]} for i in env_idx_list]

    def take_action_batch(self, actions, env_idx_list):
        self.calls.append(("act", tuple(env_idx_list), tuple(a["i"] for a in actions)))
        for i in env_idx_list:
            if self.taken[i] < self.lengths[i]:
                self.taken[i] += 1


class _BatchChunkClient:
    """Official-style client: ``get_action_batch`` returns ``chunk`` actions per env."""

    def __init__(self, chunk=24):
        self.chunk = chunk
        self.step = {}

    def call(self, func_name, obs=None):
        if func_name != "get_action_batch":
            return None
        out = []
        for idx in obs:
            start = self.step.get(idx, 0)
            out.append([{"i": start + k} for k in range(self.chunk)])
            self.step[idx] = start + self.chunk
        return out


@pytest.fixture
def timing_deploy(monkeypatch, tmp_path):
    """Load the real deploy loop with deterministic clocks and no optional imports."""
    timing_path = tmp_path / "stage_timing.jsonl"
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_STAGE_TIMING", str(timing_path))
    monkeypatch.delenv("LOONGFORGE_NVTX", raising=False)
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY", raising=False)
    deploy = _load_module(_DEPLOY_MODULE, "lf_robodojo_timing")
    monkeypatch.setattr(deploy.time, "time", iter(range(1700000000, 1700010000)).__next__)
    monkeypatch.setattr(deploy.time, "perf_counter", iter(range(100, 10000)).__next__)
    return deploy, timing_path


def _timing_loop_case(batch):
    if batch:
        return _FakeBatchEnv([3, 3]), _BatchChunkClient(24), "eval_one_episode_batch", "take_action_batch"
    return _FakeEnv(3), _StepClient(), "eval_one_episode", "take_action"


def _fail_third_action(monkeypatch, env, action_method, error):
    take_action = getattr(env, action_method)
    calls = []

    def failing_action(*args):
        take_action(*args)
        calls.append(args)
        if len(calls) == 3:
            raise error

    monkeypatch.setattr(env, action_method, failing_action)
    return calls


def _record_timing_client_calls(monkeypatch, env, client):
    original_call = client.call
    calls = []

    def recording_call(func_name, obs=None):
        calls.append((func_name, len(env.calls)))
        return original_call(func_name, obs)

    monkeypatch.setattr(client, "call", recording_call)
    return calls


def _assert_timing_client_order(calls, batch):
    if batch:
        assert calls == [
            ("reset", 0), ("update_obs_batch", 2), ("get_action_batch", 2),
            ("update_obs_batch", 5), ("update_obs_batch", 8),
        ]
    else:
        assert calls == [
            ("reset", 0), ("get_action", 2), ("get_action", 5), ("get_action", 8),
        ]


def _assert_three_action_trace(env, batch, completed):
    if batch:
        expected = [
            "end?", ("obs", (0, 1)), ("act", (0, 1), (0, 0)),
            "end?", ("obs", (0, 1)), ("act", (0, 1), (1, 1)),
            "end?", ("obs", (0, 1)), ("act", (0, 1), (2, 2)),
        ]
        assert env.taken == [3, 3]
    else:
        expected = ["end?", "obs", "act0", "end?", "obs", "act1", "end?", "obs", "act2"]
        assert env.taken == 3
    assert env.calls == expected + (["end?", "end?"] if completed else [])


def _assert_timing_record(record, batch, completed):
    expected = {
        "policy_reset": 1, "is_episode_end": 5 if completed else 3,
        "get_obs": 3, "get_action": 1 if batch else 3, "take_action": 3,
    }
    if batch:
        expected["update_obs"] = 3
        assert record["n_envs"] == 2
        assert record["chunk_start_obs_only"] is False
    assert record["stage_calls"] == expected
    # Every timed call spans exactly one tick, including the one that raised.
    assert record["stage_sec"] == {stage: float(calls) for stage, calls in expected.items()}
    assert record["episode_start_epoch"] == 1700000000
    assert record["episode_sec"] >= sum(expected.values())
    assert record["pid"] == os.getpid()
    assert "process_start_epoch" in record


@pytest.mark.parametrize("batch", [False, True])
def test_deploy_timing_normal_keeps_original_file_contract(timing_deploy, monkeypatch, batch):
    deploy, timing_path = timing_deploy
    env, client, loop, _ = _timing_loop_case(batch)
    client_calls = _record_timing_client_calls(monkeypatch, env, client)
    assert getattr(deploy, loop)(env, client) is None
    _assert_three_action_trace(env, batch, completed=True)
    _assert_timing_client_order(client_calls, batch)
    lines = timing_path.read_text().splitlines()
    assert len(lines) == 1  # No per-action IO or extra normal records.
    record = json.loads(lines[0])
    _assert_timing_record(record, batch, completed=True)
    expected_keys = {
        "pid", "process_start_epoch", "episode_start_epoch",
        "episode_sec", "stage_sec", "stage_calls",
    }
    if batch:
        expected_keys.update(("n_envs", "chunk_start_obs_only"))
    assert set(record) == expected_keys
    assert not pathlib.Path(str(timing_path) + ".failed.jsonl").exists()


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError, KeyboardInterrupt, SystemExit])
def test_deploy_timing_third_action_failure_is_separate_and_reraised(
    timing_deploy, monkeypatch, tmp_path, batch, copied, error_type,
):
    deploy, timing_path = timing_deploy
    if copied:
        copied_path = tmp_path / "deploy.py"
        copied_path.write_bytes(_DEPLOY_MODULE.read_bytes())
        deploy = _load_module(copied_path, "lf_copied_robodojo_timing")
    env, client, loop, action_method = _timing_loop_case(batch)
    error = error_type("physical third action failure")
    client_calls = _record_timing_client_calls(monkeypatch, env, client)
    calls = _fail_third_action(monkeypatch, env, action_method, error)
    with pytest.raises(error_type) as caught:
        getattr(deploy, loop)(env, client)
    assert caught.value is error
    assert caught.value.__cause__ is None
    assert len(calls) == 3
    _assert_three_action_trace(env, batch, completed=False)
    _assert_timing_client_order(client_calls, batch)
    assert not timing_path.exists()
    failed_path = pathlib.Path(str(timing_path) + ".failed.jsonl")
    assert failed_path.is_file(), "failed loop must preserve all three calls in the separate sidecar"
    lines = failed_path.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["completed"] is False
    assert record["error_type"] == error_type.__name__
    _assert_timing_record(record, batch, completed=False)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("io_stage", ["open", "write"])
@pytest.mark.parametrize("io_error_type", [OSError, KeyboardInterrupt])
def test_deploy_timing_failed_io_never_masks_physical_exception(
    timing_deploy, monkeypatch, batch, io_stage, io_error_type,
):
    deploy, timing_path = timing_deploy
    env, client, loop, action_method = _timing_loop_case(batch)
    error = RuntimeError("physical error must win over telemetry")
    _fail_third_action(monkeypatch, env, action_method, error)
    attempts = []
    original_open = open

    class FailingFile:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, data):
            raise io_error_type("sidecar write failed")

    def failing_open(path, mode="r", *args, **kwargs):
        if path != str(timing_path) + ".failed.jsonl":
            return original_open(path, mode, *args, **kwargs)
        attempts.append((path, mode))
        if io_stage == "open":
            raise io_error_type("sidecar open failed")
        return FailingFile()

    monkeypatch.setattr(deploy, "open", failing_open, raising=False)
    with pytest.raises(RuntimeError) as caught:
        getattr(deploy, loop)(env, client)
    assert caught.value is error
    assert caught.value.__context__ is None
    assert attempts == [(str(timing_path) + ".failed.jsonl", "a")]
    assert not timing_path.exists()


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_deploy_timing_unset_does_no_io(timing_deploy, monkeypatch, batch, fails):
    deploy, timing_path = timing_deploy
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_STAGE_TIMING")
    deploy = _load_module(_DEPLOY_MODULE, "lf_robodojo_without_timing")
    env, client, loop, action_method = _timing_loop_case(batch)
    attempts = []

    def unexpected_open(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("timing disabled must not access files or /proc")

    monkeypatch.setattr(deploy, "open", unexpected_open, raising=False)
    if fails:
        error = RuntimeError("third action failed with timing off")
        _fail_third_action(monkeypatch, env, action_method, error)
        with pytest.raises(RuntimeError) as caught:
            getattr(deploy, loop)(env, client)
        assert caught.value is error
    else:
        getattr(deploy, loop)(env, client)
    assert attempts == []
    assert not timing_path.exists()
    assert not pathlib.Path(str(timing_path) + ".failed.jsonl").exists()


@pytest.mark.parametrize("batch", [False, True])
def test_deploy_timing_normal_io_failure_retains_original_behavior(
    timing_deploy, monkeypatch, batch,
):
    deploy, timing_path = timing_deploy
    env, client, loop, _ = _timing_loop_case(batch)
    error = OSError("normal timing IO failure")
    attempts = []

    def failing_open(path, mode="r", *args, **kwargs):
        attempts.append((path, mode))
        raise error

    monkeypatch.setattr(deploy, "open", failing_open, raising=False)
    with pytest.raises(OSError) as caught:
        getattr(deploy, loop)(env, client)
    assert caught.value is error
    assert attempts[-1] == (str(timing_path), "a")
    assert not any(path.endswith(".failed.jsonl") for path, _ in attempts)
    _assert_three_action_trace(env, batch, completed=True)


@pytest.mark.parametrize("batch", [False, True])
def test_deploy_timing_untimed_loop_error_still_records_executed_stages(
    timing_deploy, monkeypatch, batch,
):
    deploy, timing_path = timing_deploy
    env, client, loop, _ = _timing_loop_case(batch)
    original_call = client.call

    def malformed_actions(func_name, obs=None):
        if func_name in {"get_action", "get_action_batch"}:
            return [] if batch else {}
        return original_call(func_name, obs)

    monkeypatch.setattr(client, "call", malformed_actions)
    error_type = IndexError if batch else KeyError
    with pytest.raises(error_type):
        getattr(deploy, loop)(env, client)
    assert not timing_path.exists()
    record = json.loads(pathlib.Path(str(timing_path) + ".failed.jsonl").read_text())
    assert record["completed"] is False
    assert record["error_type"] == error_type.__name__
    assert record["stage_calls"]["get_action"] == 1
    assert "take_action" not in record["stage_calls"]


@pytest.mark.parametrize("batch", [False, True])
def test_deploy_timing_reset_before_loop_is_outside_failure_boundary(
    timing_deploy, monkeypatch, batch,
):
    deploy, timing_path = timing_deploy
    env, client, loop, _ = _timing_loop_case(batch)
    error = RuntimeError("reset failed before entering loop")

    def failing_reset(*args, **kwargs):
        raise error

    monkeypatch.setattr(client, "call", failing_reset)
    with pytest.raises(RuntimeError) as caught:
        getattr(deploy, loop)(env, client)
    assert caught.value is error
    assert env.calls == []
    assert not timing_path.exists()
    assert not pathlib.Path(str(timing_path) + ".failed.jsonl").exists()


def test_deploy_timing_initial_batch_env_count_is_outside_failure_boundary(
    timing_deploy, monkeypatch,
):
    deploy, timing_path = timing_deploy
    env = _FakeBatchEnv([3, 3])
    error = RuntimeError("initial env count failed before entering loop")

    def failing_env_count():
        raise error

    monkeypatch.setattr(env, "get_running_env_idx_list", failing_env_count)
    with pytest.raises(RuntimeError) as caught:
        deploy.eval_one_episode_batch(env, _BatchChunkClient())
    assert caught.value is error
    assert env.calls == []
    assert not timing_path.exists()
    assert not pathlib.Path(str(timing_path) + ".failed.jsonl").exists()


@pytest.mark.parametrize("batch", [False, True])
def test_deploy_timing_failures_append_without_changing_prior_normal_record(
    timing_deploy, monkeypatch, batch,
):
    deploy, timing_path = timing_deploy
    env, client, loop, _ = _timing_loop_case(batch)
    getattr(deploy, loop)(env, client)
    normal = timing_path.read_bytes()
    for attempt in range(2):
        env, client, loop, action_method = _timing_loop_case(batch)
        error = RuntimeError(f"third action failure attempt {attempt}")
        _fail_third_action(monkeypatch, env, action_method, error)
        with pytest.raises(RuntimeError) as caught:
            getattr(deploy, loop)(env, client)
        assert caught.value is error
    assert timing_path.read_bytes() == normal
    failed = [
        json.loads(line)
        for line in pathlib.Path(str(timing_path) + ".failed.jsonl").read_text().splitlines()
    ]
    assert len(failed) == 2
    assert [record["episode_start_epoch"] for record in failed] == [1700000001, 1700000002]
    assert all(record["stage_calls"]["take_action"] == 3 for record in failed)
    assert all(record["completed"] is False for record in failed)


@pytest.mark.parametrize("lengths", [[5, 30, 48], [24, 24], [60, 1, 25, 49]])
def test_batch_plugin_replays_official_fastwam_batch_call_order(lengths):
    ours = _load_module(_DEPLOY_MODULE, "lf_robodojo_batch_deploy")
    env_ours = _FakeBatchEnv(lengths)
    ours.eval_one_episode_batch(env_ours, _BatchChunkClient(24))
    assert env_ours.taken == lengths
    official_path = _ROBODOJO_ROOT / "XPolicyLab" / "policy" / "FastWAM" / "deploy.py"
    if not official_path.is_file():
        pytest.skip("set ROBODOJO_ROOT to a RoboDojo checkout for the parity check")
    official = _load_module(official_path, "official_fastwam_batch_deploy")
    env_official = _FakeBatchEnv(lengths)
    official.eval_one_episode_batch(env_official, _BatchChunkClient(24))
    assert env_ours.calls == env_official.calls


@pytest.mark.parametrize("lengths", [[5, 30, 48], [24, 24], [60, 1, 25, 49]])
def test_batch_plugin_chunk_start_obs_only(monkeypatch, lengths):
    """With the switch on, observations come only at chunk starts; actions and ends are unchanged."""
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY", "1")
    on = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy_obs_once")
    env_on = _FakeBatchEnv(lengths)
    on.eval_one_episode_batch(env_on, _BatchChunkClient(24))
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY")
    off = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy_obs_every")
    env_off = _FakeBatchEnv(lengths)
    off.eval_one_episode_batch(env_off, _BatchChunkClient(24))
    assert env_on.taken == env_off.taken == lengths
    actions_on = [call for call in env_on.calls if call[0] == "act"]
    assert actions_on == [call for call in env_off.calls if call[0] == "act"]
    assert env_on.calls.count("end?") == env_off.calls.count("end?")
    # One observation per chunk, and every one is followed directly by that chunk's first action.
    observed = [i for i, call in enumerate(env_on.calls) if call[0] == "obs"]
    assert len(observed) == -(-max(lengths) // 24)
    for index in observed:
        following = next(call for call in env_on.calls[index + 1:] if call != "end?")
        assert following[0] == "act" and set(following[1]) == set(env_on.calls[index][1])


def test_plan_robodojo_units_and_lpt_long():
    from loongforge.embodied.eval.orchestrator.planning import plan_shards

    config = {"benchmark": {
        "name": "robodojo",
        "task_episodes": {"short": 10, "long": 5, "mid": 10},
        "task_layout_ids": {"mid": [0, 1, 2, 3, 4, 5, 6, 8, 9, 10]},
        "episodes_per_chunk": 5,
        "plan_order": "lpt_long",
        "task_est_sec": {"short": 40, "long": 400, "mid": 100},
        "long_task_est_sec": 300,
        "long_task_episodes_per_chunk": 2,
    }}
    shards = plan_shards(config, 16)
    ids = [shard["id"] for shard in shards]
    assert ids[:3] == ["long/eps=0-1", "long/eps=2-3", "long/eps=4-4"]  # the long task goes first
    assert ids[3:] == ["mid/eps=0-4", "short/eps=0-4", "mid/eps=5-9", "short/eps=5-9"]
    assert shards[5]["overrides"]["benchmark"] == {
        "task_name": "mid", "layout_ids": [5, 6, 8, 9, 10], "episode_offset": 5, "eval_num": 5
    }
    assert sum(shard["expected"] for shard in shards) == 25


def test_coordinator_unit_config_and_repair_for_robodojo():
    from loongforge.embodied.eval.orchestrator import coordinator

    config = {"benchmark": {"name": "robodojo", "task_episodes": {"t": 2}}, "run": {"run_id": "lf_x"},
              "servers": [{"gpus": [0]}], "pools": {"gpu_sim": {"n_sims_per_server": 2}}}
    shard = {"id": "t/eps=0-2", "expected": 3, "overrides": {"benchmark": {
        "task_name": "t", "layout_ids": [4, 5, 6], "episode_offset": 4, "eval_num": 3}}}
    cfg = coordinator._shard_config(config, shard, "ws://127.0.0.1:6000", "/tmp/out", gpu=3,
                                    pin_gpu=True, worker_index=4)
    assert cfg["run"]["run_id"] == "lf_x_w4" and cfg["run"]["cuda_visible_devices"] == "3"
    assert cfg["benchmark"]["layout_ids"] == [4, 5, 6]
    assert coordinator._resolve_placement(config)[4] is True  # a GPU-sim family: sims pinned
    # A repair round re-runs the missing layout, not a shifted offset.
    repairs = coordinator._repair_shards(shard, chunk=1, slots=[2])
    assert [r["overrides"]["benchmark"]["layout_ids"] for r in repairs] == [[6]]
    assert repairs[0]["overrides"]["benchmark"]["episode_offset"] == 6
    assert repairs[0]["overrides"]["benchmark"]["eval_num"] == 1 and repairs[0]["expected"] == 1
    # Slots are derived from the records: the skipped layout counts as covered, 5 is missing.
    records = [[
        {"episode_idx": 4, "episode_id": "robodojo/t/seed0/ep0004"},
        {"episode_idx": 6, "episode_id": "robodojo/t/seed0/layout0006_skipped", "skipped": True},
    ]]
    assert coordinator._missing_slots("t/eps=0-2", 3, [shard], records) == [1]


def test_runner_chunk_start_obs_only_switch(tmp_path):
    args = _runner_args(tmp_path)
    args.run_id, args.eval_batch, args.chunk_start_obs_only = "rid", True, False
    assert robodojo_runner.CHUNK_START_OBS_ONLY_ENV not in robodojo_runner.sim_client_env(args)
    args.chunk_start_obs_only = True
    assert robodojo_runner.sim_client_env(args)[robodojo_runner.CHUNK_START_OBS_ONLY_ENV] == "1"
    config = {"benchmark": {"name": "robodojo", "task_name": "stack_bowls",
                            "chunk_start_obs_only": True, "eval_batch": False}}
    with pytest.raises(ValueError, match="chunk_start_obs_only"):
        robodojo_runner._apply_config(robodojo_runner.build_argparser().parse_args([]), config)


def test_batch_plugin_chunk_start_obs_only_render_sync_and_timing(monkeypatch, tmp_path):
    """When obs_manager.render_for_capture exists, default stride=1 syncs every skipped step."""
    timing_path = tmp_path / "stage_timing.jsonl"
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_STAGE_TIMING", str(timing_path))
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY", "1")
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", raising=False)
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_TAIL_RENDERS", raising=False)
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_FLUSH_PASSES", raising=False)
    deploy = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy_obs_sync_stride1")

    class _ObsManager:
        def __init__(self):
            self.renders = 0

        def render_for_capture(self):
            self.renders += 1

    env = _FakeBatchEnv([10, 10])
    env.obs_manager = _ObsManager()
    deploy.eval_one_episode_batch(env, _BatchChunkClient(4))
    # 10 steps with chunk_size=4 -> chunks of [4, 4, 2] -> skipped steps = 3 + 3 + 1 = 7
    assert env.taken == [10, 10]
    assert env.obs_manager.renders == 7
    assert len([c for c in env.calls if c[0] == "obs"]) == 3
    rec = json.loads(timing_path.read_text().splitlines()[0])
    assert rec["chunk_start_obs_only"] is True
    assert rec["stage_calls"]["get_obs"] == 3
    assert rec["stage_calls"]["update_obs"] == 3
    assert rec["stage_calls"]["flush_render"] == 7

    # Verify custom stride=0 + tail=1 + flush_passes=2 and runner env propagation.
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", "0")
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_TAIL_RENDERS", "1")
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_FLUSH_PASSES", "2")
    deploy_custom = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy_obs_sync_custom")
    env2 = _FakeBatchEnv([10, 10])
    env2.obs_manager = _ObsManager()
    deploy_custom.eval_one_episode_batch(env2, _BatchChunkClient(4))
    # chunk 1 (4 steps): tail(1) at idx=2 + flush(2) at idx=3 -> 3
    # chunk 2 (4 steps): tail(1) at idx=2 + flush(2) at idx=3 -> 3
    # chunk 3 (2 steps): idx=0 remaining=3 (not <=1), idx=1 ended=True (no flush) -> 0
    assert env2.obs_manager.renders == 6

    args = _runner_args(tmp_path)
    args.run_id, args.eval_batch, args.chunk_start_obs_only = "rid", True, True
    args.chunk_obs_render_stride, args.chunk_obs_tail_renders, args.chunk_obs_flush_passes = 1, 0, 0
    sim_env = robodojo_runner.sim_client_env(args)
    assert sim_env[robodojo_runner.CHUNK_OBS_RENDER_STRIDE_ENV] == "1"
    assert sim_env[robodojo_runner.CHUNK_OBS_TAIL_RENDERS_ENV] == "0"
    assert sim_env[robodojo_runner.CHUNK_OBS_FLUSH_PASSES_ENV] == "0"



class _FakeChunkClient(_FakePolicyClient):
    """Returns a whole 24-action chunk, as the server does for ``return_action_chunk``."""

    def predict_action(self, **payload):
        self.calls.append(payload)
        chunk = np.tile(np.linspace(-1, 1, 14, dtype=np.float32), (24, 1))
        return {"ok": True, "data": {"actions": chunk.tolist(), "inference_latency_ms": 5.0}}


class _FakeChunkClientPerEnv(_FakeChunkClient):
    """Counts how many connections the bridge opens (``batch_parallel``: one per env)."""

    instances: list = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _FakeChunkClientPerEnv.instances.append(self)


@pytest.mark.parametrize("parallel", [False, True])
def test_bridge_batch_one_request_per_env_per_chunk(monkeypatch, tmp_path, parallel):
    import loongforge.embodied.eval.transport as transport

    _FakeChunkClientPerEnv.instances = []
    monkeypatch.setattr(transport, "PolicyClient", _FakeChunkClientPerEnv)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "fastwam_joint14", "first_chunk_len": 24,
         "chunk_len": 24, "lf_port": 1, "episode_tag": "u3", "batch_parallel": parallel,
         "trace_dir": str(tmp_path / "trace")}
    )
    model.reset()
    model.update_obs_batch([{**_obs(0), "env_idx": 0}, {**_obs(1), "env_idx": 2}])
    out = model.get_action_batch([0, 2])
    assert [len(actions) for actions in out] == [24, 24]
    model.update_obs_batch([{**_obs(2), "env_idx": 2}])
    out2 = model.get_action_batch([2])
    assert len(out2[0]) == 24
    calls = [call for client in _FakeChunkClientPerEnv.instances for call in client.calls]
    assert len(calls) == 3 and sorted(call["episode_step"] for call in calls) == [0, 0, 24]
    assert {call["episode_id"] for call in calls} == {
        "robodojo/stack_bowls/seed0/u3/b0000e00",
        "robodojo/stack_bowls/seed0/u3/b0000e02",
    }
    assert all(call["return_action_chunk"] for call in calls)
    # batch_parallel opens one connection per env on top of the shared one, so the
    # server-side batcher sees the envs' requests at the same time.
    assert len(_FakeChunkClientPerEnv.instances) == (3 if parallel else 1)
    model.reset()  # the next batch runs new episodes
    model.update_obs_batch([{**_obs(0), "env_idx": 0}])
    model.get_action_batch([0])
    calls = [call for client in _FakeChunkClientPerEnv.instances for call in client.calls]
    assert any(
        call["episode_id"].endswith("b0001e00") and call["episode_step"] == 0 for call in calls
    )
    assert sorted(p.name for p in (tmp_path / "trace").iterdir()) == [
        "b0000e00.jsonl", "b0000e02.jsonl", "b0001e00.jsonl"
    ]


def test_bridge_batch_requires_an_observation(monkeypatch):
    import loongforge.embodied.eval.transport as transport

    monkeypatch.setattr(transport, "PolicyClient", _FakeChunkClient)
    model = RoboDojoPolicyModel(
        {"task_name": "stack_bowls", "action_bridge": "fastwam_joint14", "first_chunk_len": 24,
         "chunk_len": 24, "lf_port": 1}
    )
    model.reset()
    with pytest.raises(RuntimeError):
        model.get_action_batch([0])


def test_runner_eval_batch_plugin_and_deploy_config(tmp_path):
    args = _runner_args(tmp_path)
    args.eval_batch, args.num_envs = True, 6
    args.policy_server_port = 62300
    args.robodojo_root = str(tmp_path / "rd")
    args.additional_info, args.run_id = "x", "rid"
    cfg = robodojo_runner.write_policy_deploy_config(args, tmp_path / "deploy.yml")
    assert cfg["policy_name"] == "LoongForgeBatch" and cfg["eval_batch"] is True
    assert cfg["batch_parallel"] is False and cfg["episode_tag"] == "rid"
    args.batch_parallel = True
    assert robodojo_runner.write_policy_deploy_config(args, tmp_path / "deploy.yml")["batch_parallel"] is True
    assert robodojo_runner.result_dir(args).parts[-4] == "LoongForgeBatch"
    assert robodojo_runner.plugin_name(argparse.Namespace(eval_batch=False)) == "LoongForge"


def _write_official_eval_policy(root: pathlib.Path) -> pathlib.Path:
    script = root / "scripts" / "eval_policy.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "#!/bin/bash\n"
        f"{robodojo_runner._EVAL_POLICY_ROOT_LINE}\n"
        'sim_cfg_file="$PROJECT_ROOT/env_cfg/sim/sim_config.yml"\n'
        f"{robodojo_runner._EVAL_POLICY_NUM_ENVS_PREFIX}\n"
        'echo "$num_envs"\n',
        encoding="utf-8",
    )
    return script


def test_runner_eval_policy_copy_changes_only_two_lines(tmp_path):
    args = _runner_args(tmp_path)
    args.robodojo_root = str(tmp_path / "rd")
    official = _write_official_eval_policy(pathlib.Path(args.robodojo_root))
    args.eval_batch, args.num_envs, args.eval_num = True, 6, 0
    copy = robodojo_runner.eval_policy_script(args)
    assert copy.name == "eval_policy_num_envs.sh"
    original_lines = official.read_text().splitlines()
    copy_lines = copy.read_text().splitlines()
    differing = [i for i, (a, b) in enumerate(zip(original_lines, copy_lines)) if a != b]
    assert len(original_lines) == len(copy_lines) and len(differing) == 2
    assert 'num_envs="6"' in copy_lines[differing[1]]
    assert str((tmp_path / "rd").resolve()) in copy_lines[differing[0]]
    # never more envs than the run has episodes
    args.eval_num = 3
    assert 'num_envs="3"' in robodojo_runner.eval_policy_script(args).read_text()
    # one env per process keeps the official script
    args.eval_batch = False
    assert robodojo_runner.eval_policy_script(args) == official
    # a changed official script fails instead of running something unintended
    args.eval_batch = True
    official.write_text("#!/bin/bash\necho hi\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        robodojo_runner.eval_policy_script(args)


def test_runner_zenity_hang_needs_no_step_progress(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(robodojo_runner.time, "time", lambda: clock[0])
    log = tmp_path / "sim.log"
    log.write_text("env0 step: 5 / 100\n", encoding="utf-8")
    since: dict = {}
    assert not robodojo_runner._zenity_hung(log, since)  # no crash dialog yet
    with log.open("a", encoding="utf-8") as handle:
        handle.write("/bin/bash: line 1: zenity: command not found\n")
    assert not robodojo_runner._zenity_hung(log, since) and "t" in since
    # the crash reporter keeps writing, but the sim makes no progress
    with log.open("a", encoding="utf-8") as handle:
        handle.write("[Warning] [carb.crashreporter-breakpad.plugin] Uploading minidump\n")
    clock[0] += robodojo_runner.ZENITY_HANG_SEC + 1
    assert robodojo_runner._zenity_hung(log, since)
    # step progress after the dialog clears the watchdog
    since.clear()
    log.write_text("zenity: command not found\n", encoding="utf-8")
    assert not robodojo_runner._zenity_hung(log, since)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("env0 step: 6 / 100\n")
    clock[0] += robodojo_runner.ZENITY_HANG_SEC + 1
    assert not robodojo_runner._zenity_hung(log, since) and not since


def test_runner_detects_kit_shutdown_hang(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(robodojo_runner.time, "time", lambda: clock[0])
    log = tmp_path / "sim.log"
    log.write_text("env0 step: 5 / 100\n", encoding="utf-8")
    since: dict = {}
    assert not robodojo_runner._shutdown_hung(log, since)
    log.write_text("Simulation App Shutting Down\n", encoding="utf-8")
    assert not robodojo_runner._shutdown_hung(log, since)
    clock[0] += robodojo_runner.SHUTDOWN_HANG_SEC + 1
    assert robodojo_runner._shutdown_hung(log, since)


def test_runner_detects_cold_startup_hang_ignoring_prior_unit_steps(tmp_path, monkeypatch):
    clock = [2000.0]
    monkeypatch.setattr(robodojo_runner.time, "time", lambda: clock[0])
    log = tmp_path / "official.log"
    # Prior resident unit already wrote step progress before the new dispatch.
    log.write_text("env0 step: 10 / 100\n(eval completed)\n", encoding="utf-8")
    state = {"t0": clock[0], "pos": log.stat().st_size, "progressed": False}

    assert not robodojo_runner._startup_hung(log, state)
    # Appending init logs without "step: " must not clear the watchdog.
    with log.open("a", encoding="utf-8") as handle:
        handle.write("Physics step-size : 0.004\n")
    clock[0] += robodojo_runner.STARTUP_HANG_SEC - 1
    assert not robodojo_runner._startup_hung(log, state)
    clock[0] += 2
    assert robodojo_runner._startup_hung(log, state)


def test_runner_startup_watchdog_clears_on_first_step(tmp_path, monkeypatch):
    clock = [3000.0]
    monkeypatch.setattr(robodojo_runner.time, "time", lambda: clock[0])
    log = tmp_path / "official.log"
    state = {"t0": clock[0], "pos": 0, "progressed": False}
    log.write_text("Isaac Sim booting...\n", encoding="utf-8")
    assert not robodojo_runner._startup_hung(log, state)
    with log.open("a", encoding="utf-8") as handle:
        handle.write("env0 step: 1 / 100\n")
    assert not robodojo_runner._startup_hung(log, state)
    clock[0] += robodojo_runner.STARTUP_HANG_SEC + 100
    assert not robodojo_runner._startup_hung(log, state)
    assert state["progressed"] is True


def test_runner_client_completed_line(tmp_path):
    log = tmp_path / "sim.log"
    log.write_text("env0 step: 5 / 100\n", encoding="utf-8")
    assert not robodojo_runner.client_completed(log)
    log.write_text("all done (eval completed)\n", encoding="utf-8")
    assert robodojo_runner.client_completed(log)


# Agreed normal seams: builder, CPU evidence, public official subprocess,
# runner -> missing-slot repair, and same-run retry -> coordinator coverage.
def _normal_args(tmp_path):
    args = _runner_args(tmp_path)
    args.robodojo_root = str(tmp_path / "official")
    args.robodojo_python = args.policy_python = sys.executable
    args.loongforge_root = str(_REPO_ROOT)
    args.run_id, args.additional_info = "normal_literal", "ckpt_name=x"
    args.layout_ids, args.eval_num, args.episode_offset = [4, 5], 2, 10
    args.policy_server_port = 0
    args.sim_env = {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    return args


def _normal_completion(args):
    manifest = robodojo_runner.result_dir(args).parent / f"_resume_{args.run_id}.json"
    relative = manifest.relative_to(pathlib.Path(args.robodojo_root))
    return f"[main] removed resume manifest {relative} (eval completed)\n"


@pytest.mark.parametrize("details", [{}, {"0": {"layout_id": 5, "success": False, "score": 0.4}}])
def test_build_records_rc0_unstable0_does_not_synthesize_skips(tmp_path, details):
    args = _normal_args(tmp_path)
    payload = {"details": details, "_official_completed": True,
               "success_nums": 0, "fail_nums": len(details), "unstable_nums": 0}
    rows = robodojo_runner.build_records(args, payload, 0, 1)
    assert all(not row.get("skipped") for row in rows)
    assert len(rows) == len(details)


@pytest.mark.parametrize("scenario", [
    "matching", "wrong_run", "wrong_task", "wrong_env", "wrong_seed", "wrong_plugin",
    "old_restart_counts", "missing_counts", "json_forgery", "last_not_max",
])
def test_normal_completion_counts_are_correlated_to_run_and_final_invocation(tmp_path, scenario):
    args = _normal_args(tmp_path)
    result_path = robodojo_runner.result_dir(args) / "_result.json"
    raw = {"details": {"0": {"layout_id": 5, "success": False, "score": 0.4}}}
    completion = _normal_completion(args)
    log = "Success nums: 0, Fail nums: 1, Unstable nums: 1\n"
    if scenario.startswith("wrong_"):
        old, new = {
            "wrong_run": ("normal_literal", "old"),
            "wrong_task": ("stack_bowls", "other"),
            "wrong_env": ("arx_x5", "other"),
            "wrong_seed": ("/0_", "/7_"),
            "wrong_plugin": ("LoongForge", "OtherPolicy"),
        }[scenario]
        completion = completion.replace(old, new)
    elif scenario == "old_restart_counts":
        log += "[eval_policy] python exited rc=139, restarting (1/10, run_id=normal_literal)...\n"
    elif scenario in ("missing_counts", "json_forgery"):
        log = ""
        if scenario == "json_forgery":
            raw.update(_official_completed=True, success_nums=0, fail_nums=1, unstable_nums=1)
    elif scenario == "last_not_max":
        log += "Success nums: 0, Fail nums: 1, Unstable nums: 0\n"
    evidence = robodojo_runner._normal_evidence(args, log + completion, {result_path: json.dumps(raw)})
    assert evidence["completed"] is (scenario == "matching")
    assert evidence["approved_skipped_layout_ids"] == ([4] if scenario == "matching" else [])
    assert len(evidence["result"]["details"]) == 1
    if scenario != "matching":
        assert evidence["error"]


@pytest.mark.parametrize("artifact_key", ["logical", "canonical"])
@pytest.mark.parametrize("wrong_run", [False, True])
def test_normal_evidence_canonical_paths_preserve_identity(tmp_path, artifact_key, wrong_run):
    args = _normal_args(tmp_path)
    physical_root = tmp_path / "physical_checkout"
    physical_root.mkdir()
    pathlib.Path(args.robodojo_root).symlink_to(physical_root, target_is_directory=True)
    storage = tmp_path / "result_storage"
    storage.mkdir()
    (physical_root / "eval_result").symlink_to(storage, target_is_directory=True)
    source = robodojo_runner.result_dir(args)
    result_path = source / "_result.json"
    manifest = source.parent / f"_resume_{args.run_id}.json"
    relative_manifest = manifest.relative_to(physical_root)
    raw = {"save_dir": str(source.resolve()),
           "details": {"0": {"layout_id": 5, "success": False, "score": 0.4}}}
    logged = str(relative_manifest)
    if wrong_run:
        logged = logged.replace(args.run_id, "other_run")
    log = (f"[main] resuming from manifest {logged} "
           "(success=0 fail=1 completed=1 abandoned=1 restart_count=0)\n"
           "Success nums: 0, Fail nums: 1, Unstable nums: 1\n"
           f"[main] removed resume manifest {logged} (eval completed)\n")
    key = result_path if artifact_key == "logical" else result_path.resolve()
    evidence = robodojo_runner._normal_evidence(args, log, {key: json.dumps(raw)})
    assert len(evidence["result"]["details"]) == 1
    assert evidence["completed"] is (not wrong_run)
    assert evidence["approved_skipped_layout_ids"] == ([] if wrong_run else [4])
    assert evidence["official_final_counts"] == (
        None if wrong_run else {"success_nums": 0, "fail_nums": 1, "unstable_nums": 1})


@pytest.fixture
def normal_checkout(tmp_path):
    """The public normal subprocess protocol, with no simulator or model imports."""
    root = tmp_path / "official"
    (root / "env_cfg").mkdir(parents=True)
    (root / "env_cfg" / "arx_x5.yml").write_text("{}")
    layouts = root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    layouts.mkdir(parents=True)
    for layout in (3, 4, 5, 6):
        (layouts / f"stack_bowls_{layout}.json").write_text("{}")
    main = root / "src" / "eval_client" / "main.py"
    main.parent.mkdir(parents=True)
    main.write_text('''
import argparse, json, os, pathlib, time
p = argparse.ArgumentParser()
for key in ("root_dir", "task_name", "env_cfg_type", "device_id", "policy_name",
            "port", "host", "protocol", "seed", "additional_info"):
    p.add_argument("--" + key)
a = p.parse_args()
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
base = pathlib.Path("eval_result/RoboDojo") / a.task_name / a.policy_name / a.env_cfg_type / f"{a.seed}_{a.additional_info}"
manifest = base / f"_resume_{os.environ['ROBODOJO_RUN_ID']}.json"
state = json.loads(manifest.read_text())
mode = os.environ.get("NORMAL_MODE", "mixed")
if mode == "recover":
    mode = "partial" if os.environ["ROBODOJO_RUN_ID"].endswith("_w0") else "full"
if mode == "recover_completion":
    mode = "full" if pathlib.Path(os.environ["NORMAL_EVENTS"]).exists() else "no_completion"
details = state["details"]
done = {v["layout_id"] for v in details.values()}
wanted = [i for i in (4, 5) if i not in done and i not in state["abandoned_layout_ids"]]
with pathlib.Path(os.environ["NORMAL_EVENTS"]).open("a") as f:
    f.write(json.dumps({"wanted": wanted, "state": state}) + "\\n")
unstable = 0
for layout in wanted:
    if mode == "allunstable" or (mode == "mixed" and layout == 4):
        unstable += 1
        continue
    if mode == "emptyabandoned" or (mode in ("partial", "abandoned", "manifestpartial") and layout == 4):
        state["abandoned_layout_ids"].append(layout)
        continue
    details[str(len(details))] = {"layout_id": layout, "success": False, "score": 0.4}
state.update(completed_layout_ids=sorted(v["layout_id"] for v in details.values()),
             success_nums=0, fail_nums=len(details), unstable_nums=unstable)
if os.environ.get("NORMAL_DROP_PLAN"):
    # Official persist_resume_manifest serializes only its declared fields.
    state.pop("layout_ids", None)
manifest.write_text(json.dumps(state))
if details and mode != "manifestpartial":
    result = base / os.environ["ROBODOJO_RUN_ID"] / "_result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps({"details": details, "eval_time": len(details), "score": 40.0,
                                 "success_rate": 0.0}))
if mode in ("partial", "manifestpartial"):
    raise SystemExit(1)
if mode == "no_completion":
    raise SystemExit(0)
print(f"Success nums: 0, Fail nums: {len(details)}, Unstable nums: {unstable + (mode == 'contradict_counts')}", flush=True)
def _delete_resume_manifest():
    manifest.unlink()
    print(f"[main] removed resume manifest {manifest} (eval completed)", flush=True)
_delete_resume_manifest()
if os.environ.get("NORMAL_HANG"):
    print("Simulation App Shutting Down", flush=True)
    time.sleep(60)
''')
    scripts = root / "scripts"
    scripts.mkdir()
    (scripts / "eval_policy.sh").write_text(f'#!/bin/bash\nexec "{sys.executable}" -u src/eval_client/main.py "$@"\n')
    policy = root / "XPolicyLab" / "setup_policy_server.py"
    policy.parent.mkdir()
    policy.write_text('''
import argparse, socket, time, yaml
p = argparse.ArgumentParser()
p.add_argument("--config_path")
a = p.parse_args()
s = socket.socket()
s.bind(("127.0.0.1", yaml.safe_load(open(a.config_path))["port"]))
s.listen()
while True: time.sleep(0.05)
''')
    return root


def _normal_rows(args):
    path = pathlib.Path(args.output_dir) / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _normal_public_args(tmp_path, mode):
    args = _normal_args(tmp_path)
    args.sim_env.update(NORMAL_MODE=mode, NORMAL_EVENTS=str(tmp_path / "events.jsonl"))
    return args


@pytest.mark.parametrize("mode", ["mixed", "allunstable"])
def test_normal_authoritative_mixed_and_allunstable_cover_without_repair(normal_checkout, tmp_path, mode):
    from loongforge.embodied.eval.orchestrator import coordinator
    args = _normal_public_args(tmp_path, mode)
    summary = robodojo_runner.run_evaluation(args)
    assert summary["returncode"] == 0 and summary["completed"]
    rows = _normal_rows(args)
    assert {r["layout_id"] for r in rows} == {4, 5}
    assert sum(bool(r.get("skipped")) for r in rows) == (2 if mode == "allunstable" else 1)
    shard = {"id": "stack_bowls/eps=10-11", "expected": 2,
             "overrides": {"benchmark": {"layout_ids": [4, 5], "episode_offset": 10}}}
    assert coordinator._missing_slots(shard["id"], 2, [shard], [rows]) is None
    if mode == "allunstable":
        assert not (robodojo_runner.result_dir(args) / "_result.json").exists()


def test_normal_partial_preserves_details_and_repairs_exact_missing_layout(normal_checkout, tmp_path):
    from loongforge.embodied.eval.orchestrator import coordinator
    args = _normal_public_args(tmp_path, "partial")
    partial = robodojo_runner.run_evaluation(args)
    rows = _normal_rows(args)
    assert partial["returncode"] != 0
    assert [(r["layout_id"], r["episode_idx"], r["score"]) for r in rows] == [(5, 11, 0.4)]
    assert rows[0]["episode_id"] == "robodojo/stack_bowls/seed0/layout0005"
    shard = {"id": "stack_bowls/eps=10-11", "expected": 2,
             "overrides": {"benchmark": {"layout_ids": [4, 5], "episode_offset": 10, "eval_num": 2}}}
    missing = coordinator._missing_slots(shard["id"], 2, [shard], [rows])
    assert missing == [0]
    repair = coordinator._repair_shards(shard, 1, slots=missing)[0]
    args.layout_ids, args.episode_offset = [4], 10
    args.run_id = "repair_literal"
    args.output_dir = str(tmp_path / "repair")
    args.sim_env["NORMAL_MODE"] = "full"
    assert robodojo_runner.run_evaluation(args)["returncode"] == 0
    repaired = _normal_rows(args)
    assert coordinator._missing_slots(shard["id"], 2, [shard, repair], [rows, repaired]) is None
    assert len({r["episode_id"] for r in rows + repaired}) == 2
    # Both are real official model failures; no missing-layout placeholder was added.
    assert sum(r["success"] == 0 for r in rows + repaired) == 2


def test_normal_retry_releases_abandonment_and_reports_incomplete_without_fake_coverage(normal_checkout, tmp_path):
    from loongforge.embodied.eval.orchestrator import coordinator
    args = _normal_public_args(tmp_path, "partial")
    assert robodojo_runner.run_evaluation(args)["returncode"] != 0
    manifest = robodojo_runner.result_dir(args).parent / f"_resume_{args.run_id}.json"
    state = json.loads(manifest.read_text())
    assert state["completed_layout_ids"] == [5] and set(state["abandoned_layout_ids"]) == {3, 4, 6}
    args.sim_env["NORMAL_MODE"] = "abandoned"
    args.output_dir = str(tmp_path / "retry")
    incomplete = robodojo_runner.run_evaluation(args)
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert observed[-1]["wanted"] == [4]
    assert observed[-1]["state"]["completed_layout_ids"] == [5]
    assert set(observed[-1]["state"]["abandoned_layout_ids"]) == {3, 6}
    assert incomplete["returncode"] != 0 and not incomplete["completed"] and incomplete["error"]
    rows = _normal_rows(args)
    assert [r["layout_id"] for r in rows] == [5] and not rows[0].get("skipped")
    shard = {"id": "stack_bowls/eps=10-11", "expected": 2,
             "overrides": {"benchmark": {"layout_ids": [4, 5], "episode_offset": 10}}}
    assert coordinator._missing_slots(shard["id"], 2, [shard], [rows]) == [0]


@pytest.mark.parametrize("mode", ["emptyabandoned", "abandoned", "manifestpartial"])
def test_normal_incomplete_retains_only_real_details(normal_checkout, tmp_path, mode):
    args = _normal_public_args(tmp_path, mode)
    result = robodojo_runner.run_evaluation(args)
    assert result["returncode"] != 0 and not result["completed"] and result["error"]
    rows = _normal_rows(args)
    assert [r["layout_id"] for r in rows] == ([] if mode == "emptyabandoned" else [5])
    assert not any(r.get("skipped") for r in rows)
    if mode == "manifestpartial":
        assert not (robodojo_runner.result_dir(args) / "_result.json").exists()


def test_normal_retry_after_completion_deleted_manifest_keeps_real_progress(normal_checkout, tmp_path):
    args = _normal_public_args(tmp_path, "abandoned")
    assert robodojo_runner.run_evaluation(args)["returncode"] != 0
    args.sim_env["NORMAL_MODE"] = "full"
    args.output_dir = str(tmp_path / "second")
    assert robodojo_runner.run_evaluation(args)["returncode"] == 0
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert observed[-1]["wanted"] == [4]
    assert observed[-1]["state"]["completed_layout_ids"] == [5]
    assert {r["layout_id"] for r in _normal_rows(args)} == {4, 5}


@pytest.mark.parametrize("mode", ["partial", "abandoned"])
def test_normal_retry_same_run_cannot_change_the_planned_set(normal_checkout, tmp_path, mode):
    args = _normal_public_args(tmp_path, mode)
    args.sim_env["NORMAL_DROP_PLAN"] = "1"
    assert robodojo_runner.run_evaluation(args)["returncode"] != 0
    args.layout_ids = [4, 5, 6]
    args.output_dir = str(tmp_path / "changed_set")
    args.sim_env["NORMAL_MODE"] = "full"
    result = robodojo_runner.run_evaluation(args)
    assert result["returncode"] != 0 and not result["completed"]
    assert "planned layouts" in result["error"]
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("artifact", ["manifest", "result"])
def test_normal_legacy_retry_without_planned_identity_is_rejected_but_preserves_partial(
        normal_checkout, tmp_path, artifact):
    args = _normal_public_args(tmp_path, "partial")
    assert robodojo_runner.run_evaluation(args)["returncode"] != 0
    manifest = robodojo_runner.result_dir(args).parent / f"_resume_{args.run_id}.json"
    if artifact == "manifest":
        state = json.loads(manifest.read_text())
        state.pop("layout_ids")
        manifest.write_text(json.dumps(state))
    else:
        manifest.unlink()
    args.sim_env["NORMAL_MODE"] = "full"
    args.output_dir = str(tmp_path / "legacy")
    result = robodojo_runner.run_evaluation(args)
    assert result["returncode"] != 0 and not result["completed"]
    assert "planned layouts unknown" in result["error"]
    assert [row["layout_id"] for row in _normal_rows(args)] == [5]
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("scenario", [
    "full_unknown_counts", "nonexplicit_sparse_index", "wrong_resume_path",
    "malformed_last_counts", "sf_mismatch", "generic_all_done",
    "counts_after_completion", "self_restart_without_counts", "fresh_counts_after_restart",
])
def test_normal_evidence_boundary_and_unknown_counts(tmp_path, scenario):
    args = _normal_args(tmp_path)
    raw = {"details": {"0": {"layout_id": 5, "success": False, "score": 0.4}}}
    completion = _normal_completion(args)
    log = "Success nums: 0, Fail nums: 1, Unstable nums: 1\n"
    expected = scenario in ("full_unknown_counts", "nonexplicit_sparse_index", "fresh_counts_after_restart")
    if scenario == "full_unknown_counts":
        raw["details"]["1"] = {"layout_id": 4, "success": True, "score": 1.0}
        log = ""
    elif scenario == "nonexplicit_sparse_index":
        args.layout_ids, args.eval_num = [], 1
        raw["details"] = {"7": raw["details"]["0"]}
        log = ""
    elif scenario == "wrong_resume_path":
        log = ("[main] resuming from manifest eval_result/RoboDojo/wrong/LoongForge/arx_x5/"
               "0_ckpt_name=x/_resume_normal_literal.json (success=0 fail=1 completed=1 abandoned=1 restart_count=0)\n") + log
    elif scenario == "malformed_last_counts":
        log += "Success nums: 0, Fail nums: 1, Unstable nums: nan\n"
    elif scenario == "sf_mismatch":
        log = "Success nums: 1, Fail nums: 0, Unstable nums: 1\n"
    elif scenario == "generic_all_done":
        completion = "all done (eval completed)\n"
    elif scenario == "counts_after_completion":
        log, completion = "", completion + log
    elif scenario in ("self_restart_without_counts", "fresh_counts_after_restart"):
        log += "[FATAL] os.execv self-restart with run_id=normal_literal\n"
        if scenario == "fresh_counts_after_restart":
            log += "Success nums: 0, Fail nums: 1, Unstable nums: 1\n"
    evidence = robodojo_runner._normal_evidence(
        args, log + completion, {robodojo_runner.result_dir(args) / "_result.json": json.dumps(raw)})
    assert evidence["completed"] is expected
    if scenario in ("full_unknown_counts", "nonexplicit_sparse_index"):
        assert evidence["official_final_counts"] is None
        assert evidence["approved_skipped_layout_ids"] == []
    if scenario == "nonexplicit_sparse_index":
        rows = robodojo_runner.build_records(args, evidence["result"], 0, 1)
        assert rows[0]["episode_idx"] == 17
        assert rows[0]["episode_id"] == "robodojo/stack_bowls/seed0/ep0017"


@pytest.mark.parametrize("corruption", [
    "duplicate", "extra", "fractional_layout", "bool_layout", "success_string",
    "nan_score", "negative_score", "large_score", "details_list", "scalar_detail",
    "top_level_list", "fractional_count", "infinite_count", "wrong_run",
    "wrong_save_dir", "changed_planned_set", "duplicate_json_key",
])
def test_normal_corruption_cannot_authorize_missing_layout(tmp_path, corruption):
    args = _normal_args(tmp_path)
    detail = {"layout_id": 5, "success": False, "score": 0.4}
    raw = {"details": {"0": detail}}
    if corruption in ("duplicate", "extra"):
        raw["details"]["1"] = {**detail, "layout_id": 5 if corruption == "duplicate" else 99}
    elif corruption in ("fractional_layout", "bool_layout"):
        detail["layout_id"] = 5.5 if corruption == "fractional_layout" else True
    elif corruption == "success_string":
        detail["success"] = "false"
    elif corruption in ("nan_score", "negative_score", "large_score"):
        detail["score"] = {"nan_score": float("nan"), "negative_score": -0.1, "large_score": 1.1}[corruption]
    elif corruption == "details_list":
        raw["details"] = [detail]
    elif corruption == "scalar_detail":
        raw["details"] = {"0": 7}
    elif corruption == "top_level_list":
        raw = [raw]
    elif corruption in ("fractional_count", "infinite_count"):
        raw["unstable_nums"] = 1.5 if corruption == "fractional_count" else float("inf")
    elif corruption == "wrong_run":
        raw["run_id"] = "other"
    elif corruption == "wrong_save_dir":
        raw["save_dir"] = "/different/result"
    elif corruption == "changed_planned_set":
        raw["layout_ids"] = [4, 6]
    text = json.dumps(raw)
    if corruption == "duplicate_json_key":
        text = '{"details":{"0":{"layout_id":5,"success":false,"score":0.4},"0":{"layout_id":5,"success":false,"score":0.4}}}'
    evidence = robodojo_runner._normal_evidence(args,
        "Success nums: 0, Fail nums: 1, Unstable nums: 1\n" + _normal_completion(args),
        {robodojo_runner.result_dir(args) / "_result.json": text})
    assert not evidence["completed"] and evidence["error"]
    assert evidence["approved_skipped_layout_ids"] == []


@pytest.mark.parametrize("mode,expected", [("mixed", True), ("allunstable", True), ("abandoned", False)])
def test_normal_shutdown_hang_uses_the_same_completion_evidence(
        normal_checkout, tmp_path, monkeypatch, mode, expected):
    args = _normal_public_args(tmp_path, mode)
    args.sim_env["NORMAL_HANG"] = "1"
    monkeypatch.setattr(robodojo_runner, "SHUTDOWN_HANG_SEC", 0)
    # Shorten only the CPU subprocess polling interval, keeping the real wait,
    # official log, shutdown detector, process ownership and public transaction.
    wait = subprocess.Popen.wait
    def fast_wait(self, timeout=None):
        return wait(self, timeout=0.2 if timeout == 15 else timeout)
    monkeypatch.setattr(subprocess.Popen, "wait", fast_wait)
    result = robodojo_runner.run_evaluation(args)
    assert result["completed"] is expected
    assert (result["returncode"] == 0) is expected
    assert sum(bool(r.get("skipped")) for r in _normal_rows(args)) == (
        2 if mode == "allunstable" else 1 if mode == "mixed" else 0)


@pytest.mark.parametrize("mode", [
    "mixed", "allunstable", "emptyabandoned", "recover",
    "no_completion", "contradict_counts", "recover_completion",
])
def test_public_normal_coordinator_coverage_and_bounded_repair(
        normal_checkout, tmp_path, monkeypatch, mode):
    from loongforge.embodied.eval.orchestrator import coordinator
    processes = []
    def cpu_external_server(*args, **kwargs):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                                   start_new_session=True)
        processes.append(process)
        return process
    # Only the external model service is replaced. Coordinator dispatch, normal
    # runner, policy bridge, official subprocess and all coverage gates are real.
    monkeypatch.setattr(coordinator, "start_server", cpu_external_server)
    monkeypatch.setattr(coordinator, "wait_healthz", lambda *a, **kw: None)
    config = {
        "benchmark": {"name": "robodojo", "task_episodes": {"stack_bowls": 2},
                      "task_layout_ids": {"stack_bowls": [4, 5]}, "episodes_per_chunk": 2,
                      "kit_group_units": 1, "env_cfg_type": "arx_x5", "seed": 0,
                      "first_chunk_len": 12, "chunk_len": 24},
        "servers": [{"gpus": [0]}], "pools": {"gpu_sim": {"n_sims_per_server": 1}},
        "server": {"random_init": True},
        "coordinator": {"watchdog_interval_sec": 60},
        "run": {"output_dir": str(tmp_path / "round"), "run_id": "normal_round",
                "additional_info": "ckpt_name=x", "unit_timeout_sec": 30},
        "env": {"robodojo_root": str(normal_checkout), "robodojo_python": sys.executable,
                "policy_python": sys.executable, "loongforge_root": str(_REPO_ROOT),
                "sim_env": {"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                            "NORMAL_MODE": mode, "NORMAL_EVENTS": str(tmp_path / "events.jsonl")}},
    }
    try:
        result = coordinator.run(config)
    finally:
        for process in processes:
            robodojo_runner._stop_process_group(process, grace_sec=0.1)
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    if mode == "emptyabandoned":
        assert not result["validation"]["ok"] and result["failed_units"]
        assert result["summary"]["n_episodes"] == 0
        assert result["repair_rounds"] == coordinator.MAX_REPAIR_ROUNDS
        assert len(observed) == coordinator.MAX_ATTEMPTS * (1 + 2 * coordinator.MAX_REPAIR_ROUNDS)
        assert all(not path.read_text().strip() for path in (tmp_path / "round").glob("worker_*/results.jsonl"))
    elif mode == "recover":
        assert result["validation"]["ok"]
        assert result["summary"]["n_episodes"] == 2 and result["summary"]["successes"] == 0
        assert [row["wanted"] for row in observed] == [[4, 5], [4], [4]]
        assert result["repair_rounds"] == 1
        # Historical exhausted unit failure is not an extra official model fail.
        assert result["failed_units"] == [0]
    elif mode in ("no_completion", "contradict_counts"):
        assert not result["validation"]["ok"] and result["failed_units"] == [0]
        assert result["validation"]["completion_failed_shards"]
        assert len(observed) == coordinator.MAX_ATTEMPTS and result["repair_rounds"] == 0
        assert result["summary"]["n_episodes"] == 2 and result["summary"]["successes"] == 0
        worker_args = _normal_public_args(tmp_path, mode)
        worker_args.output_dir = str(tmp_path / "round" / "worker_0")
        assert not any(r.get("skipped") for r in _normal_rows(worker_args))
    elif mode == "recover_completion":
        assert result["validation"]["ok"] and result["failed_units"] == []
        assert result["validation"]["completion_failed_shards"] == []
        assert len(observed) == 2 and observed[-1]["wanted"] == []
        assert result["summary"]["n_episodes"] == 2 and result["repair_rounds"] == 0
    else:
        assert result["validation"]["ok"] and result["failed_units"] == []
        assert result["repair_rounds"] == 0 and len(observed) == 1
        assert result["summary"]["n_episodes"] == (0 if mode == "allunstable" else 1)


def test_gr00t_n1_7_factory_aliases_raw_dataset_stats_and_swallows_kwargs(monkeypatch, tmp_path):
    """Factory wrapper reuses preconfigured processor on matching raw stats and aliases overrides."""
    import types
    import numpy as np
    from loongforge.embodied.eval.factories import gr00t_n1_7_factory as fac

    raw_stats = {"new_embodiment": {"state": {"x": [0.0]}, "action": {"y": [1.0]}}}
    stats_file = tmp_path / "statistics.json"
    stats_file.write_text(json.dumps(raw_stats))

    calls = []

    class _FakeGroot:
        action_dim = 14
        action_horizon = 16

        def load_pretrained(self, *a, **kw):
            pass

        def configure_predict_action(self, **kw):
            self.configured = kw

        def to(self, *a, **kw):
            return self

        def eval(self):
            return self

        def predict_action(self, images, instructions, state=None, dataset_stats=None):
            calls.append(dataset_stats)
            return np.zeros((1, 16, 14), dtype=np.float32)

    fake = _FakeGroot()
    monkeypatch.setattr(fac, "build_model", lambda cfg: fake)
    monkeypatch.setattr(fac, "GrootN1d7Config", lambda **kw: kw)
    server_args = types.SimpleNamespace(
        ckpt_path=str(tmp_path),
        random_init=True,
        device="cpu",
        dataset_statistics_path=str(stats_file),
        embodiment_tag="robodojo_arx_x5",
        use_bf16=False,
        chunk_execute_steps=0,
        loongforge_root=str(tmp_path),
    )
    spec = fac.GrootN1d7ModelFactory().build({"model_name": "stub"}, server_args)
    assert "robodojo_arx_x5" in fake.configured["checkpoint_statistics"]
    # Passing matching raw stats from GenericPredictActionPolicy -> forwarded as None, extra kwargs swallowed
    out = spec.model.predict_action(images=[], instructions=[], state=None, dataset_stats=raw_stats, seeds=[0])
    assert out.shape == (1, 16, 14)
    assert calls[-1] is None
    # Passing distinct override stats -> aliased under robodojo_arx_x5
    other = {"new_embodiment": {"state": {"x": [2.0]}, "action": {"y": [3.0]}}}
    spec.model.predict_action(images=[], instructions=[], state=None, dataset_stats=other)
    assert "robodojo_arx_x5" in calls[-1]

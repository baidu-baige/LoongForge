# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the RoboDojo adapter, XPolicyLab bridge, plugin deploy loop and runner."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import yaml

from loongforge.evaluation.embodied.adapters.robodojo import (
    ROBODOJO_CAMERAS,
    RoboDojoAdapter,
    joint14_to_action_dict,
    pack_joint_state,
)
from loongforge.evaluation.embodied.bridges import robodojo_policy
from loongforge.evaluation.embodied.bridges.robodojo_policy import (
    LINGBOT_VA_JOINT_CHANNELS,
    ChunkSchedule,
    RoboDojoPolicyModel,
    chunk_lengths_from_model,
)
from loongforge.evaluation.embodied.orchestrator import run as orchestrator_run
from loongforge.evaluation.embodied.orchestrator.runners import robodojo_runner
from loongforge.evaluation.embodied.orchestrator.runners.robodojo import scheduling
from loongforge.evaluation.embodied.orchestrator.runners.robodojo.planning import plan_robodojo, retry_shard

_EVAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _EVAL_ROOT.parents[2]
_DEPLOY_MODULE = _EVAL_ROOT / "bridges" / "robodojo_deploy.py"
_CONFIG_DIR = _REPO_ROOT / "examples" / "lingbot_va" / "eval" / "configs" / "robodojo"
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
    import loongforge.evaluation.embodied.transport as transport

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
    assert set(robodojo_policy._BRIDGE_WIRING) == {"lingbot_va_joint30", "pi05_joint14", "xvla_ee20", "fastwam_joint14", "gr00t_n17_joint14", "gr00t_n16_joint14", "dreamzero_joint14", "pi05_sf_joint14", "vpp2_ee16"}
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
    from loongforge.evaluation.embodied.payload_builders.xvla import build_robodojo_proprio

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
    import loongforge.evaluation.embodied.transport as transport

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
        (_REPO_ROOT / "examples/xvla/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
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
    from loongforge.evaluation.embodied.action_decoders import build_action_decoder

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
    from loongforge.evaluation.embodied.action_decoders.joint import _PI05_DELTA_JOINT_MASK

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
    import loongforge.evaluation.embodied.transport as transport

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
    cfg = yaml.safe_load((_REPO_ROOT / "examples/pi05/eval/configs/robodojo/stack_bowls.yaml").read_text())
    assert cfg["benchmark"]["action_bridge"] == "pi05_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == cfg["model"]["action_horizon"] == 50
    assert cfg["model"]["action_dim"] == cfg["model"]["state_dim"] == 14
    assert cfg["server"]["chunk_execute_steps"] == 0 and cfg["server"]["eval_normalization_mode"] == "q99"


def test_pi05_openpi_resize_with_pad_matches_openpi_layout():
    from loongforge.evaluation.embodied.payload_builders.pi05 import openpi_resize_with_pad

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
    from loongforge.evaluation.embodied.payload_builders.fastwam import standardize_rgb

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
    import loongforge.evaluation.embodied.transport as transport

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
        (_REPO_ROOT / "examples/fastwam/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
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
    import loongforge.evaluation.embodied.transport as transport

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

    from loongforge.data.embodied.gr00t_n1_7.transforms.image_augmentations import LetterBoxPad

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
    from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_transform import (
        EMBODIMENT_STAT_CONFIGS,
        EMBODIMENT_TAG_TO_PROJECTOR_INDEX,
        MODALITY_CONFIGS,
    )
    from loongforge.evaluation.embodied.factories.gr00t_n1_7_factory import _statistics_for_tag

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
        (_REPO_ROOT / "examples/gr00t_n1_7/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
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
    import loongforge.evaluation.embodied.transport as transport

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
        (_REPO_ROOT / "examples/pi05/eval/configs/robodojo/stack_bowls_spatial_forcing.yaml").read_text()
    )
    assert cfg["benchmark"]["action_bridge"] == "pi05_sf_joint14"
    assert cfg["benchmark"]["first_chunk_len"] == cfg["benchmark"]["chunk_len"] == cfg["model"]["action_horizon"] == 50
    assert cfg["server"]["chunk_execute_steps"] == 0 and cfg["server"]["eval_normalization_mode"] == "q99"


def test_bridge_gr00t_n16_payload_matches_official_n17_encode(monkeypatch):
    """No official N1.6 plugin: N1.6 follows the official GR00T_N17 adapter's state / camera order;
    the N1.6 model letterboxes in its own eval image transform, so the views go out env-native."""
    import loongforge.evaluation.embodied.transport as transport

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
    from loongforge.data.embodied.gr00t_n1_6.transforms import utils as n16
    from loongforge.data.embodied.gr00t_n1_7.transforms import gr00t_transform as n17

    assert n16.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["robodojo_arx_x5"] == n16.EMBODIMENT_TAG_TO_PROJECTOR_INDEX["new_embodiment"]
    from loongforge.evaluation.embodied.factories.gr00t_n1_6_factory import _statistics_for_tag as n16_alias
    from loongforge.evaluation.embodied.factories.gr00t_n1_7_factory import _statistics_for_tag as n17_alias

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
    from loongforge.data.embodied.gr00t_n1_6.transforms.eagle3_model.image_augmentations import (
        build_image_transformations_albumentations,
    )

    _, eval_tf = build_image_transformations_albumentations(None, None, None, None, 256, 0.95)
    assert type(eval_tf.transforms[0]).__name__ == "LetterBoxPad"


def test_example_gr00t_n16_config_matches_n17_adapter():
    cfg = yaml.safe_load(
        (_REPO_ROOT / "examples/gr00t_n1_6/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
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
    from loongforge.evaluation.embodied.factories.dreamzero_robodojo import AGIBOT_ACTION_KEYS, AGIBOT_STATE_KEYS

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

    from loongforge.evaluation.embodied.factories import dreamzero_robodojo as dz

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

    from loongforge.evaluation.embodied.factories import dreamzero_robodojo as dz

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
    from loongforge.evaluation.embodied.factories import dreamzero_robodojo as dz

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
    from loongforge.evaluation.embodied.factories import dreamzero_robodojo as dz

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
    import loongforge.evaluation.embodied.transport as transport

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
        (_REPO_ROOT / "examples/dreamzero/eval/configs/robodojo/put_bottles_into_dustbin.yaml").read_text()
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


class _FakeObsManager:
    """Counts the intermediate renders the chunk_start_obs_only switch still performs."""

    def __init__(self):
        self.renders = 0

    def render_for_capture(self):
        self.renders += 1


# ── eval_batch: several envs per Isaac Sim process (LoongForgeBatch plugin) ──
class _FakeBatchEnv:
    """Batched env: env i ends after ``lengths[i]`` actions; records the call order."""

    def __init__(self, lengths):
        self.lengths = list(lengths)
        self.taken = [0] * len(lengths)
        self.calls = []
        self.obs_manager = _FakeObsManager()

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
    shards = plan_robodojo(config, 16)
    ids = [shard["id"] for shard in shards]
    assert ids[:3] == ["long/eps=0-1", "long/eps=2-3", "long/eps=4-4"]  # the long task goes first
    assert ids[3:] == ["mid/eps=0-4", "short/eps=0-4", "mid/eps=5-9", "short/eps=5-9"]
    assert shards[5]["overrides"]["benchmark"] == {
        "task_name": "mid", "layout_ids": [5, 6, 8, 9, 10], "episode_offset": 5, "eval_num": 5,
        "fallback_layout_ids": [], "env_cfg_type": "arx_x5", "seed": 0,
    }
    assert sum(shard["expected"] for shard in shards) == 25


def test_normal_robodojo_retry_keeps_original_worker_config(tmp_path):
    from loongforge.evaluation.embodied.orchestrator import coordinator

    config = {"benchmark": {"name": "robodojo", "task_episodes": {"t": 6}, "episodes_per_chunk": 3,
                            "task_layout_ids": {"t": [1, 2, 3, 4, 5, 6]}, "fallback_layout_ids": [7]},
              "run": {"run_id": "lf_x"},
              "servers": [{"gpus": [0]}], "pools": {"gpu_sim": {"n_sims_per_server": 2}}}
    first, shard = plan_robodojo(config, 2)
    worker = str(tmp_path / "worker_1")
    cfg = scheduling.shard_config(config, shard, "ws://127.0.0.1:6000", worker,
                                  gpu=3, pin_gpu=True, worker_index=1)
    resumed = retry_shard(shard)
    retry_cfg = scheduling.shard_config(config, resumed, "ws://127.0.0.1:6020", worker,
                                        gpu=5, pin_gpu=True, worker_index=1)
    assert resumed["id"] == shard["id"] and resumed["expected"] == shard["expected"] == 3
    assert cfg["benchmark"] == retry_cfg["benchmark"]
    assert cfg["benchmark"]["layout_ids"] == [4, 5, 6]
    assert cfg["benchmark"]["fallback_layout_ids"] == [7]
    assert cfg["benchmark"]["episode_offset"] == 3 and cfg["benchmark"]["eval_num"] == 3
    assert "run" not in shard["overrides"] and retry_cfg["run"]["resume"] is True
    assert cfg["run"]["run_id"].startswith("lf_x_")
    assert cfg["run"]["run_id"] == retry_cfg["run"]["run_id"]
    assert cfg["run"]["output_dir"] == retry_cfg["run"]["output_dir"] == worker
    assert cfg["run"]["layout_pool_path"] == retry_cfg["run"]["layout_pool_path"]
    assert "kit_unit_run_id" not in cfg["run"]
    assert cfg["run"]["cuda_visible_devices"] == "3" and retry_cfg["run"]["cuda_visible_devices"] == "5"
    first_cfg = scheduling.shard_config(config, first, "ws://127.0.0.1:6000", str(tmp_path / "worker_0"))
    assert first_cfg["run"]["run_id"] != cfg["run"]["run_id"]
    assert first_cfg["run"]["layout_pool_path"] == cfg["run"]["layout_pool_path"]
    assert coordinator._resolve_placement(config)[4] is True  # a GPU-sim family: sims pinned


def test_runner_skip_intra_chunk_obs_switch(monkeypatch, tmp_path):
    args = _runner_args(tmp_path)
    args.run_id, args.eval_batch, args.skip_intra_chunk_obs = "rid", True, False
    monkeypatch.setenv(robodojo_runner.CHUNK_START_OBS_ONLY_ENV, "1")
    args.sim_env = {robodojo_runner.CHUNK_START_OBS_ONLY_ENV: "1"}
    assert robodojo_runner.CHUNK_START_OBS_ONLY_ENV not in robodojo_runner.sim_client_env(args)
    args.skip_intra_chunk_obs = True
    args.sim_env = {robodojo_runner.CHUNK_START_OBS_ONLY_ENV: "0"}
    assert robodojo_runner.sim_client_env(args)[robodojo_runner.CHUNK_START_OBS_ONLY_ENV] == "1"
    config = {"benchmark": {"name": "robodojo", "task_name": "stack_bowls",
                            "skip_intra_chunk_obs": True, "eval_batch": False}}
    with pytest.raises(ValueError, match="skip_intra_chunk_obs"):
        robodojo_runner._apply_config(robodojo_runner.build_argparser().parse_args([]), config)


def test_runner_skip_intra_chunk_obs_follows_eval_batch_by_default():
    def parse(benchmark):
        config = {"benchmark": {"name": "robodojo", "task_name": "stack_bowls", **benchmark}}
        args = robodojo_runner._apply_config(
            robodojo_runner.build_argparser().parse_args([]), config)
        return args.skip_intra_chunk_obs

    assert parse({"eval_batch": True}) is True          # on with the batched loop
    assert parse({"eval_batch": False}) is False        # no in-chunk observations to drop
    assert parse({"eval_batch": True, "skip_intra_chunk_obs": False}) is False  # explicit off


def test_skip_intra_chunk_obs_unified_across_benchmarks(tmp_path):
    from loongforge.evaluation.embodied.orchestrator.config import apply_config
    from loongforge.evaluation.embodied.orchestrator.runners import libero_runner, robotwin_runner

    libero_args = apply_config(
        libero_runner.build_argparser().parse_args([]),
        {"benchmark": {"name": "libero", "skip_intra_chunk_obs": True}},
    )
    assert libero_args.skip_intra_chunk_obs is True

    robotwin_args = robotwin_runner._apply_config(
        robotwin_runner.build_argparser().parse_args([]),
        {"benchmark": {"name": "robotwin", "task_name": "beat_block_hammer", "skip_intra_chunk_obs": True}},
    )
    assert robotwin_args.skip_intra_chunk_obs is True

    robodojo_args = _runner_args(tmp_path)
    robodojo_args = robodojo_runner._apply_config(
        robodojo_runner.build_argparser().parse_args([]),
        {
            "benchmark": {"name": "robodojo", "task_name": "stack_bowls",
                          "eval_batch": True, "skip_intra_chunk_obs": True},
            "run": {"output_dir": str(tmp_path / "out"), "run_id": "rid"},
        },
    )
    assert robodojo_args.skip_intra_chunk_obs is True
    assert robodojo_runner.sim_client_env(robodojo_args)[robodojo_runner.CHUNK_START_OBS_ONLY_ENV] == "1"


def test_runner_chunk_start_obs_only_deprecated_alias_and_conflict(tmp_path):
    def apply_bm(benchmark, cli=None):
        config = {"benchmark": {"name": "robodojo", "task_name": "stack_bowls", **benchmark},
                  "run": {"output_dir": str(tmp_path / "out"), "run_id": "rid"}}
        return robodojo_runner._apply_config(
            robodojo_runner.build_argparser().parse_args(cli or []), config)

    with pytest.warns(DeprecationWarning, match="chunk_start_obs_only"):
        args_on = apply_bm({"eval_batch": True, "chunk_start_obs_only": True})
    assert args_on.skip_intra_chunk_obs is True
    assert robodojo_runner.sim_client_env(args_on)[robodojo_runner.CHUNK_START_OBS_ONLY_ENV] == "1"

    with pytest.warns(DeprecationWarning, match="chunk_start_obs_only"):
        args_off = apply_bm({"eval_batch": True, "chunk_start_obs_only": False})
    assert args_off.skip_intra_chunk_obs is False
    assert robodojo_runner.CHUNK_START_OBS_ONLY_ENV not in robodojo_runner.sim_client_env(args_off)

    # Both set to the same boolean succeeds with a deprecation warning.
    with pytest.warns(DeprecationWarning, match="chunk_start_obs_only"):
        args_same = apply_bm({"eval_batch": True, "skip_intra_chunk_obs": False,
                              "chunk_start_obs_only": False})
    assert args_same.skip_intra_chunk_obs is False

    # Conflicting booleans raise ValueError instead of silently overriding.
    with pytest.warns(DeprecationWarning, match="chunk_start_obs_only"), pytest.raises(
        ValueError, match="Conflicting"
    ):
        apply_bm({"eval_batch": True, "skip_intra_chunk_obs": True, "chunk_start_obs_only": False})

    # Deprecated alias with eval_batch=False still fails loudly.
    with pytest.warns(DeprecationWarning, match="chunk_start_obs_only"), pytest.raises(
        ValueError, match="skip_intra_chunk_obs"
    ):
        apply_bm({"eval_batch": False, "chunk_start_obs_only": True})


def test_runner_sim_patches_default_and_disable(tmp_path):
    args = _runner_args(tmp_path)
    args.run_id = "rid"
    args.sim_patches = None
    env = robodojo_runner.sim_client_env(args)
    assert env[robodojo_runner.SIM_PATCHES_ENV] == ",".join(robodojo_runner.DEFAULT_SIM_PATCHES)
    args.sim_patches = []
    env = robodojo_runner.sim_client_env(args)
    assert robodojo_runner.SIM_PATCHES_ENV not in env
    assert robodojo_runner._SIM_PATCH_BOOTSTRAP.as_posix() not in env["PYTHONPATH"]


def test_batch_plugin_chunk_start_obs_only_render_sync(monkeypatch, tmp_path):
    """When obs_manager.render_for_capture exists, default stride=1 syncs every skipped step."""
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY", "1")
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", raising=False)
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

    # A custom stride is honoured; stride=0 renders nothing.
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", "0")
    deploy_custom = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy_obs_sync_stride0")
    env2 = _FakeBatchEnv([10, 10])
    env2.obs_manager = _ObsManager()
    deploy_custom.eval_one_episode_batch(env2, _BatchChunkClient(4))
    assert env2.obs_manager.renders == 0

    # chunk_obs_render_stride is an internal invariant (fixed default 1), not a user YAML option.
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", raising=False)
    args = robodojo_runner._apply_config(
        robodojo_runner.build_argparser().parse_args([]),
        {
            "benchmark": {"name": "robodojo", "task_name": "stack_bowls",
                          "eval_batch": True, "skip_intra_chunk_obs": True,
                          "chunk_obs_render_stride": 4},
            "run": {"output_dir": str(tmp_path / "out"), "run_id": "rid"},
        },
    )
    assert not hasattr(args, "chunk_obs_render_stride")
    sim_env = robodojo_runner.sim_client_env(args)
    assert sim_env[robodojo_runner.CHUNK_START_OBS_ONLY_ENV] == "1"
    assert robodojo_runner.CHUNK_OBS_RENDER_STRIDE_ENV not in sim_env


def test_batch_plugin_chunk_start_obs_only_requires_render_for_capture(monkeypatch):
    """Without render_for_capture the switch would silently skip the RTX sync: fail instead."""
    monkeypatch.setenv("LOONGFORGE_ROBODOJO_CHUNK_START_OBS_ONLY", "1")
    monkeypatch.delenv("LOONGFORGE_ROBODOJO_CHUNK_OBS_RENDER_STRIDE", raising=False)
    deploy = _load_module(_DEPLOY_MODULE, "lf_robodojo_deploy_obs_no_render")
    env = _FakeBatchEnv([10, 10])
    env.obs_manager = None  # a RoboDojo version without render_for_capture
    with pytest.raises(RuntimeError, match="render_for_capture"):
        deploy.eval_one_episode_batch(env, _BatchChunkClient(4))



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
    import loongforge.evaluation.embodied.transport as transport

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
    import loongforge.evaluation.embodied.transport as transport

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
    for layout in range(7):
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
    mode = "full" if state["completed_layout_ids"] else "partial"
if mode == "recover_completion":
    mode = "full" if pathlib.Path(os.environ["NORMAL_EVENTS"]).exists() else "no_completion"
details = state["details"]
done = {v["layout_id"] for v in details.values()}
available = (4, 5, 6) if mode.startswith("refill_") else (4, 5)
wanted = [i for i in available if i not in done and i not in state["abandoned_layout_ids"]]
if len(details) >= int(os.environ["EVAL_NUM"]):
    wanted = []  # Official main skips new seeds entirely after a full resume.
with pathlib.Path(os.environ["NORMAL_EVENTS"]).open("a") as f:
    f.write(json.dumps({"wanted": wanted, "state": state}) + "\\n")
unstable = 0
for layout in wanted:
    if len(details) == int(os.environ["EVAL_NUM"]):
        break
    if mode == "allunstable" or (mode in ("mixed", "refill_unstable") and layout == 4):
        unstable += 1
        continue
    if mode == "emptyabandoned" or (mode in ("partial", "abandoned", "manifestpartial", "refill_physx") and layout == 4):
        state["abandoned_layout_ids"].append(layout)
        if mode == "refill_physx":
            print(f"[PhysX] broken envs=[0] -> abandon seeds=[{layout}]; refill from queue=[6]; new batch=[6, 5]; real_remaining=2")
        continue
    details[str(len(details))] = {"layout_id": layout, "success": False, "score": 0.4}
state.update(completed_layout_ids=sorted(v["layout_id"] for v in details.values()),
             success_nums=0, fail_nums=len(details), unstable_nums=unstable)
if os.environ.get("NORMAL_DROP_PLAN"):
    # Official persist_resume_manifest serializes only its declared fields.
    state.pop("layout_ids", None)
manifest.write_text(json.dumps(state))
if details and mode not in ("manifestpartial", "manifest_full_crash", "manifest_full_resume"):
    result = base / os.environ["ROBODOJO_RUN_ID"] / "_result.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps({"details": details, "eval_time": len(details), "score": 40.0,
                                 "success_rate": 0.0}))
if mode in ("partial", "manifestpartial", "manifest_full_crash"):
    raise SystemExit(1)
if mode == "no_completion":
    raise SystemExit(0)
print(f"Success nums: 0, Fail nums: {len(details) + (mode == 'contradict_counts')}, Unstable nums: {unstable}", flush=True)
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


@pytest.mark.parametrize("mode", ["refill_physx", "refill_unstable"])
def test_normal_official_refill_completes_real_slots(normal_checkout, tmp_path, mode):
    args = _normal_public_args(tmp_path, mode)
    args.layout_fallback_ids = [6]
    summary = robodojo_runner.run_evaluation(args)
    assert summary["completed"] and summary["returncode"] == 0
    assert summary["actual_layout_ids"] == [5, 6]
    assert summary["refilled_layout_ids"] == [6]
    assert summary["missing_planned_layout_ids"] == []
    assert summary["physx_abandoned_layout_ids"] == ([4] if mode == "refill_physx" else [])
    rows = {row["episode_idx"]: row for row in _normal_rows(args)}
    assert {slot: row["layout_id"] for slot, row in rows.items()} == {10: 6, 11: 5}
    assert {slot: row["planned_layout_id"] for slot, row in rows.items()} == {10: 4, 11: 5}
    assert not any(row.get("skipped") for row in rows.values())


def test_normal_refill_pool_exhaustion_is_not_full_coverage(normal_checkout, tmp_path):
    args = _normal_public_args(tmp_path, "refill_unstable")
    args.layout_fallback_ids = []
    summary = robodojo_runner.run_evaluation(args)
    assert not summary["completed"] and summary["returncode"] != 0
    assert summary["missing_planned_layout_ids"] == [4]
    assert [r["layout_id"] for r in _normal_rows(args)] == [5]


@pytest.mark.parametrize("mode", ["mixed", "allunstable"])
def test_normal_authoritative_mixed_and_allunstable_cover_without_repair(normal_checkout, tmp_path, mode):
    from loongforge.evaluation.embodied.orchestrator import coordinator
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
    args = _normal_public_args(tmp_path, "partial")
    partial = robodojo_runner.run_evaluation(args)
    rows = _normal_rows(args)
    assert partial["returncode"] != 0
    assert [(r["layout_id"], r["episode_idx"], r["score"]) for r in rows] == [(5, 11, 0.4)]
    assert rows[0]["episode_id"] == "robodojo/stack_bowls/seed0/layout0005"
    assert partial["missing_planned_layout_ids"] == [4]
    args.sim_env["NORMAL_MODE"] = "full"
    final = robodojo_runner.run_evaluation(args)
    assert final["completed"] and final["missing_planned_layout_ids"] == []
    repaired = _normal_rows(args)
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [event["wanted"] for event in observed] == [[4, 5], [4]]
    assert {event["state"]["run_id"] for event in observed} == {args.run_id}
    assert {(r["layout_id"], r["episode_idx"], r["score"]) for r in repaired} == {(4, 10, 0.4), (5, 11, 0.4)}
    # Both are real official model failures; no missing-layout placeholder was added.
    assert len(repaired) == 2 and all(r["success"] == 0 and not r.get("skipped") for r in repaired)


def test_normal_retry_releases_abandonment_and_reports_incomplete_without_fake_coverage(normal_checkout, tmp_path):
    args = _normal_public_args(tmp_path, "partial")
    assert robodojo_runner.run_evaluation(args)["returncode"] != 0
    manifest = robodojo_runner.result_dir(args).parent / f"_resume_{args.run_id}.json"
    state = json.loads(manifest.read_text())
    assert state["completed_layout_ids"] == [5] and set(state["abandoned_layout_ids"]) == {0, 1, 2, 3, 4, 6}
    args.sim_env["NORMAL_MODE"] = "abandoned"
    args.output_dir = str(tmp_path / "retry")
    incomplete = robodojo_runner.run_evaluation(args)
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert observed[-1]["wanted"] == [4]
    assert observed[-1]["state"]["completed_layout_ids"] == [5]
    assert set(observed[-1]["state"]["abandoned_layout_ids"]) == {0, 1, 2, 3, 6}
    assert incomplete["returncode"] != 0 and not incomplete["completed"] and incomplete["error"]
    rows = _normal_rows(args)
    assert [r["layout_id"] for r in rows] == [5] and not rows[0].get("skipped")
    assert incomplete["missing_planned_layout_ids"] == [4]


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


def test_normal_retry_after_refill_keeps_real_episodes_and_slots(normal_checkout, tmp_path):
    args = _normal_public_args(tmp_path, "refill_physx")
    args.layout_fallback_ids = [6]
    assert robodojo_runner.run_evaluation(args)["completed"]
    first = _normal_rows(args)
    args.output_dir = str(tmp_path / "second_after_refill")
    assert robodojo_runner.run_evaluation(args)["completed"]
    second = _normal_rows(args)
    columns = ("episode_idx", "episode_id", "layout_id", "planned_layout_id", "success", "score")
    assert [{k: r[k] for k in columns} for r in first] == [{k: r[k] for k in columns} for r in second]
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert observed[-1]["wanted"] == []
    assert observed[-1]["state"]["completed_layout_ids"] == [5, 6]
    assert second[0]["layout_id"] == 5
    assert 4 not in observed[-1]["state"]["abandoned_layout_ids"]


def test_normal_full_resume_preserves_details_when_official_writes_no_result(normal_checkout, tmp_path):
    args = _normal_public_args(tmp_path, "manifest_full_crash")
    assert not robodojo_runner.run_evaluation(args)["completed"]
    assert not (robodojo_runner.result_dir(args) / "_result.json").exists()
    args.sim_env["NORMAL_MODE"] = "manifest_full_resume"
    for attempt in range(2):
        args.output_dir = str(tmp_path / f"full_resume_{attempt}")
        assert robodojo_runner.run_evaluation(args)["completed"]
        assert {row["layout_id"] for row in _normal_rows(args)} == {4, 5}
    observed = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [entry["wanted"] for entry in observed] == [[4, 5], [], []]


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
    robodojo_runner._layout_plan_path(args).unlink()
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
    from loongforge.evaluation.embodied.orchestrator import coordinator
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
                      "layout_fallback": False,  # This matrix covers legacy fixed-layout semantics.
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
        assert len(observed) == coordinator.MAX_ATTEMPTS * (1 + coordinator.MAX_REPAIR_ROUNDS)
        assert all(not path.read_text().strip() for path in (tmp_path / "round").glob("worker_*/results.jsonl"))
    elif mode == "recover":
        assert result["validation"]["ok"]
        assert result["summary"]["n_episodes"] == 2 and result["summary"]["successes"] == 0
        assert [row["wanted"] for row in observed] == [[4, 5], [4]]
        assert len({row["state"]["run_id"] for row in observed}) == 1
        assert result["repair_rounds"] == 0 and result["failed_units"] == []
    elif mode in ("no_completion", "contradict_counts"):
        assert not result["validation"]["ok"] and result["failed_units"] == [0]
        assert result["validation"]["completion_failed_shards"]
        assert len(observed) == coordinator.MAX_ATTEMPTS * (1 + coordinator.MAX_REPAIR_ROUNDS)
        assert result["repair_rounds"] == coordinator.MAX_REPAIR_ROUNDS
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
        assert result["validation"]["evaluated"] == result["summary"]["n_episodes"]
        assert result["validation"]["success_rate"] == result["summary"]["success_rate"]


def _write_layout_assets(root: pathlib.Path, task: str, count: int) -> None:
    directory = root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (directory / f"{task}_{i}.json").write_text("{}", encoding="utf-8")


def test_plan_robodojo_assigns_the_unused_layouts_as_fallback(tmp_path):
    """The official client refills a bad seed from the task pool; the planner hands it over."""
    _write_layout_assets(tmp_path, "stack_bowls", 55)
    config = {"benchmark": {"name": "robodojo", "task_episodes": {"stack_bowls": 50},
                            "episodes_per_chunk": 50, "env_cfg_type": "arx_x5", "seed": 0},
              "env": {"robodojo_root": str(tmp_path)}}
    shards = plan_robodojo(config, 8)
    assert len(shards) == 1
    patch = shards[0]["overrides"]["benchmark"]
    assert patch["layout_ids"] == list(range(50))
    assert patch["fallback_layout_ids"] == list(range(50, 55))
    assert shards[0]["expected"] == 50


def test_plan_robodojo_all_shards_share_candidates_outside_the_primary_union(tmp_path):
    _write_layout_assets(tmp_path, "stack_bowls", 55)
    config = {"benchmark": {"name": "robodojo", "task_episodes": {"stack_bowls": 50},
                            "episodes_per_chunk": 25, "env_cfg_type": "arx_x5", "seed": 0},
              "env": {"robodojo_root": str(tmp_path)}}
    shards = plan_robodojo(config, 8)
    assert len(shards) == 2
    patches = [shard["overrides"]["benchmark"] for shard in shards]
    assert [patch["layout_ids"] for patch in patches] == [list(range(25)), list(range(25, 50))]
    assert all(patch["fallback_layout_ids"] == list(range(50, 55)) for patch in patches)


def test_plan_robodojo_fallback_can_be_disabled(tmp_path):
    _write_layout_assets(tmp_path, "stack_bowls", 55)
    config = {"benchmark": {"name": "robodojo", "task_episodes": {"stack_bowls": 50},
                            "episodes_per_chunk": 50, "env_cfg_type": "arx_x5", "seed": 0,
                            "layout_fallback": False},
              "env": {"robodojo_root": str(tmp_path)}}
    shards = plan_robodojo(config, 8)
    assert shards[0]["overrides"]["benchmark"]["fallback_layout_ids"] is None


def test_write_layout_restriction_includes_the_fallback_pool(tmp_path):
    args = _runner_args(tmp_path)
    args.robodojo_root = str(tmp_path / "rd")
    _write_layout_assets(pathlib.Path(args.robodojo_root), "stack_bowls", 55)
    args.run_id = "rid"
    args.additional_info = ""
    args.layout_ids = [0, 1, 2]
    args.layout_fallback_ids = [3, 4]
    manifest = robodojo_runner.write_layout_restriction(args)
    state = json.loads(manifest.read_text(encoding="utf-8"))
    assert state["layout_ids"] == [0, 1, 2, 3, 4]
    assert state["fallback_layout_ids"] == [3, 4]
    assert args.eval_num == 3
    assert state["abandoned_layout_ids"] == list(range(5, 55))


def test_build_records_refilled_layout_replaces_the_missing_one(tmp_path):
    args = _runner_args(tmp_path)
    args.run_id = "rid"
    args.layout_ids = [0, 1]
    args.layout_fallback_ids = [50]
    result = {"details": {"0": {"layout_id": 0, "success": True, "score": 1.0},
                          "1": {"layout_id": 50, "success": False, "score": 0.4}}}
    rows = robodojo_runner.build_records(args, result, 0, 2.0)
    assert len(rows) == 2
    assert all("skipped" not in row for row in rows)
    assert [row["layout_id"] for row in rows] == [0, 50]
    assert rows[1]["episode_idx"] == 1
    assert rows[1]["episode_id"].endswith("layout0050")


def test_result_complete_accepts_a_refilled_layout(tmp_path):
    args = _runner_args(tmp_path)
    args.layout_ids = [0, 1]
    args.layout_fallback_ids = [50]
    args.eval_num = 2
    result = {"_official_completed": True,
              "details": {"0": {"layout_id": 0, "success": True, "score": 1.0},
                          "1": {"layout_id": 50, "success": False, "score": 0.4}}}
    assert robodojo_runner.result_complete(args, result)


# ── VPP2 RoboDojo EE16 (25-Hz stride-25 history + eval_batch compatibility) ─
def test_ee16_adapter_roundtrip():
    from loongforge.evaluation.embodied.adapters import robodojo as robodojo_adapter
    adapter = robodojo_adapter.RoboDojoAdapter(task_name="put_bottles_into_dustbin", seed=1, action_space="ee16")
    obs = _ee_obs(11)
    canonical = adapter.obs_to_canonical(obs, {"instruction": "put bottles", "episode_id": "ep0", "episode_step": 0})
    for key in ("left_ee_pose", "left_gripper", "right_ee_pose", "right_gripper"):
        assert key in canonical["state_raw"]
    vec = np.arange(16, dtype=np.float32) * 0.1
    act = adapter.action_from_canonical(vec)
    assert np.allclose(act["left_ee_pose"], vec[0:7])
    assert np.allclose(act["left_ee_joint_state"], vec[7:8])
    assert np.allclose(act["right_ee_pose"], vec[8:15])
    assert np.allclose(act["right_ee_joint_state"], vec[15:16])
    with pytest.raises(ValueError, match="16"):
        robodojo_adapter.ee16_to_action_dict(np.zeros(14, dtype=np.float32))


def test_vpp2_ee16_runner_chunk_start_obs_only_guard(monkeypatch, tmp_path):
    def parse(benchmark, *, sim_env=None):
        config = {
            "benchmark": {"name": "robodojo", "task_name": "put_bottles_into_dustbin", **benchmark},
            "env": {
                "robodojo_root": str(tmp_path / "robodojo"),
                "loongforge_root": str(tmp_path / "loongforge"),
                **({"sim_env": sim_env} if sim_env is not None else {}),
            },
            "run": {"run_id": "rid"},
        }
        return robodojo_runner._apply_config(robodojo_runner.build_argparser().parse_args([]), config)

    monkeypatch.setenv(robodojo_runner.CHUNK_START_OBS_ONLY_ENV, "1")
    for eval_batch in (True, False):
        args = parse(
            {"action_bridge": "vpp2_ee16", "eval_batch": eval_batch, "first_chunk_len": 24, "chunk_len": 24},
            sim_env={robodojo_runner.CHUNK_START_OBS_ONLY_ENV: "1"},
        )
        assert args.skip_intra_chunk_obs is False
        assert args.chunk_start_obs_only is False
        assert robodojo_runner.CHUNK_START_OBS_ONLY_ENV not in robodojo_runner.sim_client_env(args)
    with pytest.raises(ValueError, match="skip_intra_chunk_obs"):
        parse({"action_bridge": "vpp2_ee16", "eval_batch": True, "skip_intra_chunk_obs": True, "first_chunk_len": 24, "chunk_len": 24})
    with pytest.warns(DeprecationWarning, match="chunk_start_obs_only"):
        with pytest.raises(ValueError, match="skip_intra_chunk_obs"):
            parse({"action_bridge": "vpp2_ee16", "eval_batch": True, "chunk_start_obs_only": True, "first_chunk_len": 24, "chunk_len": 24})


def test_vpp2_ee16_single_and_batch_history_parity_73_steps(monkeypatch):
    """Both eval_batch=False and eval_batch=True feed identical 9-frame 25-Hz windows at steps 0,24,48,72."""
    from loongforge.evaluation.embodied.payload_builders.vpp2 import VPP2_PROMPT_TEMPLATE

    captured_single = {}
    captured_batch = {}

    class _FakeClient:
        def __init__(self, store, **_kwargs):
            self.store = store
            self.resets = []

        def reset(self, episode_id):
            self.resets.append(episode_id)

        def predict_action(self, *, episode_id, episode_step, disable_action_cache=False, return_action_chunk=False, **kwargs):
            assert disable_action_cache is False
            if return_action_chunk:
                self.store[int(episode_step)] = (
                    [np.array(f, copy=True) for f in kwargs["images"]],
                    list(kwargs["instructions"]),
                    np.array(kwargs["state"], copy=True),
                )
                return {"ok": True, "data": {"actions": np.zeros((24, 16), dtype=np.float32), "inference_latency_ms": 1.0}}
            if int(episode_step) % 24 == 0:
                self.store[int(episode_step)] = (
                    [np.array(f, copy=True) for f in kwargs["images"]],
                    list(kwargs["instructions"]),
                    np.array(kwargs["state"], copy=True),
                )
            return {"ok": True, "data": {"actions": np.zeros((1, 16), dtype=np.float32), "inference_latency_ms": 1.0 if int(episode_step) % 24 == 0 else None}}

    def _make_obs(step: int) -> dict:
        obs = _ee_obs(100 + step)
        # Encode step uniquely into pixels so any wrong history index fails equality immediately.
        for cam_i, cam in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist")):
            arr = np.full((60, 80, 3), (step * 3 + cam_i * 7) % 256, dtype=np.uint8)
            obs["vision"][cam]["color"] = arr
        obs["instruction"] = "put bottles into dustbin"
        obs["env_idx"] = 0
        return obs

    base_cfg = {
        "action_bridge": "vpp2_ee16",
        "task_name": "put_bottles_into_dustbin",
        "seed": 1,
        "env_cfg_type": "arx_x5",
        "first_chunk_len": 24,
        "chunk_len": 24,
        "lf_host": "127.0.0.1",
        "lf_port": 62201,
    }
    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", lambda **kw: _FakeClient(captured_single, **kw))
    single_model = robodojo_policy.RoboDojoPolicyModel(base_cfg)
    single_model.reset()
    for chunk_start in (0, 24, 48, 72):
        out = single_model.get_action(_make_obs(chunk_start))
        assert len(out["actions"]) == 24 and out["chunk_end"] is True and out["update_obs_in_chunk"] is True
        if chunk_start < 72:
            for inner in range(1, 24):
                single_model.update_obs(_make_obs(chunk_start + inner))

    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", lambda **kw: _FakeClient(captured_batch, **kw))
    batch_model = robodojo_policy.RoboDojoPolicyModel(base_cfg)
    batch_model.reset()
    for chunk_start in (0, 24, 48, 72):
        batch_model.update_obs_batch([_make_obs(chunk_start)])
        out = batch_model.get_action_batch([0])
        assert len(out) == 1 and len(out[0]) == 24
        if chunk_start < 72:
            for inner in range(1, 24):
                batch_model.update_obs_batch([_make_obs(chunk_start + inner)])

    assert sorted(captured_single) == [0, 24, 48, 72]
    assert sorted(captured_batch) == [0, 24, 48, 72]
    for s in (0, 24, 48, 72):
        imgs_s, instr_s, state_s = captured_single[s]
        imgs_b, instr_b, state_b = captured_batch[s]
        assert instr_s == instr_b == [VPP2_PROMPT_TEMPLATE.format(task="put bottles into dustbin")]
        assert np.array_equal(state_s, state_b)
        assert len(imgs_s) == len(imgs_b) == 9
        for a, b in zip(imgs_s, imgs_b):
            assert a.shape == (240, 416, 3) and a.dtype == np.uint8
            assert np.array_equal(a, b)
    # At step 48, offset -25 is step 23 (an in-chunk step from chunk 0), distinct from anchor (step 0) and step 48.
    frames_48 = captured_batch[48][0]
    assert not np.array_equal(frames_48[-2], frames_48[0])
    assert not np.array_equal(frames_48[-2], frames_48[-1])

    # Simulated chunk_start_obs_only=True skip must fail fast instead of silently shifting history.
    bad_model = robodojo_policy.RoboDojoPolicyModel(base_cfg)
    bad_model.reset()
    bad_model.update_obs_batch([_make_obs(0)])
    bad_model.get_action_batch([0])
    bad_model.update_obs_batch([_make_obs(24)])
    with pytest.raises(RuntimeError, match="skip_intra_chunk_obs"):
        bad_model.get_action_batch([0])


def test_vpp2_ee16_history_parity_1201_steps_and_reset(monkeypatch):
    """Verify stride-25 9-frame history across two LCM(24,25)=600 cycles (1,201 steps) and post-reset."""
    from loongforge.evaluation.embodied.payload_builders.vpp2 import VPP2PayloadBuilder

    # Lightweight deterministic encoder to verify exact frame indices across 1,502 steps rapidly.
    def _tag_tshape(head, left, right):
        out = np.zeros((4, 4, 3), dtype=np.uint8)
        out[0, 0] = head[0, 0]
        return out

    monkeypatch.setattr(
        "loongforge.evaluation.embodied.payload_builders.vpp2.compose_robodojo_tshape_uint8",
        _tag_tshape,
    )

    captured_single = {}
    captured_batch = {}

    class _FakeClient:
        def __init__(self, store, **_kwargs):
            self.store = store
            self.episode_idx = -1

        def reset(self, episode_id):
            self.episode_idx += 1

        def predict_action(self, *, episode_id, episode_step, disable_action_cache=False, return_action_chunk=False, **kwargs):
            assert disable_action_cache is False
            step = int(episode_step)
            if return_action_chunk:
                self.store[(self.episode_idx, step)] = [tuple(int(x) for x in f[0, 0]) for f in kwargs["images"]]
                return {"ok": True, "data": {"actions": np.zeros((24, 16), dtype=np.float32), "inference_latency_ms": 1.0}}
            if step % 24 == 0:
                self.store[(self.episode_idx, step)] = [tuple(int(x) for x in f[0, 0]) for f in kwargs["images"]]
            return {
                "ok": True,
                "data": {"actions": np.zeros((1, 16), dtype=np.float32), "inference_latency_ms": 1.0 if step % 24 == 0 else None},
            }

    def _make_obs(ep_idx: int, step: int) -> dict:
        obs = _ee_obs(step % 32)
        pixel = np.array([step // 256, step % 256, ep_idx], dtype=np.uint8)
        arr = np.broadcast_to(pixel, (8, 8, 3)).copy()
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            obs["vision"][cam]["color"] = arr
        obs["instruction"] = "swap blocks"
        obs["env_idx"] = 0
        return obs

    base_cfg = {
        "action_bridge": "vpp2_ee16",
        "task_name": "swap_blocks",
        "seed": 1,
        "env_cfg_type": "arx_x5",
        "first_chunk_len": 24,
        "chunk_len": 24,
        "lf_host": "127.0.0.1",
        "lf_port": 62201,
    }
    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", lambda **kw: _FakeClient(captured_single, **kw))
    single_model = robodojo_policy.RoboDojoPolicyModel(base_cfg)
    for ep_idx, n_steps in ((0, 1201), (1, 301)):
        single_model.reset()
        for chunk_start in range(0, n_steps, 24):
            out = single_model.get_action(_make_obs(ep_idx, chunk_start))
            assert len(out["actions"]) == 24 and out["update_obs_in_chunk"] is True
            for inner in range(1, 24):
                if chunk_start + inner < n_steps:
                    single_model.update_obs(_make_obs(ep_idx, chunk_start + inner))

    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", lambda **kw: _FakeClient(captured_batch, **kw))
    batch_model = robodojo_policy.RoboDojoPolicyModel(base_cfg)
    for ep_idx, n_steps in ((0, 1201), (1, 301)):
        batch_model.reset()
        for chunk_start in range(0, n_steps, 24):
            batch_model.update_obs_batch([_make_obs(ep_idx, chunk_start)])
            out = batch_model.get_action_batch([0])
            assert len(out) == 1 and len(out[0]) == 24
            for inner in range(1, min(24, n_steps - chunk_start)):
                batch_model.update_obs_batch([_make_obs(ep_idx, chunk_start + inner)])

    assert sorted(captured_single) == sorted(captured_batch)
    # Check critical replan points spanning eviction (>177) and both LCM(24,25)=600 phase cycles.
    for critical in (0, 24, 168, 192, 216, 576, 600, 624, 1176, 1200):
        assert (0, critical) in captured_single
    assert (1, 0) in captured_single and (1, 288) in captured_single
    for (ep_idx, t), got_single in captured_single.items():
        got_batch = captured_batch[(ep_idx, t)]
        assert got_single == got_batch
        expected_steps = [0] + [max(0, t - 25 * k) for k in range(7, -1, -1)]
        expected_tags = [(s // 256, s % 256, ep_idx) for s in expected_steps]
        assert got_single == expected_tags
    # Confirm bounded history deque never leaks beyond 177 frames.
    assert isinstance(single_model.payload_builder, VPP2PayloadBuilder)
    assert len(single_model.payload_builder._history) <= 177


def test_vpp2_ee16_strict_step_cache_and_fault_injection(monkeypatch):
    """Strict episode_step cache validation enforces exact chunk slots, 4-way isolation, and rejects faults."""
    from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy

    class _StubModel:
        def __init__(self):
            self.calls = []

        def predict_action(self, images, instructions, state=None, dataset_stats=None, episode_id="default", episode_step=0):
            call_idx = len(self.calls)
            self.calls.append((episode_id, int(episode_step)))
            chunk = np.zeros((24, 16), dtype=np.float32)
            chunk[:, 0] = float(call_idx)
            chunk[:, 1] = float(episode_step)
            chunk[:, 2] = np.arange(24, dtype=np.float32)
            return chunk

    stub = _StubModel()
    policy = GenericPredictActionPolicy(
        model=stub,
        metadata={"action_dim": 16, "strict_episode_step_cache": True, "supports_batching": False},
        action_dim=16,
    )
    img = [np.zeros((4, 4, 3), dtype=np.uint8)]
    st = np.zeros(16, dtype=np.float32)

    # 1. Normal 73-step single-env rollout: inference only at 0, 24, 48, 72.
    policy.reset("ep_seq")
    for step in range(73):
        resp = policy.predict_action(images=img, instructions=["p"], episode_id="ep_seq", episode_step=step, state=st)
        act = resp["actions"][0]
        assert int(act[1]) == (step // 24) * 24
        assert int(act[2]) == step % 24
        assert (resp["inference_latency_ms"] is not None) == (step % 24 == 0)
    assert [s for ep, s in stub.calls if ep == "ep_seq"] == [0, 24, 48, 72]

    # 2. 4-way interleaved clients with independent async resets.
    steps = {f"c{i}": 0 for i in range(4)}
    for ep in steps:
        policy.reset(ep)
    rng = np.random.default_rng(123)
    for _ in range(240):
        ep = f"c{int(rng.integers(0, 4))}"
        if steps[ep] > 0 and rng.random() < 0.08:
            policy.reset(ep)
            steps[ep] = 0
        s = steps[ep]
        resp = policy.predict_action(images=img, instructions=["p"], episode_id=ep, episode_step=s, state=st)
        assert int(resp["actions"][0][1]) == (s // 24) * 24
        assert int(resp["actions"][0][2]) == s % 24
        steps[ep] += 1

    # 3. Asymmetric server-cached schedule (first_chunk_len=8, subsequent chunk_len=24: 0 -> 8 -> 32 -> 56).
    class _AsymmetricModel:
        def predict_action(self, images, instructions, state=None, dataset_stats=None, episode_id="default", episode_step=0):
            length = 8 if int(episode_step) == 0 else 24
            return np.full((length, 16), float(episode_step), dtype=np.float32)

    asym_policy = GenericPredictActionPolicy(
        model=_AsymmetricModel(),
        metadata={"action_dim": 16, "strict_episode_step_cache": True, "supports_batching": False},
        action_dim=16,
    )
    asym_policy.reset("ep_asym")
    for s in range(60):
        resp = asym_policy.predict_action(images=img, instructions=["p"], episode_id="ep_asym", episode_step=s, state=st)
        expected_start = 0 if s < 8 else (8 if s < 32 else (32 if s < 56 else 56))
        assert int(resp["actions"][0, 0]) == expected_start
    # Replan boundary continuity still rejects out-of-order steps on asymmetric schedules.
    asym_policy.reset("ep_asym_fault")
    for s in range(32):
        asym_policy.predict_action(images=img, instructions=["p"], episode_id="ep_asym_fault", episode_step=s, state=st)
    with pytest.raises(ValueError, match="expected replan step 32"):
        asym_policy.predict_action(images=img, instructions=["p"], episode_id="ep_asym_fault", episode_step=31, state=st)

    # 4. Client-owned chunk mode (return_action_chunk=True): receding-horizon execution shorter than prediction horizon.
    class _RHCModel:
        def predict_action(self, images, instructions, state=None, dataset_stats=None, episode_id="default", episode_step=0):
            return np.full((50, 16), float(episode_step), dtype=np.float32)

    rhc_policy = GenericPredictActionPolicy(
        model=_RHCModel(),
        metadata={"action_dim": 16, "strict_episode_step_cache": True, "supports_batching": False},
        action_dim=16,
    )
    rhc_policy.reset("ep_rhc")
    for s in (0, 10, 20, 30):
        resp = rhc_policy.predict_action(
            images=img, instructions=["p"], episode_id="ep_rhc", episode_step=s, state=st, return_action_chunk=True
        )
        assert resp["actions"].shape == (50, 16) and int(resp["actions"][0, 0]) == s

    # 5. Server-side closed-loop disable_action_cache=True validates 1-step continuity without forbidding the flag.
    policy.reset("ep_closed_loop")
    for s in (0, 1, 2):
        resp = policy.predict_action(
            images=img, instructions=["p"], episode_id="ep_closed_loop", episode_step=s, state=st, disable_action_cache=True
        )
        assert resp["actions"].shape == (1, 16) and resp["inference_latency_ms"] is not None
    with pytest.raises(ValueError, match="expected step 3"):
        policy.predict_action(
            images=img, instructions=["p"], episode_id="ep_closed_loop", episode_step=4, state=st, disable_action_cache=True
        )

    # 6. Server-cached fault injections: non-zero post-reset, duplicate step, skipped step, wrong replan step.
    policy.reset("ep_fault")
    with pytest.raises(ValueError, match="expected step 0"):
        policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=1, state=st)
    policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=0, state=st)
    with pytest.raises(ValueError, match="expected step 1"):
        policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=0, state=st)
    with pytest.raises(ValueError, match="expected step 1"):
        policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=5, state=st)
    for s in range(1, 24):
        policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=s, state=st)
    with pytest.raises(ValueError, match="expected replan step 24"):
        policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=23, state=st)
    with pytest.raises(ValueError, match="expected replan step 24"):
        policy.predict_action(images=img, instructions=["p"], episode_id="ep_fault", episode_step=25, state=st)

    # 5. Client-side top-level disable_action_cache=True must also be rejected for vpp2_ee16.
    class _DummyClient:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", _DummyClient)
    with pytest.raises(ValueError, match="disable_action_cache"):
        robodojo_policy.RoboDojoPolicyModel({
            "action_bridge": "vpp2_ee16",
            "task_name": "swap_blocks",
            "seed": 1,
            "env_cfg_type": "arx_x5",
            "first_chunk_len": 24,
            "chunk_len": 24,
            "lf_host": "127.0.0.1",
            "lf_port": 62201,
            "disable_action_cache": True,
        })


def test_vpp2_ee16_instruction_extraction_and_action_trace_serializable(monkeypatch, tmp_path):
    """Verify VPP2 prompt extraction parity and float32/JSONL trace round-trip of EE16 action dicts."""
    from loongforge.evaluation.embodied.adapters import robodojo as robodojo_adapter
    from loongforge.evaluation.embodied.payload_builders.vpp2 import VPP2_PROMPT_TEMPLATE

    captured = []

    class _FakeClient:
        def __init__(self, **_kwargs):
            pass

        def reset(self, episode_id):
            pass

        def predict_action(self, *, episode_id, episode_step, disable_action_cache=False, return_action_chunk=False, **kwargs):
            assert return_action_chunk is True
            captured.append(list(kwargs["instructions"]))
            rng = np.random.default_rng(episode_step + 7)
            act = rng.standard_normal((24, 16)).astype(np.float32)
            return {"ok": True, "data": {"actions": act, "inference_latency_ms": 1.0}}

    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", _FakeClient)
    model = robodojo_policy.RoboDojoPolicyModel({
        "action_bridge": "vpp2_ee16",
        "task_name": "swap_blocks",
        "seed": 1,
        "env_cfg_type": "arx_x5",
        "first_chunk_len": 24,
        "chunk_len": 24,
        "lf_host": "127.0.0.1",
        "lf_port": 62201,
        "trace_dir": str(tmp_path),
    })

    assert model._extract_instruction({"task_instruction": "  swap blocks  ", "instruction": "ignored"}) == "swap blocks"
    assert model._extract_instruction({"instruction": np.str_("  pick cup ")}) == "pick cup"
    assert model._extract_instruction({"instructions": ["first task", "second"]}) == "first task"
    assert model._extract_instruction({"instruction": "   "}) == "follow the instruction"
    assert model._extract_instruction({}) == "follow the instruction"

    # End-to-end get_action + JSONL trace serialization (must remain JSON-serializable without ndarray TypeError).
    model.reset()
    obs = _ee_obs(1)
    obs["instruction"] = "  swap blocks  "
    out = model.get_action(obs)
    model.on_trial_end()
    assert captured == [[VPP2_PROMPT_TEMPLATE.format(task="swap blocks")]]
    trace_files = list(tmp_path.glob("*.jsonl"))
    assert len(trace_files) == 1
    row = json.loads(trace_files[0].read_text(encoding="utf-8").strip().splitlines()[0])
    assert row["instruction"] == "swap blocks"
    assert set(row["env_action"]) == {"left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"}

    # Exact float32 ndarray parity with official policy/VPP2/model.py across 500 random EE16 vectors.
    rng = np.random.default_rng(42)
    for _ in range(500):
        vec = rng.standard_normal(16).astype(np.float32)
        act = robodojo_adapter.ee16_to_action_dict(vec)
        for key, shape in (
            ("left_ee_pose", (7,)),
            ("left_ee_joint_state", (1,)),
            ("right_ee_pose", (7,)),
            ("right_ee_joint_state", (1,)),
        ):
            assert isinstance(act[key], np.ndarray) and act[key].dtype == np.float32 and act[key].shape == shape
        rebuilt = np.concatenate([
            act["left_ee_pose"],
            act["left_ee_joint_state"],
            act["right_ee_pose"],
            act["right_ee_joint_state"],
        ])
        assert np.array_equal(rebuilt, vec)


def test_vpp2_ee16_official_deploy_loop_and_runner_defaults(monkeypatch):
    """Verify 1:1 call-order parity with official VPP2/deploy.py and official-aligned runner defaults."""
    from loongforge.evaluation.embodied.bridges import robodojo_deploy

    class _MockEnv:
        def __init__(self, end_at: int):
            self.end_at = end_at
            self.step_cnt = 0
            self.ended = False
            self.events = []

        def is_episode_end(self):
            self.events.append(("is_end", self.step_cnt, self.ended))
            return self.ended

        def get_obs(self):
            self.events.append(("get_obs", self.step_cnt))
            obs = _ee_obs(self.step_cnt)
            obs["instruction"] = "swap blocks"
            return obs

        def take_action(self, action):
            assert isinstance(action["left_ee_pose"], np.ndarray) and action["left_ee_pose"].dtype == np.float32
            self.events.append(("take_action", self.step_cnt, self.ended))
            if not self.ended:
                self.step_cnt += 1
                if self.step_cnt >= self.end_at:
                    self.ended = True

    def _official_eval_one_episode(env, chunk_fn):
        while not env.is_episode_end():
            env.get_obs()
            actions = chunk_fn()
            for idx, act in enumerate(actions):
                env.take_action(act)
                if idx != len(actions) - 1:
                    env.get_obs()

    class _FakeClient:
        def __init__(self, **_kwargs):
            self.steps = []

        def reset(self, episode_id):
            pass

        def predict_action(self, *, episode_id, episode_step, disable_action_cache=False, return_action_chunk=False, **kwargs):
            assert return_action_chunk is True and disable_action_cache is False
            self.steps.append(int(episode_step))
            return {"ok": True, "data": {"actions": np.zeros((24, 16), dtype=np.float32), "inference_latency_ms": 1.0}}

    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", _FakeClient)
    model = robodojo_policy.RoboDojoPolicyModel({
        "action_bridge": "vpp2_ee16",
        "task_name": "swap_blocks",
        "seed": 1,
        "env_cfg_type": "arx_x5",
        "first_chunk_len": 24,
        "chunk_len": 24,
        "lf_host": "127.0.0.1",
        "lf_port": 62201,
    })

    class _DirectClient:
        def call(self, func_name=None, obs=None):
            if func_name == "reset":
                return model.reset()
            if func_name == "update_obs":
                return model.update_obs(obs)
            if func_name == "get_action":
                return model.get_action(obs)
            raise AssertionError(func_name)

    zero_chunk = [
        {
            "left_ee_pose": np.zeros(7, dtype=np.float32),
            "left_ee_joint_state": np.zeros(1, dtype=np.float32),
            "right_ee_pose": np.zeros(7, dtype=np.float32),
            "right_ee_joint_state": np.zeros(1, dtype=np.float32),
        }
        for _ in range(24)
    ]
    for end_at in (1, 13, 23, 24, 25, 48, 73):
        env_lf = _MockEnv(end_at)
        env_off = _MockEnv(end_at)
        robodojo_deploy.eval_one_episode(env_lf, _DirectClient())
        _official_eval_one_episode(env_off, lambda: zero_chunk)
        assert env_lf.events == env_off.events, f"call-order mismatch for end_at={end_at}"

    # Verify vpp2_ee16 defaults sim_patches=[] and parallel config produces exact 222 shards.
    args = robodojo_runner._apply_config(
        robodojo_runner.build_argparser().parse_args([]),
        {"benchmark": {"name": "robodojo", "task_name": "swap_blocks", "action_bridge": "vpp2_ee16", "first_chunk_len": 24, "chunk_len": 24}},
    )
    assert args.sim_patches == []
    cfg_dir = pathlib.Path(__file__).resolve().parents[4] / "examples/vpp2/eval/configs/robodojo"
    cfg = yaml.safe_load((cfg_dir / "robodojo_all_tasks_parallel.yaml").read_text(encoding="utf-8"))
    assert cfg["benchmark"]["skip_intra_chunk_obs"] is False
    assert cfg["benchmark"]["sim_patches"] == []
    assert cfg["env"]["sim_env"] == {"OMP_NUM_THREADS": "6"}
    assert cfg["server"]["warmup"] is False
    assert cfg["model"]["video_dit_config"]["use_gradient_checkpointing"] is False
    assert cfg["model"]["action_dit_config"]["use_gradient_checkpointing"] is False
    shards = plan_robodojo(cfg, 32)
    assert len(shards) == 222 and sum(s["expected"] for s in shards) == 2100

    single_cfg = yaml.safe_load((cfg_dir / "put_bottles_into_dustbin.yaml").read_text(encoding="utf-8"))
    assert single_cfg["benchmark"]["skip_intra_chunk_obs"] is False
    assert single_cfg["benchmark"]["sim_patches"] == []
    assert single_cfg["env"]["sim_env"] == {"OMP_NUM_THREADS": "6"}
    assert single_cfg["server"]["warmup"] is False
    assert single_cfg["model"]["video_dit_config"]["use_gradient_checkpointing"] is False
    assert single_cfg["model"]["action_dit_config"]["use_gradient_checkpointing"] is False


def test_vpp2_ee16_warm_reset_clears_history_and_matches_fresh_policy(monkeypatch):
    """Verify reset() immediately clears builder/decoder state and warm-reused episodes match cold starts bit-for-bit."""
    from loongforge.evaluation.embodied.bridges import robodojo_deploy

    def _make_recorder():
        calls = []

        class _RecordingClient:
            def __init__(self, **_kwargs):
                pass

            def reset(self, episode_id):
                pass

            def predict_action(self, *, episode_id, episode_step, disable_action_cache=False, return_action_chunk=False, **kwargs):
                assert return_action_chunk is True
                def _freeze(val):
                    if isinstance(val, np.ndarray):
                        return val.copy()
                    if isinstance(val, dict):
                        return {k: _freeze(v) for k, v in val.items()}
                    if isinstance(val, (list, tuple)):
                        return [_freeze(v) for v in val]
                    return val

                calls.append({
                    "episode_step": episode_step,
                    "disable_action_cache": disable_action_cache,
                    "kwargs": _freeze(kwargs),
                })
                rng = np.random.default_rng(1000 + episode_step)
                act = rng.standard_normal((24, 16)).astype(np.float32)
                return {"ok": True, "data": {"actions": act, "inference_latency_ms": 0.5}}

        return calls, _RecordingClient

    class _SeqEnv:
        def __init__(self, end_at: int, seed_offset: int):
            self.end_at = end_at
            self.seed_offset = seed_offset
            self.step_cnt = 0
            self.ended = False
            self.actions = []

        def is_episode_end(self):
            return self.ended

        def get_obs(self):
            obs = _ee_obs(self.seed_offset + self.step_cnt)
            obs["instruction"] = f"task {self.seed_offset}"
            return obs

        def take_action(self, action):
            self.actions.append({k: np.asarray(v).copy() for k, v in action.items()})
            if not self.ended:
                self.step_cnt += 1
                if self.step_cnt >= self.end_at:
                    self.ended = True

    class _DirectBridgeClient:
        def __init__(self, model):
            self._m = model

        def call(self, func_name, obs=None):
            fn = getattr(self._m, func_name)
            return fn() if obs is None else fn(obs)

    cfg = {
        "action_bridge": "vpp2_ee16",
        "task_name": "swap_blocks",
        "seed": 1,
        "env_cfg_type": "arx_x5",
        "first_chunk_len": 24,
        "chunk_len": 24,
        "lf_host": "127.0.0.1",
        "lf_port": 62201,
    }
    warm_calls, warm_cls = _make_recorder()
    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", warm_cls)
    warm_model = robodojo_policy.RoboDojoPolicyModel(cfg)
    warm_client = _DirectBridgeClient(warm_model)

    episodes = [(13, 10), (48, 200), (205, 500)]
    warm_actions = []
    for end_at, seed_offset in episodes:
        # Mirror RoboDojo double-reset across warm-reused episodes.
        warm_model.reset()
        assert warm_model.episode_id is None
        assert warm_model.episode_step == 0
        assert warm_model.payload_builder._anchor_frame is None
        assert len(warm_model.payload_builder._history) == 0
        env = _SeqEnv(end_at, seed_offset)
        robodojo_deploy.eval_one_episode(env, warm_client)
        warm_actions.append(env.actions)

    cold_calls, cold_cls = _make_recorder()
    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", cold_cls)
    cold_actions = []
    for end_at, seed_offset in episodes:
        fresh_model = robodojo_policy.RoboDojoPolicyModel(cfg)
        env = _SeqEnv(end_at, seed_offset)
        robodojo_deploy.eval_one_episode(env, _DirectBridgeClient(fresh_model))
        cold_actions.append(env.actions)

    assert len(warm_calls) == len(cold_calls) and len(warm_calls) == 1 + 2 + 9
    def _assert_bit_equal(a, b):
        if isinstance(a, np.ndarray):
            assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
        elif isinstance(a, dict):
            assert isinstance(b, dict) and set(a) == set(b)
            for k in a:
                _assert_bit_equal(a[k], b[k])
        elif isinstance(a, list):
            assert isinstance(b, list) and len(a) == len(b)
            for x, y in zip(a, b):
                _assert_bit_equal(x, y)
        else:
            assert a == b

    for w, c in zip(warm_calls, cold_calls):
        assert w["episode_step"] == c["episode_step"]
        assert w["disable_action_cache"] == c["disable_action_cache"]
        _assert_bit_equal(w["kwargs"], c["kwargs"])
    for w_ep, c_ep in zip(warm_actions, cold_actions):
        assert len(w_ep) == len(c_ep)
        for wa, ca in zip(w_ep, c_ep):
            assert set(wa) == set(ca)
            for k in wa:
                assert np.array_equal(wa[k], ca[k])


def test_ensure_plugin_atomic_write_leaves_no_tmp_files(tmp_path):
    """ensure_plugin writes atomically via temp file + os.replace and leaves no stale temp files."""
    pkg = robodojo_runner.ensure_plugin(tmp_path, batch=False)
    assert (pkg / "model.py").is_file()
    assert (pkg / "deploy.py").is_file()
    assert list(pkg.glob("*.tmp.*")) == []
    # Second call is idempotent and leaves no temp artifacts.
    pkg2 = robodojo_runner.ensure_plugin(tmp_path, batch=False)
    assert pkg2 == pkg
    assert list(pkg.glob("*.tmp.*")) == []


def test_start_policy_server_thread_defaults_scoped_to_vpp2_ee16(monkeypatch, tmp_path):
    """Only vpp2_ee16 defaults bridge CPU thread counts to 1; other bridges and explicit user values stay intact."""
    thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    captured_envs = []

    def _fake_popen(_cmd, *, env, **_kw):
        captured_envs.append(dict(env))
        return object()

    monkeypatch.setattr(robodojo_runner.subprocess, "Popen", _fake_popen)
    for var in thread_vars:
        monkeypatch.delenv(var, raising=False)

    base_args = _runner_args(tmp_path)
    deploy_cfg = tmp_path / "deploy.yml"
    deploy_cfg.write_text("eval_batch: false\n", encoding="utf-8")

    # 1. Non-VPP2 bridge inherits unset thread env vars unchanged.
    base_args.action_bridge = "xvla_ee20"
    robodojo_runner.start_policy_server(base_args, deploy_cfg, tmp_path / "xvla.log")
    for var in thread_vars:
        assert var not in captured_envs[-1]

    # 2. vpp2_ee16 defaults unset thread env vars to "1".
    base_args.action_bridge = "vpp2_ee16"
    robodojo_runner.start_policy_server(base_args, deploy_cfg, tmp_path / "vpp2_default.log")
    for var in thread_vars:
        assert captured_envs[-1][var] == "1"

    # 3. Explicit user env values are never overwritten for either bridge.
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "8")
    robodojo_runner.start_policy_server(base_args, deploy_cfg, tmp_path / "vpp2_user.log")
    assert captured_envs[-1]["OMP_NUM_THREADS"] == "4"
    assert captured_envs[-1]["MKL_NUM_THREADS"] == "8"
    assert captured_envs[-1]["OPENBLAS_NUM_THREADS"] == "1"

    base_args.action_bridge = "xvla_ee20"
    robodojo_runner.start_policy_server(base_args, deploy_cfg, tmp_path / "xvla_user.log")
    assert captured_envs[-1]["OMP_NUM_THREADS"] == "4"
    assert captured_envs[-1]["MKL_NUM_THREADS"] == "8"
    assert "OPENBLAS_NUM_THREADS" not in captured_envs[-1]


def test_vpp2_ee16_validates_chunk_lengths_before_launch(monkeypatch):
    """vpp2_ee16 defaults omitted chunk lengths to 24/24 and rejects any non-24 schedule in runner and bridge."""
    def parse(benchmark):
        config = {"benchmark": {"name": "robodojo", "task_name": "swap_blocks", "action_bridge": "vpp2_ee16", **benchmark}}
        return robodojo_runner._apply_config(robodojo_runner.build_argparser().parse_args([]), config)

    args_default = parse({})
    assert args_default.first_chunk_len == 24 and args_default.chunk_len == 24

    for first, rest in ((10, 10), (32, 32), (24, 10), (10, 24)):
        with pytest.raises(ValueError, match="first_chunk_len=24 and chunk_len=24"):
            parse({"first_chunk_len": first, "chunk_len": rest})

    class _DummyClient:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setattr("loongforge.evaluation.embodied.transport.PolicyClient", _DummyClient)
    for first, rest in ((10, 10), (32, 32)):
        with pytest.raises(ValueError, match="first_chunk_len=24 and chunk_len=24"):
            robodojo_policy.RoboDojoPolicyModel({
                "action_bridge": "vpp2_ee16",
                "task_name": "swap_blocks",
                "seed": 1,
                "env_cfg_type": "arx_x5",
                "first_chunk_len": first,
                "chunk_len": rest,
                "lf_host": "127.0.0.1",
                "lf_port": 62201,
            })


def test_generic_policy_non_strict_mode_does_not_coerce_episode_step():
    """GenericPredictActionPolicy skips int(episode_step) unless strict_episode_step_cache is enabled."""
    from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy

    class _DummyModel:
        def predict_action(self, images, instructions, state=None, dataset_stats=None):
            return np.zeros((4, 7), dtype=np.float32)

    policy = GenericPredictActionPolicy(
        model=_DummyModel(),
        metadata={"action_dim": 7},
        action_dim=7,
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    for non_int_step in (None, "step_label"):
        policy.reset("ep0")
        resp = policy.predict_action(
            images=[img],
            instructions=["pick cup"],
            episode_id="ep0",
            episode_step=non_int_step,
            state=np.zeros(7, dtype=np.float32),
        )
        assert resp["actions"].shape == (1, 7)

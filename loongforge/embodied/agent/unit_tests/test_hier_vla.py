# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the hierarchical agent with real eval builders and simulated joint steps."""

import json
import socket
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from loongforge.embodied.agent import benchmark_robodojo, run
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import CameraFrame, EpisodeSpec
from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoTaskEnvAdapter
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset
from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM
from loongforge.embodied.agent.unit_tests.test_robodojo import FakeBimanualEmbodiment, call
from loongforge.embodied.agent.vla import Sys1Monitor, VLAPolicyClient, VLAPolicyError, VLASkillExecutor
from loongforge.embodied.agent.vla.obs_adapter import action_to_step, observation_to_eval

SPEC = EpisodeSpec("robodojo", "stack_bowls", 0)


class JointRobot(FakeBimanualEmbodiment):
    arm_step_rad = 0.05

    def __init__(self, *, track=True, success_at=None, limit=200):
        super().__init__()
        self.track = track
        self.success_at = success_at
        self.limit = limit

    def reset(self, spec):
        self.joints = {arm: np.zeros(6) for arm in self.arms}
        super().reset(spec)
        self.step_limit = self.limit
        return self.observe()

    def observe(self, *, depth=False):
        obs = super().observe(depth=depth)
        arms = {name: replace(state, joint_pos=self.joints[name].copy()) for name, state in obs.arms.items()}
        cameras = {
            name: CameraFrame(np.full((32, 32, 3), self.steps + index, dtype=np.uint8))
            for index, name in enumerate(self.cameras)
        }
        return replace(obs, arms=arms, cameras=cameras)

    def step_joints(self, command):
        self.steps += 1
        if self.track:
            for arm in self.arms:
                joints = np.asarray(command[f"{arm}_arm_joint_state"])
                self.poses[arm][0] += joints[0] - self.joints[arm][0]
                self.joints[arm] = joints
                self.grippers[arm] = command[f"{arm}_ee_joint_state"][0]
        self.success = self.steps == self.success_at
        return self.observe()


def chunk(joint=0.03, gripper=0.5, length=4):
    return np.tile([joint] * 6 + [gripper] + [-joint] * 6 + [gripper], (length, 1))


@pytest.mark.parametrize("model_type", ["pi05", "fastwam", "gr00t_n1_7"])
def test_real_eval_builders_and_action_adapter(model_type):
    robot = JointRobot()
    robot.reset(SPEC)
    obs = robot.step_joints(action_to_step(chunk()[0]))
    canonical = observation_to_eval(obs, "lift the red bowl")
    np.testing.assert_allclose(canonical["state_raw"]["joint"], chunk()[0])
    assert canonical["instruction"] == "lift the red bowl"
    assert list(canonical["images"]) == ["head", "left", "right"]

    transport = Mock()
    transport.predict_action.return_value = {"ok": True, "data": {"actions": chunk(0.04)[None]}}
    client = VLAPolicyClient(model_type=model_type, transport=transport)
    decoded = client.predict(obs, "lift the red bowl", "episode")
    payload = transport.predict_action.call_args.kwargs
    np.testing.assert_allclose(payload["state"], chunk()[0])
    assert [image[0, 0, 0] for image in payload["images"]] == [1, 2, 3]
    assert "lift the red bowl" in payload["instructions"][0]
    assert payload["episode_step"] == 1 and payload["episode_id"] == "episode"
    assert payload["return_action_chunk"] and payload["disable_action_cache"]
    np.testing.assert_allclose(decoded, chunk(0.04))
    cmd = action_to_step(decoded[0])
    assert cmd["left_arm_joint_state"] == pytest.approx([0.04] * 6)
    assert cmd["right_arm_joint_state"] == pytest.approx([-0.04] * 6)
    assert cmd["right_ee_joint_state"] == [0.5]


def test_pi05_aloha_decoder_anchors_each_chunk():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    infer = Mock(return_value={"actions": np.zeros((2, 14))})
    client = VLAPolicyClient(model_options={"state_encoding": "aloha_pi"}, infer=infer)
    first = client.predict(obs, "lift", "episode")
    obs = robot.step_joints(action_to_step(chunk(0.04)[0]))
    second = client.predict(obs, "lift", "episode")
    joint_indices = [*range(6), *range(7, 13)]
    np.testing.assert_allclose(first[:, joint_indices], 0)
    np.testing.assert_allclose(second[:, joint_indices], chunk(0.04, length=2)[:, joint_indices])
    assert not np.array_equal(infer.call_args_list[0].kwargs["state"], infer.call_args.kwargs["state"])


@pytest.mark.parametrize("response,match", [
    ({"status": "error", "error": {"message": "server offline"}}, "server offline"),
    ({"actions": np.full((2, 14), np.nan)}, "Invalid action chunk"),
    ({"actions": np.zeros((2, 7))}, "Invalid decoded joint14 chunk"),
    ({"actions": []}, "Invalid action chunk"),
])
def test_client_policy_errors(response, match):
    with pytest.raises(VLAPolicyError, match=match):
        VLAPolicyClient(infer=lambda **_: response).predict(JointRobot().reset(SPEC), "lift", "ep")


def test_invalid_observation_and_unknown_model():
    obs = JointRobot().reset(SPEC)
    infer = Mock()
    with pytest.raises(VLAPolicyError, match="Missing right RGB"):
        VLAPolicyClient(infer=infer).predict(
            replace(obs, cameras={k: v for k, v in obs.cameras.items() if k != "cam_right_wrist"}), "lift", "ep"
        )
    with pytest.raises(VLAPolicyError, match="Unsupported model_type"):
        VLAPolicyClient(model_type="missing", infer=infer).predict(obs, "lift", "ep")
    infer.assert_not_called()


@pytest.mark.parametrize("track,success_at,limit,max_steps,joint,expected,steps,calls", [
    (True, 1, 1, 1, 0.03, "env_done", 1, 1),
    (True, None, 3, 10, 0.03, "env_done", 3, 2),
    (True, None, 20, 5, 0.03, "chunk_budget", 5, 3),
    (False, None, 20, 10, 0.03, "no_progress", 6, 3),
    (False, None, 20, 10, 0.2, "contact_stall", 3, 2),
    (True, None, 0, 5, 0.03, "env_done", 0, 0),
])
def test_executor_outcomes(track, success_at, limit, max_steps, joint, expected, steps, calls):
    robot = JointRobot(track=track, success_at=success_at, limit=limit)
    obs = robot.reset(SPEC)
    infer = Mock(return_value={"actions": chunk(joint)})
    executor = VLASkillExecutor(robot, replan_every=2)
    result, final = executor.run(VLAPolicyClient(infer=infer), obs, "lift", max_steps, episode_id="ep")
    assert (result.outcome, result.executed_steps, result.rpc_calls) == (expected, steps, calls)
    assert final.steps == steps and result.steps_left == limit - steps
    assert result.task_success is (success_at is not None)
    assert [call.kwargs["episode_step"] for call in infer.call_args_list] == list(range(0, 2 * calls, 2))
    assert result.gripper_state["left"] == (0.5 if track and steps else 1.0)
    assert result.eef_displacement_mm["left"] == pytest.approx(joint * 1000 if track and steps else 0)
    assert result.message


def test_progress_uses_gripper_motion_and_resets_on_progress():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    monitor = Sys1Monitor(robot.arm_step_rad, still_chunks=2)
    still = action_to_step(chunk(joint=0, gripper=1)[0])
    grip = action_to_step(chunk(joint=0, gripper=0)[0])
    for command, expected in [(still, None), (grip, None), (grip, None), (grip, "no_progress")]:
        monitor.begin_chunk(obs)
        obs = robot.step_joints(command)
        assert monitor.after_step(obs, command) is None
        assert monitor.end_chunk() == expected


def test_policy_error_after_partial_execution_preserves_latest_observation():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    infer = Mock(side_effect=[{"actions": chunk()}, TimeoutError("timed out")])
    result, final = VLASkillExecutor(robot, replan_every=2).run(
        VLAPolicyClient(infer=infer), obs, "lift", 10, episode_id="ep"
    )
    assert (result.outcome, result.executed_steps, result.rpc_calls, final.steps) == ("policy_error", 2, 2, 2)
    assert "timed out" in result.message
    assert final.cameras["cam_head"].rgb[0, 0, 0] == 2


def test_planner_vla_then_move_eef_fallback_with_fresh_frames(tmp_path):
    infer = Mock(side_effect=[{"actions": chunk()}, TimeoutError("timed out")])
    llm = ScriptedLLM([
        {"tool_calls": [call("vla_act", instruction="approach the bowl", max_steps=1, policy="learned")]},
        {"tool_calls": [call("vla_act", instruction="grasp the bowl", policy="learned")]},
        {"tool_calls": [call("move_eef", targets={"left_z": 0.78, "left_gripper": 0}, note="fallback")]},
    ])
    robot = JointRobot()
    result = ToolCallPlanner(
        llm, max_turns=2, vla_policies={"learned": VLAPolicyClient(infer=infer)}
    ).run(robot, SPEC, Recorder(tmp_path))
    assert (result.end_reason, result.steps, result.extra["mode"]) == ("success", 11, "hier")
    assert len(robot.moves) == 1
    for turn, outcome in [(1, "chunk_budget"), (2, "policy_error")]:
        reply, frames = llm.sent[turn][-2:]
        assert json.loads(reply["content"])["outcome"] == outcome
        assert outcome in frames["content"][0]["text"]
        assert any(part["type"] == "image" for part in frames["content"][1:])
    initial_images = [p for p in llm.sent[0][1]["content"] if p["type"] == "image"]
    updated_images = [p for p in llm.sent[1][-1]["content"] if p["type"] == "image"]
    assert len(initial_images) == len(updated_images) == 3
    assert [part["image"][0, 0, 0] for part in initial_images] == [0, 1, 2]
    assert [part["image"][0, 0, 0] for part in updated_images] == [1, 2, 3]
    assert infer.call_args_list[0].kwargs["episode_id"] == infer.call_args_list[1].kwargs["episode_id"]


def test_knowledge_guides_bounded_sys1_with_live_feedback(tmp_path):
    knowledge_id = "a" * 64
    procedure = dict(
        id=knowledge_id, topic="grasp", code="api.state()", why="Observe the grip", name="Lift a bowl", trigger="Gripper above the bowl",
        steps="Close and check the lift.", failure_recovery="Re-observe the target.", limits="Clear the rim.",
    )
    library = Mock()
    library.retrieve.return_value = [procedure]
    infer = Mock(return_value={"actions": chunk()})
    llm = ScriptedLLM([
        {"tool_calls": [call("vla_act", knowledge_id="unknown", max_steps=1)]},
        {"tool_calls": [call("vla_act", knowledge_id=knowledge_id, max_steps=201)]},
        {"tool_calls": [call("vla_act", knowledge_id=knowledge_id, instruction="lift the bowl", max_steps=1)]},
        {"tool_calls": [call("vla_act", knowledge_id=knowledge_id, max_steps=1)]},
    ])
    result = ToolCallPlanner(
        llm, max_turns=2, vla_policies=VLAPolicyClient(infer=infer), knowledge_library=library,
    ).run(JointRobot(), SPEC, Recorder(tmp_path))
    assert knowledge_id in llm.sent[0][0]["content"]
    assert library.retrieve.call_args.args[1:] == ("stack_bowls", [0], 3)
    assert result.steps == 2 and infer.call_count == 2
    assert result.extra["knowledge_retrieved"] == result.extra["knowledge_used"] == [knowledge_id]
    assert "error" in json.loads(llm.sent[1][-1]["content"])
    assert "error" in json.loads(llm.sent[2][-1]["content"])
    assert json.loads(llm.sent[3][-2]["content"])["knowledge_id"] == knowledge_id
    assert any(part["type"] == "image" for part in llm.sent[3][-1]["content"])
    assert "lift the bowl" in infer.call_args_list[0].kwargs["instructions"][0]
    assert infer.call_args_list[1].kwargs["episode_step"] == 1


def test_named_policies_and_inherited_give_up():
    robot = JointRobot()
    first = Mock(return_value={"actions": chunk()})
    second = Mock(return_value={"actions": chunk()})
    tools = HierBimanualToolset(
        robot, robot.reset(SPEC),
        vla_policies={"first": VLAPolicyClient(infer=first), "second": VLAPolicyClient(infer=second)},
    )
    assert tools.vla_act("lift", 1, "missing").data["outcome"] == "policy_error"
    assert tools.vla_act("lift", 1).data["policy"] == "first"
    assert tools.vla_act("lower", 1, "second").data["policy"] == "second"
    first.assert_called_once()
    second.assert_called_once()
    assert {tool.name for tool in tools.tools()} == {"move_eef", "give_up", "vla_act"}
    tools.give_up("unrecoverable")
    assert tools.finished is None
    tools.give_up("unrecoverable")
    assert tools.finished is not None


def test_robodojo_native_step_preserves_gripper_goals_and_terminal_state():
    env = SimpleNamespace(take_action_cnt=[0], step_lim=3, end_flag=[False], success=[False])
    env.get_obs = lambda: {}
    command = action_to_step(chunk()[0])

    def take_action(action):
        assert action == command
        env.take_action_cnt[0] += 1
        env.end_flag[0] = True

    env.take_action = Mock(side_effect=take_action)
    robot = RoboDojoTaskEnvAdapter(env)
    robot.reset(SPEC)
    obs = robot.step_joints(command)
    assert obs.done and not obs.success and obs.steps == 1 and obs.remaining_steps == 2
    assert robot._gripper_goals == {"left": 0.5, "right": 0.5}
    assert robot.step_joints(command).steps == 1
    env.take_action.assert_called_once()


def test_cli_hier_options(monkeypatch, tmp_path):
    def capture(argv):
        args = run.build_parser().parse_args(argv)
        assert (args.mode, args.embodiment, args.vla_endpoint, args.vla_type, args.replan_every) == (
            "hier", "robodojo", "ws://localhost:1234", "fastwam", 5
        )
        raise SystemExit(0)

    monkeypatch.setattr(run, "main", capture)
    with pytest.raises(SystemExit) as stop:
        benchmark_robodojo.main([
            "run", "--out", str(tmp_path), "--mode", "hier", "--vla-endpoint", "ws://localhost:1234",
            "--vla-type", "fastwam", "--replan-every", "5",
        ])
    assert stop.value.code == 0


def test_mock_server_rpc_round_trip():
    pytest.importorskip("websockets.sync.client")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    server = subprocess.Popen([
        sys.executable, "-m", "loongforge.embodied.eval.servers.mock_server",
        "--port", str(port), "--health-port", "0", "--action-dim", "14",
    ])
    client = VLAPolicyClient(f"ws://127.0.0.1:{port}", timeout=5)
    try:
        actions = client.predict(JointRobot().reset(SPEC), "lift", "mock")
        assert actions.shape == (1, 14)
        assert len(action_to_step(actions[0])["left_arm_joint_state"]) == 6
    finally:
        client.close()
        server.terminate()
        server.wait(timeout=5)


def test_vla_act_passthrough_verbatim_instruction_and_chunk_budget_guidance():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    captured = []

    def infer(**payload):
        captured.append(payload)
        return {"actions": chunk()}

    tools = HierBimanualToolset(robot, obs, vla_policies={"pi05": VLAPolicyClient(infer=infer)})
    res = tools.vla_act(max_steps=1)
    assert res.data["outcome"] == "chunk_budget"
    assert res.data["instruction"] == obs.instruction
    assert "call vla_act again to continue" in (tools._pending_arrival_text or "")
    res_ws = tools.vla_act(instruction="   ", max_steps=1)
    assert res_ws.data["instruction"] == obs.instruction
    assert len(captured) == 2

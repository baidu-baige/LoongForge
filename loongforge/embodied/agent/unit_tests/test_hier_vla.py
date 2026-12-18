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
    (False, None, 20, 18, 0.03, "no_progress", 14, 7),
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


@pytest.mark.parametrize("motion", ["move_eef", "vla_act"])
def test_hier_locate_then_motion_preserves_budget_frames_and_raw_sys1_rgb(tmp_path, motion):
    from loongforge.embodied.agent.embodiments.robodojo import cameras as rd_cameras
    from loongforge.embodied.agent.unit_tests.test_rsi import FakeSegmenter

    robot = JointRobot(success_at=1)
    robot.table_z = rd_cameras.TABLE_Z
    robot.camera_model = rd_cameras.camera_model
    segmenter = FakeSegmenter()
    infer = Mock(return_value={"actions": chunk()})

    class LocateThenMoveLLM(ScriptedLLM):
        def chat(self, messages, tools=None):
            if not self.sent:
                schema = {t["function"]["name"]: t["function"] for t in tools}
                assert {"locate", "move_eef", "vla_act"} <= schema.keys()
                assert schema["locate"]["parameters"]["required"] == ["text"]
                self.replies.append({"tool_calls": [call("locate", text="red block", object_height_m=0)]})
            else:
                # Read-only locate adds only its assistant call and tool reply, not new camera frames.
                assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
                assert robot.steps == 0 and robot.moves == []
                result = json.loads(messages[-1]["content"])
                assert result["mode"] == "table_plane_rgb"
                center = result["found"][0]["center"]
                if motion == "move_eef":
                    self.replies.append({"tool_calls": [call(
                        "move_eef", targets={**dict(zip(("left_x", "left_y", "left_z"), center)), "left_gripper": 0},
                        note="grasp the measured red target",
                    )]})
                else:
                    self.replies.append({"tool_calls": [call(
                        "vla_act", instruction=f"Pick the red block at world coordinates {center}", max_steps=1,
                    )]})
            return super().chat(messages, tools)

    llm = LocateThenMoveLLM([])
    recorder = Recorder(tmp_path)
    result = ToolCallPlanner(
        llm, max_turns=1, vla_policies=VLAPolicyClient(infer=infer), segmenter=segmenter,
    ).run(robot, SPEC, recorder)
    # With one motion turn allowed, locate must leave that whole turn available.
    assert result.success and result.end_reason == "success" and result.llm_turns == 2
    assert result.steps == (10 if motion == "move_eef" else 1)
    assert result.extra["mode"] == "hier" and result.extra["tool_calls"] == 2
    transcript = [json.loads(line) for line in (tmp_path / "transcript.jsonl").read_text().splitlines()]
    assert [entry["role"] for entry in transcript[:4]] == ["system", "user", "assistant", "tool"]
    trace = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [entry["tool"] for entry in trace] == ["locate", motion]
    initial_images = [p["image"] for p in llm.sent[0][1]["content"] if p["type"] == "image"]
    if motion == "vla_act":
        infer.assert_called_once()
        for actual, expected in zip(infer.call_args.kwargs["images"], initial_images):
            np.testing.assert_array_equal(actual, expected)
        assert [image[0, 0, 0] for image in infer.call_args.kwargs["images"]] == [0, 1, 2]
    else:
        infer.assert_not_called()
        measured = json.loads(llm.sent[1][-1]["content"])["found"][0]["center"]
        np.testing.assert_allclose(robot.moves[0]["left"].pos, measured)


def test_hier_locate_cache_invalidates_after_vla_and_prompt_has_routing_rules():
    from loongforge.embodied.agent.embodiments.robodojo import cameras as rd_cameras

    robot = JointRobot()
    robot.table_z = rd_cameras.TABLE_Z
    robot.camera_model = rd_cameras.camera_model
    obs = robot.reset(SPEC)
    policy = VLAPolicyClient(infer=Mock(return_value={"actions": chunk()}))
    plain = HierBimanualToolset(robot, obs, vla_policies=policy)
    segmenter = Mock()
    segmenter.segment.return_value = []
    tools = HierBimanualToolset(robot, obs, vla_policies=policy, segmenter=segmenter)
    plain_delegation = plain.system_prompt().split("## HIERARCHICAL VLA DELEGATION", 1)[1]
    delegation = tools.system_prompt().split("## HIERARCHICAL VLA DELEGATION", 1)[1]
    assert "locate" not in plain_delegation and delegation.startswith(plain_delegation)
    for text in (
        "`locate` is ONLY for `move_eef`, never for `vla_act` or scene inspection",
        "Never call `locate` before or between `vla_act` chunks",
        "never call `locate` just to check whether objects are present",
        "keep calling `vla_act` without `locate`", "Only call `locate` once you have decided",
        "language, memory, or math target selection", "recovery after `vla_act` stalls",
        "short 1-3 word noun", "retry at most once", "never chain 3+ `locate` calls in a row",
    ):
        assert text in delegation
    tools.locate("red block")
    tools.locate("red block")
    assert segmenter.segment.call_count == 1
    assert tools.vla_act(max_steps=1).data["executed_steps"] == 1
    assert tools.obs is not obs
    tools.locate("red block")
    assert segmenter.segment.call_count == 2
    assert segmenter.segment.call_args.args[0] is tools.obs.cameras["cam_head"].rgb


def test_custom_toolset_factory_without_segmenter_parameter_still_works(tmp_path):
    from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset

    def factory(embodiment, obs, *, enable_depth, task_name):
        return BimanualPoseToolset(embodiment, obs, enable_depth=enable_depth, task_name=task_name)

    llm = ScriptedLLM([{"tool_calls": [call("move_eef", targets={"left_z": 0.78, "left_gripper": 0}, note="grasp")]}])
    result = ToolCallPlanner(llm, toolset_factory=factory).run(JointRobot(), SPEC, Recorder(tmp_path))
    assert result.success


@pytest.mark.parametrize("mode", ["pose", "hier"])
@pytest.mark.parametrize("endpoint", [None, "http://localhost:8791"])
def test_benchmark_forwards_optional_sam3_endpoint(monkeypatch, tmp_path, mode, endpoint):
    captured = []
    monkeypatch.setattr(run, "main", lambda argv: captured.append(run.build_parser().parse_args(argv)))
    argv = ["run", "--out", str(tmp_path), "--mode", mode,
            "--vla-endpoint", "ws://localhost:1234", "--vla-type", "fastwam", "--replan-every", "5"]
    if endpoint:
        argv += ["--sam3-endpoint", endpoint]
    assert benchmark_robodojo.main(argv) == 0
    args, = captured
    assert args.sam3_endpoint == endpoint and args.mode == mode
    if mode == "hier":
        assert (args.vla_endpoint, args.vla_type, args.replan_every) == ("ws://localhost:1234", "fastwam", 5)


@pytest.mark.parametrize("mode", ["pose", "hier"])
def test_run_sam3_health_failure_precedes_simulator_startup(monkeypatch, tmp_path, mode):
    segmenter = Mock(endpoint="http://localhost:8791")
    segmenter.healthy.return_value = False
    constructor = Mock(return_value=segmenter)
    build = Mock()
    monkeypatch.setattr(run, "SegmenterClient", constructor)
    monkeypatch.setattr(run, "build_embodiment", build)
    with pytest.raises(SystemExit, match="error: SAM3 service unreachable at http://localhost:8791"):
        run.main(["--out", str(tmp_path / "run"), "--mode", mode, "--embodiment", "robodojo",
                  "--vla-endpoint", "ws://localhost:1234", "--sam3-endpoint", "http://localhost:8791"])
    constructor.assert_called_once_with("http://localhost:8791")
    segmenter.healthy.assert_called_once_with()
    build.assert_not_called()
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("mode", ["pose", "hier", "program", "pose_delta"])
@pytest.mark.parametrize("endpoint", [None, "http://localhost:8791"])
def test_run_sam3_configuration_reaches_planner(monkeypatch, tmp_path, mode, endpoint):
    from loongforge.embodied.agent.core.types import EpisodeResult
    from loongforge.embodied.agent.planners import program
    from loongforge.embodied.agent import vla

    segmenter = Mock()
    segmenter.healthy.return_value = True
    constructor = Mock(return_value=segmenter)
    planner = Mock()
    planner.return_value.run.return_value = EpisodeResult(SPEC, True, "success", 1, 1)
    robot = Mock()
    policy = Mock()
    monkeypatch.setattr(run, "SegmenterClient", constructor)
    monkeypatch.setattr(run, "build_embodiment", Mock(return_value=robot))
    monkeypatch.setattr(run, "resolve_specs", lambda args: [SPEC])
    monkeypatch.setattr(run, "LLMClient", Mock())
    monkeypatch.setattr(vla, "VLAPolicyClient", Mock(return_value=policy))
    if mode == "program":
        monkeypatch.setattr(program, "ProgramPlanner", planner)
    else:
        monkeypatch.setitem(run.PLANNERS, mode, planner)
    argv = ["--out", str(tmp_path), "--mode", mode, "--embodiment", "robodojo", "--model", "fake-model",
            "--vla-endpoint", "ws://localhost:1234", "--program", "unused.py"]
    if endpoint:
        argv += ["--sam3-endpoint", endpoint]
    run.main(argv)
    configured = endpoint is not None and mode in ("pose", "hier", "program")
    if configured:
        constructor.assert_called_once_with(endpoint)
        assert planner.call_args.kwargs["segmenter"] is segmenter
    else:
        constructor.assert_not_called()
        assert planner.call_args.kwargs.get("segmenter") is None
    assert segmenter.healthy.call_count == int(configured and mode in ("pose", "hier"))
    if mode == "hier":
        assert planner.call_args.kwargs["vla_policies"] is policy
        factory = planner.call_args.kwargs["toolset_factory"]
        toolset = factory(JointRobot(), JointRobot().reset(SPEC), vla_policies=policy, segmenter=segmenter)
        assert toolset.segmenter is segmenter
        policy.close.assert_called_once()
    robot.close.assert_called_once()


def test_hier_prompt_guides_skipping_vla_and_ik_recovery():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    policy = VLAPolicyClient(infer=Mock(return_value={"actions": chunk()}))
    tools = HierBimanualToolset(robot, obs, vla_policies=policy)
    prompt = tools.system_prompt()
    assert "skip `vla_act` and start directly with `move_eef`" in prompt
    assert "do not chain repeated large `vla_act` chunks" in prompt
    assert "`partial_arrival` or `refused`" in prompt


def test_monitor_allows_slow_steady_motion_but_catches_micro_jitter_stall():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    mon_steady = Sys1Monitor(robot.arm_step_rad, still_chunks=5, warmup_chunks=2, joint_motion_rad=0.025)
    for i in range(1, 9):
        mon_steady.begin_chunk(obs)
        cmd = action_to_step(chunk(joint=0.01 * i, gripper=1)[0])
        obs = robot.step_joints(cmd)
        assert mon_steady.after_step(obs, cmd) is None
        assert mon_steady.end_chunk(obs) is None

    obs = robot.reset(SPEC)
    mon_jitter = Sys1Monitor(robot.arm_step_rad, still_chunks=5, warmup_chunks=2, joint_motion_rad=0.025)
    outcomes = []
    for i in range(7):
        mon_jitter.begin_chunk(obs)
        jitter = 0.008 if i % 2 == 0 else -0.008
        cmd = action_to_step(chunk(joint=jitter, gripper=1)[0])
        obs = robot.step_joints(cmd)
        assert mon_jitter.after_step(obs, cmd) is None
        outcomes.append(mon_jitter.end_chunk(obs))
    assert outcomes[:-1] == [None] * 6
    assert outcomes[-1] == "no_progress"


def test_monitor_pixel_diff_gate_vetoes_no_progress_when_scene_changes():
    robot = JointRobot(track=False)
    obs = robot.reset(SPEC)
    mon = Sys1Monitor(
        robot.arm_step_rad, still_chunks=3, warmup_chunks=1, joint_motion_rad=0.025, pixel_diff_threshold=3.0
    )
    still_cmd = action_to_step(chunk(joint=0, gripper=1)[0])
    for step_idx in range(4):
        mon.begin_chunk(obs)
        obs = robot.step_joints(still_cmd)
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        r0 = (step_idx * 6) % 20
        img[r0 : r0 + 10, r0 : r0 + 10] = 220
        obs = replace(obs, cameras={**obs.cameras, "cam_head": CameraFrame(img)})
        assert mon.after_step(obs, still_cmd) is None
        assert mon.end_chunk(obs) is None


def test_hier_empty_locate_guard_and_relative_delta_move_eef():
    robot = JointRobot()
    obs = robot.reset(SPEC)
    # Attach depth to cam_head so locate works cleanly without external camera_model.
    depth = np.full((32, 32), 1.0, dtype=np.float32)
    cam = obs.cameras["cam_head"]
    obs = replace(obs, cameras={**obs.cameras, "cam_head": CameraFrame(cam.rgb, depth=depth)})
    policy = VLAPolicyClient(infer=Mock(return_value={"actions": chunk()}))
    segmenter = Mock()
    segmenter.segment.return_value = []
    tools = HierBimanualToolset(robot, obs, vla_policies=policy, segmenter=segmenter)

    r1 = tools.locate(text="missing a").data
    r2 = tools.locate(text="missing b").data
    r3 = tools.locate(text="missing c").data
    assert r1["found"] == []
    assert r2["found"] == []
    assert r3["error"] == "locate_empty_limit_reached"

    # Relative delta move_eef advances obs.steps and resets the empty-locate streak.
    z_before = float(tools.obs.arms["left"].eef_pos[2])
    move_res = tools.move_eef(targets={"left_dz": 0.05}).data
    assert move_res["outcome"] == "reached"
    assert float(tools.obs.arms["left"].eef_pos[2]) == pytest.approx(z_before + 0.05, abs=1e-4)

    cam2 = tools.obs.cameras["cam_head"]
    tools.obs = replace(tools.obs, cameras={**tools.obs.cameras, "cam_head": CameraFrame(cam2.rgb, depth=depth)})
    r4 = tools.locate(text="missing d").data
    assert r4["found"] == [] and "error" not in r4


def test_monitor_slow_monotonic_gripper_vs_jitter_and_stillness():
    """Regression: slow unidirectional gripper closing continues, while jitter and stillness stop."""
    # (a) Slow continuous closing: 10 steps/chunk, -0.0004/step (-0.004/chunk => 0.020 over 5 chunks < 0.025).
    robot = JointRobot(limit=200)
    obs = robot.reset(SPEC)
    monitor = Sys1Monitor(robot.arm_step_rad)
    g = 1.0
    for _chunk in range(10):
        monitor.begin_chunk(obs)
        for _step in range(10):
            g -= 0.0004
            cmd = action_to_step(chunk(joint=0.0, gripper=g)[0])
            obs = robot.step_joints(cmd)
            assert monitor.after_step(obs, cmd) is None
        assert monitor.end_chunk() is None
    assert obs.arms["left"].gripper_open == pytest.approx(0.96, abs=1e-4)

    # (b) Back-and-forth jitter below peak-to-peak threshold: low directional consistency => no_progress at chunk 7.
    robot_jit = JointRobot(limit=200)
    obs_jit = robot_jit.reset(SPEC)
    mon_jit = Sys1Monitor(robot_jit.arm_step_rad)
    outcomes_jit = []
    for c_idx in range(7):
        mon_jit.begin_chunk(obs_jit)
        target_g = 0.508 if c_idx % 2 == 0 else 0.492
        cmd = action_to_step(chunk(joint=0.0, gripper=target_g)[0])
        for _step in range(10):
            obs_jit = robot_jit.step_joints(cmd)
            assert mon_jit.after_step(obs_jit, cmd) is None
        outcomes_jit.append(mon_jit.end_chunk())
    assert outcomes_jit[:6] == [None] * 6
    assert outcomes_jit[6] == "no_progress"

    # (c) Completely still gripper & joints => no_progress at chunk 7.
    robot_still = JointRobot(limit=200)
    obs_still = robot_still.reset(SPEC)
    mon_still = Sys1Monitor(robot_still.arm_step_rad)
    outcomes_still = []
    still_cmd = action_to_step(chunk(joint=0.0, gripper=1.0)[0])
    for _chunk in range(7):
        mon_still.begin_chunk(obs_still)
        for _step in range(10):
            obs_still = robot_still.step_joints(still_cmd)
            assert mon_still.after_step(obs_still, still_cmd) is None
        outcomes_still.append(mon_still.end_chunk())
    assert outcomes_still[:6] == [None] * 6
    assert outcomes_still[6] == "no_progress"

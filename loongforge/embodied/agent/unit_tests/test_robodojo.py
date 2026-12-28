# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Lean tests for RoboDojo pose math, bimanual toolset, XPolicyLab bridge and leaderboard CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import Mock

import numpy as np
import pytest

from loongforge.embodied.agent import benchmark_robodojo
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import ArmState, ArmTarget, CameraFrame, EpisodeSpec, MoveResult, Obs
from loongforge.embodied.agent.embodiments.robodojo import pose as rd_pose
from loongforge.embodied.agent.embodiments.robodojo.controller import RoboDojoController, _resample_path
from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoEmbodiment
from loongforge.embodied.agent.embodiments.robodojo.leaderboard import aggregate_run, build_comparison_report, load_episodes
from loongforge.embodied.agent.embodiments.robodojo.xpolicylab import eval_one_episode, install_xpolicylab_policy
from loongforge.embodied.agent.planners.llm import parse_responses_reply, to_responses_input, to_responses_tools
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset
from loongforge.embodied.agent.unit_tests.fakes import CAM2WORLD, K, ScriptedLLM


class FakeBimanualEmbodiment:
    """Minimal dual-arm fake matching RoboDojo's interface."""

    name = "robodojo"
    arms = ("left", "right")
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    environment_notes = "Fake dual ARX X5."

    def __init__(self, *, enable_depth: bool = False) -> None:
        self.depth_enabled = enable_depth
        self.moves: List[Dict[str, ArmTarget]] = []

    def reset(self, spec: EpisodeSpec) -> Obs:
        self.poses = {
            "left": np.array([-0.20, 0.0, 0.90]),
            "right": np.array([0.20, 0.0, 0.90]),
        }
        self.quats = {
            "left": np.array(rd_pose.TOP_DOWN_QUAT_XYZW, dtype=np.float64),
            "right": np.array(rd_pose.TOP_DOWN_QUAT_XYZW, dtype=np.float64),
        }
        self.grippers = {"left": 1.0, "right": 1.0}
        self.steps = 0
        self.step_limit = 200
        self.success = False
        self.score = 0.0
        return self.observe(depth=self.depth_enabled)

    def observe(self, *, depth: bool = False) -> Obs:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        frame = (
            CameraFrame(rgb, np.ones((32, 32), dtype=np.float32), K, CAM2WORLD)
            if (depth and self.depth_enabled)
            else CameraFrame(rgb)
        )
        arms = {
            arm: ArmState(
                eef_pos=self.poses[arm].copy(),
                eef_quat=self.quats[arm].copy(),
                gripper_gap=self.grippers[arm],
                gripper_open=self.grippers[arm],
                joint_pos=np.zeros(6, dtype=np.float64),
            )
            for arm in self.arms
        }
        return Obs(
            instruction="stack the bowls",
            detailed_instruction="Detailed: pick the red bowl and stack it on the blue bowl.",
            cameras={c: frame for c in self.cameras},
            eef_pos=arms["left"].eef_pos,
            eef_quat=arms["left"].eef_quat,
            gripper_gap=arms["left"].gripper_gap,
            success=self.success,
            score=self.score,
            steps=self.steps,
            step_limit=self.step_limit,
            arms=arms,
        )

    def move_arms(self, targets: Dict[str, ArmTarget], max_steps=None) -> MoveResult:
        del max_steps
        self.moves.append(targets)
        for arm, tgt in targets.items():
            if tgt.pos is not None:
                self.poses[arm] = np.array(tgt.pos, dtype=np.float64)
            if tgt.quat is not None:
                self.quats[arm] = np.array(tgt.quat, dtype=np.float64)
            if tgt.gripper is not None:
                self.grippers[arm] = float(tgt.gripper)
        self.steps += 10
        if self.poses["left"][2] <= 0.80 and self.grippers["left"] == 0.0:
            self.success = True
            self.score = 1.0
            return MoveResult("success", 10)
        return MoveResult("reached", 10)

    def base_pose(self):
        return np.array([0.0, -0.45, 0.765]), np.eye(3)

    def close(self) -> None:
        pass


def test_robodojo_pose_roundtrip_and_grasp_offset() -> None:
    q = rd_pose.angles_to_quat_xyzw(0.0, 0.0, 0.0)
    assert np.allclose(rd_pose.tool_axis_from_xyzw(q), [0.0, 0.0, -1.0], atol=1e-6)
    assert np.allclose(rd_pose.quat_xyzw_to_angles(q), [0.0, 0.0, 0.0], atol=1e-6)
    for angles in [(15.0, -20.0, 45.0), (-30.0, 10.0, -120.0)]:
        q_a = rd_pose.angles_to_quat_xyzw(*angles)
        assert np.allclose(rd_pose.quat_xyzw_to_angles(q_a), angles, atol=1e-5)
        flange = np.array([0.1, 0.2, 1.0])
        grasp = rd_pose.flange_to_grasp_xyzw(flange, q_a)
        assert np.allclose(rd_pose.grasp_to_flange_xyzw(grasp, q_a), flange, atol=1e-9)


def call(name: str, **kwargs: Any) -> Dict[str, Any]:
    return {"id": f"c_{name}", "name": name, "arguments": json.dumps(kwargs)}


def test_bimanual_planner_rgb_only_and_optional_depth(tmp_path) -> None:
    llm = ScriptedLLM(
        [
            {"tool_calls": [call("move_eef", targets={"left_z": 0.78, "left_gripper": 0.0}, note="grasp")]},
        ]
    )
    robot = FakeBimanualEmbodiment(enable_depth=False)
    res = ToolCallPlanner(llm).run(robot, EpisodeSpec("robodojo", "stack_bowls", 0), Recorder(tmp_path / "rgb"))
    assert (res.success, res.score, res.end_reason) == (True, 1.0, "success")
    sys_prompt = llm.sent[0][0]["content"]
    assert "Detailed: pick the red bowl" in sys_prompt
    assert "## TASK RECIPE" in sys_prompt and "Stack Bowls" in sys_prompt

    # With depth=True, pixel_to_world is exposed and works.
    llm_d = ScriptedLLM(
        [
            {"tool_calls": [call("pixel_to_world", camera="cam_head", pixels=[[16, 16]])]},
            {"tool_calls": [call("give_up", reason="unrecoverable", hindsight="test")]},
            {"tool_calls": [call("give_up", reason="unrecoverable", hindsight="test")]},
        ]
    )
    res_d = ToolCallPlanner(llm_d).run(
        FakeBimanualEmbodiment(enable_depth=True), EpisodeSpec("robodojo", "stack_bowls", 0), Recorder(tmp_path / "d")
    )
    assert res_d.end_reason == "finish"
    assert "points" in json.loads(llm_d.sent[1][-1]["content"])
    assert "left_x=" in llm_d.sent[0][1]["content"][0]["text"]

    # Parallel disjoint move_eef calls merge into one synchronized bimanual motion.
    llm_par = ScriptedLLM(
        [
            {
                "tool_calls": [
                    call("move_eef", targets={"left_z": 0.78, "left_gripper": 0.0}, note="left grasp"),
                    call("move_eef", targets={"right_z": 0.85}, note="right steady"),
                ]
            },
        ]
    )
    robot_par = FakeBimanualEmbodiment(enable_depth=False)
    res_par = ToolCallPlanner(llm_par).run(robot_par, EpisodeSpec("robodojo", "stack_bowls", 0), Recorder(tmp_path / "par"))
    assert res_par.success and len(robot_par.moves) == 1 and set(robot_par.moves[0]) == {"left", "right"}


@pytest.mark.parametrize("endless_refusals", [False, True])
def test_bimanual_planner_refused_moves(tmp_path, monkeypatch, endless_refusals) -> None:
    robot = FakeBimanualEmbodiment()
    move_arms = robot.move_arms
    attempts = 0

    def refuse_moves(targets, max_steps=None):
        nonlocal attempts
        attempts += 1
        if endless_refusals or attempts <= 2:
            return MoveResult("refused", 0)
        return move_arms(targets, max_steps)

    monkeypatch.setattr(robot, "move_arms", refuse_moves)
    approach = {"tool_calls": [call("move_eef", targets={"left_z": 0.85}, note="approach")]}
    grasp = {"tool_calls": [call("move_eef", targets={"left_z": 0.78, "left_gripper": 0.0}, note="grasp")]}
    llm = ScriptedLLM([approach, approach, approach, grasp, approach])
    spec = EpisodeSpec("robodojo", "stack_bowls", 0)
    result = ToolCallPlanner(llm, max_turns=2).run(robot, spec, Recorder(tmp_path))

    assert attempts == result.llm_turns == 4
    assert json.loads(llm.sent[1][-1]["content"])["outcome"] == "refused"
    if endless_refusals:
        assert (result.success, result.end_reason, result.steps) == (False, "max_turns", 0)
    else:
        assert (result.success, result.end_reason, result.steps) == (True, "success", 20)


def test_bimanual_planner_stops_on_controller_budget(tmp_path, monkeypatch) -> None:
    robot = FakeBimanualEmbodiment()
    move_arms = robot.move_arms

    def end_episode(targets, max_steps=None):
        result = move_arms(targets, max_steps)
        return MoveResult("budget", result.executed)

    motion = call("move_eef", targets={"left_z": 0.85}, note="approach")
    give_up = call("give_up", reason="unrecoverable")
    llm = ScriptedLLM([{"tool_calls": [motion, give_up]}, {"tool_calls": [motion]}])
    monkeypatch.setattr(robot, "move_arms", end_episode)
    spec = EpisodeSpec("robodojo", "stack_bowls", 0)
    result = ToolCallPlanner(llm).run(robot, spec, Recorder(tmp_path))

    assert (result.success, result.end_reason, result.llm_turns, result.steps) == (False, "budget", 1, 10)
    assert robot.observe().remaining_steps == 190
    assert result.extra["tool_calls"] == 1


@pytest.mark.parametrize("move_between_calls", [False, True])
def test_bimanual_planner_give_up_requires_confirmation(tmp_path, move_between_calls) -> None:
    give_up = {"tool_calls": [call("give_up", reason="unrecoverable")]}
    replies = [give_up]
    if move_between_calls:
        replies.append({"tool_calls": [call("move_eef", targets={"left_z": 0.85}, note="recover")]})
    replies.append(give_up)
    llm = ScriptedLLM(replies)
    spec = EpisodeSpec("robodojo", "stack_bowls", 0)
    result = ToolCallPlanner(llm).run(FakeBimanualEmbodiment(), spec, Recorder(tmp_path))

    warning = json.loads(llm.sent[1][-1]["content"])
    assert warning["stopped"] is False
    assert warning["confirmation_required"] is True
    assert warning["remaining_steps"] == 200
    assert warning["task_success"] is False
    assert (result.end_reason, result.llm_turns, result.extra["summary"]) == ("finish", len(replies), "unrecoverable")


def test_responses_api_translation() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
    ]
    instr, items = to_responses_input(msgs)
    assert instr == "sys"
    assert [it.get("type", it.get("role")) for it in items] == ["user", "function_call", "function_call_output"]
    tools = to_responses_tools([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}])
    assert tools[0]["name"] == "f"
    fake_resp = SimpleNamespace(
        output=[SimpleNamespace(type="function_call", call_id="c2", name="move_eef", arguments='{"targets":{}}')],
        usage=SimpleNamespace(input_tokens=12, output_tokens=5),
    )
    reply, in_tok, out_tok = parse_responses_reply(fake_resp)
    assert reply["tool_calls"][0]["name"] == "move_eef" and (in_tok, out_tok) == (12, 5)


def test_xpolicylab_bridge_and_leaderboard_comparison(tmp_path) -> None:
    # Minimal mock RoboDojo TASK_ENV for eval_one_episode + scaffold check.
    class MockTaskEnv:
        task_name = "align_blocks"
        env_seeds = [0]
        step_lim = 100
        take_action_cnt = [0]
        end_flag = [False]
        success = [True]

        def get_obs(self):
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            return {
                "instruction": "align blocks",
                "extra_info": {"detailed_instruction": "align the blocks neatly"},
                "vision": {"cam_head": {"color": rgb}, "cam_left_wrist": {"color": rgb}, "cam_right_wrist": {"color": rgb}},
                "state": {
                    "left_ee_pose": [-0.2, 0.0, 1.0, 0.5, -0.5, 0.5, 0.5],
                    "right_ee_pose": [0.2, 0.0, 1.0, 0.5, -0.5, 0.5, 0.5],
                    "left_ee_joint_state": [1.0],
                    "right_ee_joint_state": [1.0],
                    "left_arm_joint_state": [0.0] * 6,
                    "right_arm_joint_state": [0.0] * 6,
                },
            }

    llm = ScriptedLLM([{"tool_calls": [call("give_up", reason="checked")]}] * 2)
    out_dir = tmp_path / "run_out"
    res = eval_one_episode(MockTaskEnv(), llm=llm, out_dir=out_dir)
    assert res.end_reason == "finish" and (out_dir / "results.jsonl").is_file()

    # Verify resample skips origin (t=0) and gripper latching preserves closed command.
    poly = np.array([[0.0] * 6, [1.0] * 6], dtype=np.float64)
    sampled = _resample_path(poly, 4)
    assert sampled.shape == (4, 6)
    assert np.allclose(sampled[0], 0.25) and np.allclose(sampled[-1], 1.0)

    recorded_actions: List[Dict[str, Any]] = []

    class _FakePlanner:
        def plan_path(self, cur_q, target_pose, real_robot_pose=None):
            del target_pose, real_robot_pose
            return {"status": "Success", "position": np.stack([cur_q, np.asarray(cur_q) + 0.05], axis=0)}

    class _FakeManager:
        planner = {"left_robot": _FakePlanner(), "right_robot": _FakePlanner()}

        def get_robot_by_arm_name(self, name):
            return SimpleNamespace(robot_name=name.replace("_arm", "_robot"), entity_origin_pose=[0, 0, 0, 1, 0, 0, 0])

        def get_real_endpose(self, robot, env_idx_list):
            return {env_idx_list[0]: [0.2, 0.0, 1.1001, *rd_pose.TOP_DOWN_QUAT_WXYZ]}

    class _LatchEnv:
        robot_manager = _FakeManager()
        end_flag = [False]
        success = [True]

        def take_action(self, action):
            recorded_actions.append(action)

    ctrl = RoboDojoController()
    poses = {
        "left": (np.array([-0.2, 0.0, 0.9]), np.array(rd_pose.TOP_DOWN_QUAT_XYZW)),
        "right": (np.array([0.2, 0.0, 0.9]), np.array(rd_pose.TOP_DOWN_QUAT_XYZW)),
    }
    joints = {"left": np.zeros(6), "right": np.zeros(6)}
    # Measured gripper is 0.45 (held open by object), latched goal is 0.0 (squeeze).
    res_move = ctrl.plan_and_execute(
        _LatchEnv(),
        {"right": ArmTarget(pos=np.array([0.2, 0.0, 0.95]))},
        poses,
        joints,
        {"left": 1.0, "right": 0.45},
        budget=50,
        held_grippers={"left": 1.0, "right": 0.0},
    )
    assert res_move.outcome == "reached" and recorded_actions
    assert all(a["right_ee_joint_state"] == [0.0] for a in recorded_actions)

    # Compare against leaderboard snapshot.
    samples = load_episodes(out_dir)
    report = build_comparison_report([aggregate_run("Ours (Test)", samples)], include_starred=True)
    assert "GPT-6 Astra" in report and "DeepSeek V4.1 Flash" in report and "align_blocks" in report

    # Verify XPolicyLab policy scaffold + benchmark_robodojo CLI.
    policy_dir = install_xpolicylab_policy(tmp_path / "XPolicyLab", policy_name="LoongForge_Agent")
    assert (policy_dir / "deploy.py").is_file() and (policy_dir / "deploy.yml").is_file()
    assert benchmark_robodojo.main(["leaderboard"]) == 0
    assert benchmark_robodojo.main(["compare", "--run", f"Test={out_dir}", "--include-starred"]) == 0


@pytest.mark.parametrize(
    ("direct_fails", "error_mm", "error_deg", "tracking_error", "outcome", "gripper_sent"),
    [
        pytest.param(True, 12.0, 8.0, 0.0, "partial_arrival", False, id="midpoint-small-error"),
        pytest.param(True, 0.0, 22.5, 0.0, "partial_arrival", False, id="midpoint-orientation-only"),
        pytest.param(False, 12.0, 8.0, 0.15, "partial_arrival", True, id="direct-contact"),
        pytest.param(False, 81.25, 17.5, 0.01, "reached", True, id="direct-tracked"),
    ],
)
def test_controller_cartesian_fallback_and_measured_arrival(
    direct_fails, error_mm, error_deg, tracking_error, outcome, gripper_sent
):
    orientation_only = direct_fails and error_mm == 0.0
    start_pos = np.array([0.0, 0.0, 1.0])
    start_quat = np.array(rd_pose.TOP_DOWN_QUAT_XYZW)
    target_pos = start_pos if orientation_only else np.array([0.1, 0.0, 1.0])
    yaw_deg = 45.0 if orientation_only else 90.0
    target_quat = rd_pose.angles_to_quat_xyzw(0.0, 0.0, yaw_deg)
    planned = []
    actions = []
    robot = SimpleNamespace(robot_name="left", entity_origin_pose=[0, 0, 0, 1, 0, 0, 0])

    def plan_path(current_joints, target_pose, real_robot_pose):
        planned.append(np.array(target_pose))
        if direct_fails and len(planned) == 1:
            return {"status": "Fail"}
        arm_q = current_joints[:6]
        return {"status": "Success", "position": [arm_q, arm_q + 0.05]}

    def get_joint(robot, env_idx_list):
        arm_q = np.zeros(6)
        if actions:
            arm_q = np.array(actions[-1]["left_arm_joint_state"])
            arm_q[-1] -= tracking_error
        return {env_idx_list[0]: np.append(arm_q, 1.0)}

    def get_real_endpose(robot, env_idx_list):
        assert len(actions) == 1
        assert actions[0]["left_ee_joint_state"] == [1.0]
        measured_pos = target_pos - np.array([error_mm / 1000, 0.0, 0.0])
        measured_quat = rd_pose.angles_to_quat_xyzw(0.0, 0.0, yaw_deg - error_deg)
        return {0: [*rd_pose.grasp_to_flange_xyzw(measured_pos, measured_quat), *rd_pose.xyzw_to_wxyz(measured_quat)]}

    manager = SimpleNamespace(
        planner={"left": SimpleNamespace(plan_path=plan_path)},
        get_robot_by_arm_name=lambda name: robot,
        get_real_endpose=get_real_endpose,
        get_joint=get_joint,
    )
    env = SimpleNamespace(robot_manager=manager, take_action=actions.append)
    result = RoboDojoController().plan_and_execute(
        env,
        {"left": ArmTarget(pos=target_pos, quat=target_quat, gripper=0.0)},
        {"left": (start_pos, start_quat)},
        {"left": np.zeros(6), "right": np.zeros(6)},
        {"left": 1.0, "right": 1.0},
        budget=50,
    )

    assert result.outcome == outcome
    assert result.executed == len(actions) > 0
    assert result.arrival_error["left"] == pytest.approx(
        {"pos_error_mm": error_mm, "ori_error_deg": error_deg, "joint_tracking_error_rad": tracking_error}
    )
    assert result.gripper_commands == ({"left": 0.0} if gripper_sent else {})
    assert actions[-1]["left_ee_joint_state"] == ([0.0] if gripper_sent else [1.0])
    message = result.message or ""
    assert ("gripper was held unchanged" in message) == direct_fails
    if not direct_fails and outcome == "partial_arrival":
        assert "stopped short of the planned joint target (possible physical contact" in message
        assert "0.150 rad" in message
    assert len(planned) == (2 if direct_fails else 1)
    if direct_fails:
        mid_quat = rd_pose.wxyz_to_xyzw(planned[1][3:])
        assert rd_pose.orientation_error_deg(start_quat, mid_quat) == pytest.approx(yaw_deg / 2)
        assert np.allclose(rd_pose.flange_to_grasp_xyzw(planned[1][:3], mid_quat), (start_pos + target_pos) / 2)
        assert "50% Cartesian fallback" in result.message


def test_move_eef_reports_commanded_and_measured_gripper_state(monkeypatch):
    robot = FakeBimanualEmbodiment()
    obs = robot.reset(EpisodeSpec("robodojo", "stack_bowls", 0))
    toolset = BimanualPoseToolset(robot, obs)

    def move_arms(targets, max_steps=None):
        command = targets["left"].gripper
        assert command == 0.0
        robot.grippers["left"] = 0.4567
        return MoveResult("reached", 1, gripper_commands={"left": command})

    monkeypatch.setattr(robot, "move_arms", move_arms)
    result = toolset.move_eef({"left_gripper": 0.0}, note="Grasp the object.")
    assert result.data["gripper_state"] == {"left": {"commanded": 0.0, "measured": 0.457}}
    assert "left gripper commanded 0.000, measured 0.457" in toolset.format_state_text(toolset.obs)


def test_standalone_reset_replays_layout_after_invalid_joint_telemetry(caplog):
    manager = Mock()
    robot = SimpleNamespace(robot_type="arm", arm_name="right_arm")
    articulation = Mock()
    articulation.data = SimpleNamespace(default_joint_pos=np.zeros((1, 6)), default_joint_vel=np.zeros((1, 6)))
    manager.robot_list = [robot]
    manager.robot_key = [articulation]
    manager.get_joint.side_effect = [{0: np.array([0.0, -10950.0, 0.0, 0.0, 0.0, 0.0])}, {0: np.zeros(6)}]

    class TaskEnv:
        def __init__(self, config, sim_app):
            self.num_envs = 1
            self.dt = 0.04
            self.env_seed_list = [1]
            self.robot_manager = manager
            self.scene_manager = Mock()
            self.reward_manager = Mock()
            self.parent_reset = Mock()
            self.sim_step = Mock()
            self.render = Mock()

        def reset(self, seed=None, options=None):
            self.parent_reset(seed=seed, options=options)

    env = RoboDojoEmbodiment._build_standalone_env(
        TaskEnv, SimpleNamespace(eval_cfg={"task_name": "match_and_pick_from_conveyor"}), None, Mock(), Mock(), Mock()
    )
    env.reset(seed=[1])

    assert env.parent_reset.call_count == 2
    env.parent_reset.assert_called_with(seed=[1], options=None)
    assert env.scene_manager.apply_saved_poses.call_count == 2
    assert manager.set_robot_init_state.call_count == 2
    assert articulation.write_joint_state_to_sim.call_count == 2
    articulation.write_joint_state_to_sim.assert_called_with(
        articulation.data.default_joint_pos, articulation.data.default_joint_vel
    )
    manager.set_origin_endpose.assert_called_once()
    env.reward_manager.init_state.assert_called_once()
    assert "reset attempt 1 has invalid arm joints" in caplog.text
    assert "-10950.0" in caplog.text


@pytest.mark.parametrize("enable_depth", [False, True])
def test_bimanual_without_segmenter_preserves_prompt_and_tools(enable_depth):
    from loongforge.embodied.agent.toolsets.bimanual_pose import SYSTEM_PROMPT

    robot = FakeBimanualEmbodiment(enable_depth=enable_depth)
    obs = robot.reset(EpisodeSpec("robodojo", "unknown_task", 0))
    tools = BimanualPoseToolset(robot, obs, enable_depth=enable_depth, task_name="unknown_task")
    note = (
        "To locate a visible surface point in 3D, pick [row, col] pixels in any camera frame "
        "and call `pixel_to_world`."
        if enable_depth else
        "Cartesian targets must be estimated from RGB camera images and proprioception; "
        "no depth or world-coordinate query is available."
    )
    expected = (
        SYSTEM_PROMPT.replace("{environment}", robot.environment_notes)
        .replace("{labels}", ", ".join(rd_pose.dimension_labels(robot.arms)))
        .replace("{bounds}", rd_pose.bounds_summary(robot.arms))
        .replace("{perception_note}", note)
        .replace("{instruction}", obs.detailed_instruction)
    )
    assert tools.system_prompt() == expected
    assert [t.name for t in tools.tools()] == (
        ["move_eef", "pixel_to_world", "give_up"] if enable_depth else ["move_eef", "give_up"]
    )
    assert "error" in tools.locate("red block").data


@pytest.fixture
def rgb_locate_tools():
    from dataclasses import replace

    from loongforge.embodied.agent.embodiments.robodojo import cameras as rd_cameras

    robot = FakeBimanualEmbodiment()
    robot.table_z = rd_cameras.TABLE_Z
    robot.camera_model = rd_cameras.camera_model
    robot.reset(EpisodeSpec("robodojo", "unknown_task", 0))
    # The left wrist is staged so that both cameras see the table and the stack's top.
    robot.poses["left"] = np.array([-0.15, 0.10, 1.10])
    obs = robot.observe()
    obs = replace(obs, cameras={
        name: CameraFrame(np.full((480, 640, 3), index, np.uint8))
        for index, name in enumerate(robot.cameras)
    })
    return BimanualPoseToolset(robot, obs, segmenter=Mock())


def test_locate_rgb_table_geometry_and_known_height(rgb_locate_tools):
    from loongforge.embodied.agent.core.segmenter import Instance
    from loongforge.embodied.agent.embodiments.robodojo.cameras import TABLE_Z
    from loongforge.embodied.agent.unit_tests.test_rsi import _cone_points, _render_mask

    tools = rgb_locate_tools
    model = tools.embodiment.camera_model("cam_head", tools.obs)
    mask = _render_mask(_cone_points((0.15, 0.02), 0.03, 0.03, 0.08), *model)
    tools.segmenter.segment.return_value = [Instance(0.91234, [], mask)]
    result = tools.locate("  red block  ").data
    assert set(result) == {"query", "mode", "camera", "found"}
    assert (result["query"], result["mode"], result["camera"]) == ("red block", "table_plane_rgb", "cam_head")
    found, = result["found"]
    assert set(found) == {"score", "center", "top_z", "size"} and found["score"] == 0.912
    np.testing.assert_allclose(found["center"], [0.15, 0.02, TABLE_Z + 0.04], atol=0.006)
    assert found["top_z"] == pytest.approx(TABLE_Z + 0.08, abs=0.01)
    np.testing.assert_allclose(found["size"], [0.06, 0.06, 0.08], atol=0.01)
    known = tools.locate("red block", object_height_m=0.08).data["found"][0]
    assert known["top_z"] == pytest.approx(TABLE_Z + 0.08)
    assert known["center"][2] == pytest.approx(TABLE_Z + 0.04)
    tools.segmenter.segment.assert_called_once()  # height changes geometry, not segmentation
    assert tools.segmenter.segment.call_args.args[0] is tools.obs.cameras["cam_head"].rgb
    assert tools.obs.steps == 0 and not tools.embodiment.moves
    exposed = {t.name: t for t in tools.tools()}
    assert not exposed["locate"].advances and "pixel_to_world" not in exposed
    prompt = tools.system_prompt()
    for text in (
        "When computing a direct `move_eef` target", "0 env steps", "1-3 word noun phrase",
        "`second_camera` only for stacked or elevated tabletop objects", "within ~0.30 m above the table",
        "never for an object held high in the air", "table-sized box (> 0.5 m)",
        "retry at most once with a simpler noun", "Re-measure after an object moves",
    ):
        assert text in prompt


def test_locate_two_cameras_recovers_stack_height(rgb_locate_tools):
    from loongforge.embodied.agent.core.segmenter import Instance
    from loongforge.embodied.agent.embodiments.robodojo.cameras import TABLE_Z
    from loongforge.embodied.agent.unit_tests.test_rsi import _cone_points, _render_mask

    tools = rgb_locate_tools
    points = _cone_points((0.0, 0.05), 0.03, 0.03, 0.12)
    masks = {
        name: _render_mask(points, *tools.embodiment.camera_model(name, tools.obs))
        for name in ("cam_head", "cam_left_wrist")
    }
    tools.segmenter.segment.side_effect = [
        [Instance(0.93456, [], masks["cam_head"])], [Instance(0.8, [], masks["cam_left_wrist"])],
    ]
    result = tools.locate("stacked block", second_camera="cam_left_wrist").data
    assert result["query"] == "stacked block" and result["mode"] == "two_view_rgb"
    assert result["cameras"] == ["cam_head", "cam_left_wrist"]
    found, = result["found"]
    assert set(found) == {"score", "center", "top_z", "size", "height", "gap_mm"}
    assert found["score"] == 0.935 and found["center"][2] > TABLE_Z
    np.testing.assert_allclose(found["center"], [0.0, 0.05, TABLE_Z + 0.06], atol=0.006)
    assert found["top_z"] == pytest.approx(TABLE_Z + 0.12, abs=0.008)
    assert found["height"] == pytest.approx(0.12, abs=0.008) and found["gap_mm"] < 3
    assert tools.segmenter.segment.call_count == 2
    assert tools.obs.steps == 0


def test_locate_depth_measures_metric_surface_and_skips_unusable_masks(rgb_locate_tools):
    from dataclasses import replace

    from loongforge.embodied.agent.core.segmenter import Instance

    tools = rgb_locate_tools
    rgb = np.zeros((64, 64, 3), np.uint8)
    transform = CAM2WORLD.copy()
    transform[:3, 3] = [0.1, 0.2, 1.765]
    depth = np.full((64, 64), 0.95)
    mask = np.zeros((64, 64), bool)
    mask[22:43, 22:43] = True
    depth[22, 22:25] = [0, np.nan, np.inf]
    frame = CameraFrame(rgb, depth, K, transform)
    tools.obs = replace(tools.obs, cameras={"cam_head": frame})
    tools.enable_depth = True
    tools.embodiment.table_z = None  # depth measurement does not require a table plane
    tools.segmenter.segment.return_value = [Instance(0.9, [], mask), Instance(0.8, [], np.zeros_like(mask))]
    result = tools.locate("red block", object_height_m=0.5).data
    assert result["mode"] == "depth" and len(result["found"]) == 1
    found = result["found"][0]
    np.testing.assert_allclose(found["center"], [0.1, 0.2, 0.815], atol=0.001)
    assert found["top_z"] == pytest.approx(0.815)
    np.testing.assert_allclose(found["size"], [0.19, 0.19, 0.0], atol=0.001)
    assert {"pixel_to_world", "locate"} <= {t.name for t in tools.tools()}
    assert "metric depth" in tools.system_prompt() and "`pixel_to_world`" in tools.system_prompt()


def test_locate_cache_keys_and_invalidation_after_move(rgb_locate_tools):
    tools = rgb_locate_tools
    tools.segmenter.segment.return_value = []
    initial = tools.obs
    assert tools.locate("red block").data["found"] == []
    tools.locate(" red block ")
    assert tools.segmenter.segment.call_count == 1
    tools.locate("blue block")
    tools.locate("red block", threshold=1)
    tools.locate("red block", camera="cam_left_wrist")
    assert tools.segmenter.segment.call_count == 4
    assert tools.obs is initial and tools.obs.steps == 0
    tools.move_eef({"right_z": 0.95}, note="reposition")
    assert tools.obs is not initial and tools.obs.steps == 10
    tools.locate("red block")
    assert tools.segmenter.segment.call_count == 5
    assert set(tools._segment_cache) == {"obs", ("red block", "cam_head", 0.3)}


@pytest.mark.parametrize("overrides,match", [
    ({"camera": "missing"}, "unknown camera"),
    ({"camera": []}, "unknown camera"),
    ({"second_camera": "missing"}, "unknown camera"),
    ({"second_camera": "cam_head"}, "must differ"),
    ({"text": "  "}, "nonempty"),
    ({"text": None}, "nonempty"),
    ({"text": 3}, "nonempty"),
    *[({"threshold": value}, "threshold") for value in (0, -0.1, 1.1, float("nan"), float("inf"), True, "bad", None)],
    *[({"object_height_m": value}, "object_height_m") for value in (-0.1, float("nan"), float("inf"), True, "bad")],
])
def test_locate_invalid_arguments_are_structured_errors(rgb_locate_tools, overrides, match):
    tools = rgb_locate_tools
    result = tools.locate(**{"text": "red block", **overrides})
    assert match in result.data["error"]
    if "camera" in overrides or ("second_camera" in overrides and overrides["second_camera"] == "missing"):
        assert result.data["cameras"] == list(tools.obs.cameras)
    tools.segmenter.segment.assert_not_called()
    assert tools.obs.steps == 0


@pytest.mark.parametrize("second_camera,missing", [
    (None, "head"), (None, "table"), ("cam_left_wrist", "head"),
    ("cam_left_wrist", "wrist"), ("cam_left_wrist", "table"),
])
def test_locate_missing_geometry_returns_error(rgb_locate_tools, second_camera, missing):
    tools = rgb_locate_tools
    camera_model = tools.embodiment.camera_model
    if missing == "table":
        tools.embodiment.table_z = None
    else:
        name = "cam_head" if missing == "head" else "cam_left_wrist"
        tools.embodiment.camera_model = lambda cam, obs: None if cam == name else camera_model(cam, obs)
    assert "error" in tools.locate("red block", second_camera=second_camera).data
    tools.segmenter.segment.assert_not_called()


def test_locate_prefers_frame_calibration_and_falls_back_if_incomplete(rgb_locate_tools):
    from dataclasses import replace

    tools = rgb_locate_tools
    original = tools.obs.cameras["cam_head"]
    intrinsic, transform = tools.embodiment.camera_model("cam_head", tools.obs)
    tools.embodiment.camera_model = Mock(return_value=(intrinsic, transform))
    tools.segmenter.segment.return_value = []
    tools.obs = replace(tools.obs, cameras={"cam_head": CameraFrame(original.rgb, None, intrinsic, transform)})
    assert tools.locate("red block", object_height_m=0).data["found"] == []
    tools.embodiment.camera_model.assert_not_called()
    tools.obs = replace(tools.obs, cameras={"cam_head": CameraFrame(original.rgb, None, intrinsic, None)})
    assert tools.locate("red block").data["found"] == []
    tools.embodiment.camera_model.assert_called_once_with("cam_head", tools.obs)


@pytest.mark.parametrize("second_camera", [None, "cam_left_wrist"])
def test_locate_service_outage_is_retried(rgb_locate_tools, second_camera):
    from loongforge.embodied.agent.core.segmenter import SegmenterUnavailable

    tools = rgb_locate_tools
    responses = [SegmenterUnavailable("timed out"), []]
    if second_camera:
        responses.insert(0, [])  # first view succeeds, second view times out
    tools.segmenter.segment.side_effect = responses
    result = tools.locate("red block", second_camera=second_camera)
    assert result.data == {"error": "segmentation service unavailable: timed out"}
    assert tools.locate("red block", second_camera=second_camera).data["found"] == []
    assert tools.segmenter.segment.call_count == len(responses)


def test_xpolicylab_adapter_exposes_rgb_calibration():
    from loongforge.embodied.agent.embodiments.robodojo import cameras as rd_cameras
    from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoTaskEnvAdapter

    adapter = RoboDojoTaskEnvAdapter(SimpleNamespace())
    obs = FakeBimanualEmbodiment().reset(EpisodeSpec("robodojo", "unknown_task", 0))
    assert adapter.table_z == RoboDojoEmbodiment.table_z == rd_cameras.TABLE_Z
    for camera in obs.cameras:
        actual = adapter.camera_model(camera, obs)
        expected = rd_cameras.camera_model(camera, obs)
        for a, e in zip(actual, expected):
            np.testing.assert_array_equal(a, e)


@pytest.mark.parametrize("settings,expected", [
    ({}, None), ({"LOONGFORGE_SAM3_ENDPOINT": "http://program-only:8791"}, None),
    ({"LOONGFORGE_AGENT_SAM3_ENDPOINT": "   "}, None),
    ({"LOONGFORGE_AGENT_SAM3_ENDPOINT": " http://localhost:8791 "}, "http://localhost:8791"),
    (None, "http://localhost:8792"),
])
def test_xpolicylab_sam3_requires_explicit_opt_in(monkeypatch, tmp_path, settings, expected):
    from loongforge.embodied.agent.core.types import EpisodeResult
    from loongforge.embodied.agent.embodiments.robodojo import xpolicylab

    monkeypatch.setenv("LOONGFORGE_AGENT_SAM3_ENDPOINT", "http://localhost:8792")
    segmenter = Mock()
    constructor = Mock(return_value=segmenter)
    planner = Mock()
    planner.return_value.run.return_value = EpisodeResult(EpisodeSpec("robodojo", "task", 0), False, "finish", 0, 0)
    monkeypatch.setattr(xpolicylab, "SegmenterClient", constructor)
    monkeypatch.setattr(xpolicylab, "ToolCallPlanner", planner)
    xpolicylab.eval_one_episode(SimpleNamespace(task_name="task"), llm=Mock(), out_dir=tmp_path, env=settings)
    if expected:
        constructor.assert_called_once_with(expected)
        assert planner.call_args.kwargs["segmenter"] is segmenter
    else:
        constructor.assert_not_called()
        assert "segmenter" not in planner.call_args.kwargs


def test_parallel_move_eef_does_not_merge_grounding_or_same_axis_conflicts(tmp_path):
    """Regression: parallel move_eef with grounding must not drop ground_* and close gripper in place."""
    from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner, _merge_parallel_move_eef
    from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM

    grounded_left = {
        "id": "call-left",
        "name": "move_eef",
        "arguments": json.dumps({
            "ground_arm": "left",
            "ground_query": "red block",
            "targets": {"left_gripper": 0.0},
            "note": "grab red block",
        }),
    }
    right_delta = {
        "id": "call-right",
        "name": "move_eef",
        "arguments": json.dumps({"targets": {"right_dz": 0.02}, "note": "lift right"}),
    }
    assert _merge_parallel_move_eef([grounded_left, right_delta]) == [grounded_left, right_delta]

    # Same physical axis across parallel calls (left_z vs left_dz) must not merge either.
    left_abs = {"id": "c1", "name": "move_eef", "arguments": json.dumps({"targets": {"left_z": 0.80}})}
    left_rel = {"id": "c2", "name": "move_eef", "arguments": json.dumps({"targets": {"left_dz": 0.02}})}
    assert _merge_parallel_move_eef([left_abs, left_rel]) == [left_abs, left_rel]

    # Disjoint targets/note-only parallel calls still merge into one synchronized bimanual call.
    left_only = {"id": "c3", "name": "move_eef", "arguments": json.dumps({"targets": {"left_x": 0.12}, "note": "L"})}
    merged = _merge_parallel_move_eef([left_only, right_delta])
    assert len(merged) == 1
    assert json.loads(merged[0]["arguments"])["targets"] == {"left_x": 0.12, "right_dz": 0.02}

    # End-to-end: without a segmenter, parallel grounded left + right_dz fails localization and keeps left gripper open.
    robot = FakeBimanualEmbodiment()
    llm = ScriptedLLM([
        {"content": "", "tool_calls": [grounded_left, right_delta]},
    ])
    from loongforge.embodied.agent.core.recorder import Recorder
    planner = ToolCallPlanner(llm, max_turns=1)
    planner.run(robot, EpisodeSpec("robodojo", "stack_bowls", 0), Recorder(tmp_path))
    assert robot.observe().arms["left"].gripper_open == pytest.approx(1.0)
    transcript = [json.loads(line) for line in (tmp_path / "transcript.jsonl").read_text().splitlines()]
    tool_outputs = [json.loads(msg["content"]) for msg in transcript if msg.get("role") == "tool"]
    assert tool_outputs[0]["outcome"] == "localization_failed"
    assert tool_outputs[1]["outcome"] == "reached"


def test_move_eef_rejects_same_axis_abs_and_delta_independent_of_key_order(rgb_locate_tools):
    """Regression: mixing absolute and delta keys on the same physical axis errors regardless of key order."""
    tools = rgb_locate_tools
    initial_steps = tools.obs.steps
    initial_pos = tools.obs.arms["left"].eef_pos.copy()

    res_abs_first = tools.move_eef(targets={"left_z": 0.80, "left_dz": 0.02}).data
    res_delta_first = tools.move_eef(targets={"left_dz": 0.02, "left_z": 0.80}).data
    assert "conflicting targets on left_z" in res_abs_first["error"]
    assert res_abs_first == res_delta_first
    assert tools.obs.steps == initial_steps
    np.testing.assert_allclose(tools.obs.arms["left"].eef_pos, initial_pos)

    # Mixing ground_arm with explicit x/y/z or dx/dy/dz on the same arm is also rejected before segmentation.
    tools.segmenter.segment.reset_mock()
    for bad_targets in ({"left_z": 0.80}, {"left_dz": 0.02}):
        res = tools.move_eef(ground_arm="left", ground_query="red block", targets=bad_targets).data
        assert "conflicting targets on left_z" in res["error"]
        assert "ground_offset" in res["error"]
    tools.segmenter.segment.assert_not_called()
    assert tools.obs.steps == initial_steps

    # Mixing different physical axes (e.g., absolute left_x + relative left_dz) remains valid and order-independent.
    ok_res = tools.move_eef(targets={"left_x": 0.15, "left_dz": 0.02}).data
    assert ok_res["outcome"] == "reached"
    assert float(tools.obs.arms["left"].eef_pos[0]) == pytest.approx(0.15, abs=1e-4)
    assert float(tools.obs.arms["left"].eef_pos[2]) == pytest.approx(float(initial_pos[2]) + 0.02, abs=1e-4)


def test_controller_joint_unwrap_and_canonical_ik_recovery() -> None:
    from loongforge.embodied.agent.embodiments.robodojo.controller import _canonicalize_joints

    lo = np.array([-10.0, -10.0, -10.0, -10.0, -10.0, -3.14])
    hi = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 3.14])
    cur = np.array([1.46, 0.72, 0.60, -1.06, 1.09, -2.87])
    # Respect periodic limits: j1/j4 shift -2*pi, j6 stays at +3.01 since -3.27 < -3.14.
    goal = np.array([2 * np.pi, 0.72, 0.60, -1.06 + 2 * np.pi, 1.09, 3.01])
    assert np.allclose(_canonicalize_joints(goal, cur, (lo, hi)), [0.0, 0.72, 0.60, -1.06, 1.09, 3.01], atol=1e-6)

    names = [f"joint{i}" for i in range(1, 7)]
    limits_obj = SimpleNamespace(joint_names=names, position=np.stack([lo, hi], axis=0))
    mp = SimpleNamespace(kinematics=SimpleNamespace(get_joint_limits=lambda: limits_obj))
    robot = SimpleNamespace(robot_name="right", entity_origin_pose=[0.3, -0.45, 0.765, 0.707, 0.0, 0.0, 0.707])
    cur_pose = (np.array([0.2, -0.1, 0.9]), np.array(rd_pose.TOP_DOWN_QUAT_XYZW))
    tgt_pose = (np.array([0.3, -0.2, 0.92]), rd_pose.angles_to_quat_xyzw(90.0, 0.0, 0.0))

    def _run(planner, start_q):
        mgr = SimpleNamespace(
            planner={"right": planner} if planner is not None else {},
            get_robot_by_arm_name=lambda _: robot,
            get_joint=lambda r, env_idx_list: {env_idx_list[0]: start_q.copy()},
            solve_ik=lambda **_: {"status": "Success", "joint_value": [2 * np.pi, 0, 0, 0, 0, 0]},
        )
        return RoboDojoController._plan_arm(SimpleNamespace(robot_manager=mgr), "right", tgt_pose, cur_pose, start_q)

    def _planner(plan_fn, ik_fn=None, pj_fn=None):
        ns = SimpleNamespace(active_joints_name=names, motion_planner=mp, plan_path=plan_fn)
        if ik_fn is not None:
            ns.solve_ik_to_joint = ik_fn
        if pj_fn is not None:
            ns.plan_joint = pj_fn
        return ns

    ok_joint = lambda s, g: {"status": "Success", "position": np.stack([s, g], axis=0)}
    q0 = np.array([1.46, 0.72, 0.60, -1.06, 1.09, 1.34])

    # 1) Wrapped plan_path (+2*pi) -> unwrapped cleanly via plan_joint without calling IK.
    ik_calls = []
    p1 = _planner(
        lambda q, *a, **k: {"status": "Success", "position": np.stack([q, [2 * np.pi, 0, 0, 0, 0, 0]])},
        lambda *a, **k: ik_calls.append(1) or {"status": "Fail"},
        ok_joint,
    )
    path, err, mid = _run(p1, q0)
    assert err is None and not mid and np.allclose(path[-1], 0.0, atol=1e-6) and not ik_calls

    # 2) plan_path Fail + first IK branch fails plan_joint -> second IK branch succeeds & unwraps.
    ik_seq = iter([[3.0, 2.0, 5.1, -5.5, 0.0, -3.0], [2 * np.pi, 0.0, 0.0, 0.0, 0.0, 0.0]])
    p2 = _planner(
        lambda *a, **k: {"status": "Fail"},
        lambda *a, **k: {"status": "Success", "joint_value": next(ik_seq)},
        lambda s, g: {"status": "Fail"} if abs(g[5] + 3.0) < 0.1 else ok_joint(s, g),
    )
    path, err, mid = _run(p2, q0)
    assert err is None and not mid and np.allclose(path[-1], 0.0, atol=1e-6)

    # 3) Elbow drifted past pi (j3=4.45): nearest 2*pi (+2*pi) collides -> falls back to principal 0.0.
    q_drift = np.array([-0.81, 2.83, 4.45, -2.23, -0.21, -0.98])
    pj_goals = []
    p3 = _planner(
        lambda *a, **k: {"status": "Fail"},
        lambda *a, **k: {"status": "Success", "joint_value": [2 * np.pi, 0, 0, 0, 0, 0]},
        lambda s, g: (pj_goals.append(g.copy()), {"status": "Fail"} if g[2] > 3.5 else ok_joint(s, g))[1],
    )
    path, err, mid = _run(p3, q_drift)
    assert err is None and not mid and len(pj_goals) == 2 and np.allclose(path[-1], 0.0, atol=1e-6)

    # 4) solve_ik-only manager (no planner) also unwraps +2*pi.
    path, err, mid = _run(None, q0)
    assert err is None and not mid and np.allclose(path[-1], 0.0, atol=1e-6)

    # 5) Normal short move invokes neither plan_joint nor solve_ik_to_joint.
    extra = []
    p5 = _planner(
        lambda q, *a, **k: {"status": "Success", "position": np.stack([q, q + 0.2])},
        lambda *a, **k: extra.append("ik") or {"status": "Fail"},
        lambda *a, **k: extra.append("pj") or {"status": "Fail"},
    )
    path, err, mid = _run(p5, q0)
    assert err is None and not mid and np.allclose(path[-1], q0 + 0.2) and not extra

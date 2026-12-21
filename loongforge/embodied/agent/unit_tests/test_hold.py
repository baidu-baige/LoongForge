# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for stationary hold_joints / hold tool across embodiment, toolsets, planner, and CLI."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import Mock

import numpy as np
import pytest

from loongforge.embodied.agent import benchmark_robodojo, run
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import ArmState, ArmTarget, CameraFrame, EpisodeSpec, MoveResult, Obs
from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoEmbodiment, RoboDojoTaskEnvAdapter
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset, MAX_HOLD_STEPS
from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset
from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM


def _reply(name: str, **kwargs: Any) -> Dict[str, Any]:
    return {"tool_calls": [{"id": f"call_{name}", "name": name, "arguments": json.dumps(kwargs)}]}
from loongforge.embodied.agent.vla import VLAPolicyClient

SPEC = EpisodeSpec("robodojo", "demo_task", 0)


def _make_raw_obs(
    *,
    left_q: Optional[List[float]] = None,
    right_q: Optional[List[float]] = None,
    left_grip: float = 0.8,
    right_grip: float = 0.9,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "left_ee_pose": [-0.2, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
        "right_ee_pose": [0.2, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
        "left_ee_joint_state": [left_grip],
        "right_ee_joint_state": [right_grip],
    }
    if left_q is not None:
        state["left_arm_joint_state"] = list(left_q)
    if right_q is not None:
        state["right_arm_joint_state"] = list(right_q)
    return {
        "instruction": "Wait for the demonstration and replicate it.",
        "state": state,
        "vision": {
            "cam_head": {"color": np.zeros((16, 16, 3), dtype=np.uint8)},
        },
    }


def _make_task_env(
    *,
    step_lim: int = 30,
    left_q: Optional[List[float]] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    right_q: Optional[List[float]] = (-0.1, -0.2, -0.3, -0.4, -0.5, -0.6),
    left_grip: float = 0.75,
    right_grip: float = 0.85,
    succeed_on_step: Optional[int] = None,
    end_on_step: Optional[int] = None,
) -> SimpleNamespace:
    env = SimpleNamespace(
        take_action_cnt=[0],
        step_lim=step_lim,
        end_flag=[False],
        success=[False],
        actions=[],
        get_obs_calls=0,
    )

    def get_obs():
        env.get_obs_calls += 1
        return _make_raw_obs(
            left_q=None if left_q is None else list(left_q),
            right_q=None if right_q is None else list(right_q),
            left_grip=left_grip,
            right_grip=right_grip,
        )

    def take_action(action):
        env.actions.append(action)
        env.take_action_cnt[0] += 1
        if succeed_on_step is not None and env.take_action_cnt[0] >= succeed_on_step:
            env.end_flag[0] = True
            env.success[0] = True
        elif end_on_step is not None and env.take_action_cnt[0] >= end_on_step:
            env.end_flag[0] = True
            env.success[0] = False

    env.get_obs = get_obs
    env.take_action = take_action
    return env


def _make_obs(*, steps: int = 0, step_limit: int = 100, success: bool = False, done: bool = False) -> Obs:
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    left = ArmState(
        eef_pos=np.array([-0.2, 0.0, 0.95]),
        eef_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        gripper_gap=1.0,
        gripper_open=1.0,
        joint_pos=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
    )
    right = ArmState(
        eef_pos=np.array([0.2, 0.0, 0.95]),
        eef_quat=np.array([0.0, 0.0, 0.0, 1.0]),
        gripper_gap=1.0,
        gripper_open=1.0,
        joint_pos=np.array([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]),
    )
    return Obs(
        instruction="Complete the task.",
        cameras={"cam_head": CameraFrame(rgb=rgb)},
        eef_pos=left.eef_pos,
        eef_quat=left.eef_quat,
        gripper_gap=left.gripper_gap,
        success=success,
        steps=steps,
        step_limit=step_limit,
        arms={"left": left, "right": right},
        done=done,
    )


class _FakeBimanualNoHold:
    name = "fake-no-hold"
    arms = ("left", "right")
    cameras = ("cam_head",)
    depth_enabled = False

    def __init__(self, step_limit: int = 50) -> None:
        self._steps = 0
        self._limit = step_limit

    def reset(self, spec: EpisodeSpec) -> Obs:
        del spec
        self._steps = 0
        return self.observe()

    def observe(self, *, depth: bool = False) -> Obs:
        del depth
        return _make_obs(steps=self._steps, step_limit=self._limit)

    def move_arms(self, targets: Dict[str, ArmTarget], max_steps: Optional[int] = None) -> MoveResult:
        del targets, max_steps
        self._steps += 1
        return MoveResult("reached", 1)

    def base_pose(self):
        return np.zeros(3), np.eye(3)

    def close(self) -> None:
        pass


class _FakeHoldableEmbodiment(_FakeBimanualNoHold):
    name = "fake-holdable"
    arm_step_rad = 0.05

    def __init__(
        self,
        *,
        step_limit: int = 50,
        succeed_at: Optional[int] = None,
        refuse_msg: Optional[str] = None,
    ) -> None:
        super().__init__(step_limit=step_limit)
        self._succeed_at = succeed_at
        self._refuse_msg = refuse_msg
        self.hold_calls: List[int] = []

    def observe(self, *, depth: bool = False) -> Obs:
        del depth
        success = self._succeed_at is not None and self._steps >= self._succeed_at
        return _make_obs(steps=self._steps, step_limit=self._limit, success=success, done=success)

    def step_joints(self, command: Dict[str, list[float]]) -> Obs:
        del command
        self._steps += 1
        return self.observe()

    def hold_joints(self, steps: int) -> MoveResult:
        self.hold_calls.append(steps)
        if self._refuse_msg is not None:
            return MoveResult("refused", 0, message=self._refuse_msg)
        rem = max(0, self._limit - self._steps)
        if rem <= 0:
            return MoveResult("budget", 0)
        run_steps = min(steps, rem)
        if self._succeed_at is not None and self._steps + run_steps >= self._succeed_at:
            executed = max(0, self._succeed_at - self._steps)
            self._steps += executed
            return MoveResult("success", executed)
        self._steps += run_steps
        outcome = "budget" if self._steps >= self._limit else "held"
        return MoveResult(outcome, run_steps)


# --- RoboDojoTaskEnvAdapter & RoboDojoEmbodiment hold_joints tests ---


def test_adapter_hold_joints_fast_path_retains_gripper_goals_and_renders_once():
    env = _make_task_env(step_lim=50, left_grip=0.35, right_grip=0.90)
    adapter = RoboDojoTaskEnvAdapter(env)
    adapter.reset(SPEC)
    # Simulate a latched closed gripper goal (0.0) while measured gripper opening is 0.35 (holding an object).
    adapter._gripper_goals["left"] = 0.0
    obs_calls_before = env.get_obs_calls

    res = adapter.hold_joints(10)

    assert res.outcome == "held"
    assert res.executed == 10
    assert res.gripper_commands == {"left": 0.0, "right": 0.90}
    assert len(env.actions) == 10
    assert env.get_obs_calls == obs_calls_before + 1  # single render at end, not 10
    for act in env.actions:
        assert act["left_arm_joint_state"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        assert act["right_arm_joint_state"] == [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]
        assert act["left_ee_joint_state"] == [0.0]
        assert act["right_ee_joint_state"] == [0.90]
    assert adapter._gripper_goals == {"left": 0.0, "right": 0.90}


def test_adapter_hold_joints_early_exits_on_done_before_and_during_hold():
    # Pre-check when obs.done=True while remaining_steps > 0
    env_pre = _make_task_env(step_lim=20)
    adapter_pre = RoboDojoTaskEnvAdapter(env_pre)
    adapter_pre.reset(SPEC)
    env_pre.end_flag[0] = True
    res_pre = adapter_pre.hold_joints(5)
    assert res_pre.outcome == "budget"
    assert res_pre.executed == 0
    assert len(env_pre.actions) == 0

    # Early exit when episode succeeds mid-hold
    env_mid = _make_task_env(step_lim=20, succeed_on_step=4)
    adapter_mid = RoboDojoTaskEnvAdapter(env_mid)
    adapter_mid.reset(SPEC)
    obs_calls_before = env_mid.get_obs_calls
    res_mid = adapter_mid.hold_joints(15)
    assert res_mid.outcome == "success"
    assert res_mid.executed == 4
    assert len(env_mid.actions) == 4
    assert env_mid.get_obs_calls == obs_calls_before + 1

    # Early exit when episode ends without success mid-hold
    env_end = _make_task_env(step_lim=20, end_on_step=3)
    adapter_end = RoboDojoTaskEnvAdapter(env_end)
    adapter_end.reset(SPEC)
    res_end = adapter_end.hold_joints(15)
    assert res_end.outcome == "budget"
    assert res_end.executed == 3


def test_adapter_hold_joints_refuses_missing_or_nonfinite_joints_and_bad_steps():
    env_missing = _make_task_env(left_q=None)
    adapter_missing = RoboDojoTaskEnvAdapter(env_missing)
    adapter_missing.reset(SPEC)
    res = adapter_missing.hold_joints(5)
    assert res.outcome == "refused"
    assert res.executed == 0
    assert res.message and "unavailable" in res.message
    assert len(env_missing.actions) == 0

    env_nan = _make_task_env(right_q=[0.0, float("nan"), 0.0, 0.0, 0.0, 0.0])
    adapter_nan = RoboDojoTaskEnvAdapter(env_nan)
    adapter_nan.reset(SPEC)
    res_nan = adapter_nan.hold_joints(5)
    assert res_nan.outcome == "refused"
    assert res_nan.executed == 0
    assert res_nan.message and "invalid" in res_nan.message
    assert len(env_nan.actions) == 0

    env_ok = _make_task_env()
    adapter_ok = RoboDojoTaskEnvAdapter(env_ok)
    adapter_ok.reset(SPEC)
    for bad in (0, -3, True, False):
        r = adapter_ok.hold_joints(bad)  # type: ignore[arg-type]
        assert r.outcome == "refused" and r.executed == 0
    assert len(env_ok.actions) == 0


def test_adapter_hold_joints_clamps_to_remaining_steps_and_invokes_step_callback():
    env = _make_task_env(step_lim=6)
    adapter = RoboDojoTaskEnvAdapter(env)
    adapter.reset(SPEC)
    recorded = []
    adapter.set_step_callback(lambda **kw: recorded.append(kw))

    res = adapter.hold_joints(20)
    assert res.outcome == "budget"
    assert res.executed == 6
    assert len(recorded) == 6
    assert [r["step_idx"] for r in recorded] == [0, 1, 2, 3, 4, 5]
    assert len(recorded[0]["action_q14"]) == 14


def test_robodojo_embodiment_hold_joints_requires_reset_and_delegates():
    emb = RoboDojoEmbodiment()
    with pytest.raises(RuntimeError, match="reset"):
        emb.hold_joints(5)
    fake_adapter = Mock()
    fake_adapter.hold_joints.return_value = MoveResult("held", 5)
    emb._adapter = fake_adapter
    assert emb.hold_joints(5) == MoveResult("held", 5)
    fake_adapter.hold_joints.assert_called_once_with(5)


# --- Toolset gating, prompt placement, schema, and validation tests ---


def test_bimanual_toolset_hold_gating_prompt_placement_and_schema():
    holdable = _FakeHoldableEmbodiment()
    obs = holdable.reset(SPEC)

    ts_off = BimanualPoseToolset(holdable, obs, task_name="demo_task", enable_hold=False)
    assert "hold" not in {t.name for t in ts_off.tools()}
    assert "`hold`" not in ts_off.system_prompt()
    assert "{hold_note}" not in ts_off.system_prompt()

    # Capability gating: enable_hold=True without hold_joints does NOT expose hold
    no_hold = _FakeBimanualNoHold()
    ts_unsupported = BimanualPoseToolset(no_hold, no_hold.reset(SPEC), task_name="demo_task", enable_hold=True)
    assert "hold" not in {t.name for t in ts_unsupported.tools()}
    assert "`hold`" not in ts_unsupported.system_prompt()
    assert "error" in ts_unsupported.hold(steps=10).data

    # Enabled + supported: tool exposed, schema carries positive & negative guard, prompt bullet in HOW TO ACT
    ts_on = BimanualPoseToolset(holdable, obs, task_name="demo_task", enable_hold=True)
    tools_by_name = {t.name: t for t in ts_on.tools()}
    assert "hold" in tools_by_name
    assert tools_by_name["hold"].advances is True

    desc = tools_by_name["hold"].openai_schema()["function"]["description"]
    assert "active external motion" in desc
    assert "never use for static scenes" in desc

    prompt = ts_on.system_prompt()
    idx_how = prompt.index("## HOW TO ACT")
    idx_hold = prompt.index("Waiting for active external motion (`hold`)")
    idx_env = prompt.index("## ENVIRONMENT")
    idx_task = prompt.index("## TASK")
    assert idx_how < idx_hold < idx_env < idx_task


def test_bimanual_toolset_hold_validation_and_refusal():
    emb = _FakeHoldableEmbodiment()
    ts = BimanualPoseToolset(emb, emb.reset(SPEC), enable_hold=True)

    for bad in (0, -5, MAX_HOLD_STEPS + 1, True, False, 1.5, "10"):
        res = ts.hold(steps=bad)  # type: ignore[arg-type]
        assert res.is_error
    assert emb.hold_calls == []

    ok = ts.hold(steps=12, note="wait for demo")
    assert not ok.is_error
    assert ok.data["outcome"] == "held"
    assert ok.data["executed_steps"] == 12
    assert ok.data["steps_used"] == 12
    assert emb.hold_calls == [12]
    assert "Held both arms stationary for 12 steps" in ts.format_state_text(ts.obs)

    refusing_emb = _FakeHoldableEmbodiment(refuse_msg="left arm joint positions unavailable")
    ts_ref = BimanualPoseToolset(refusing_emb, refusing_emb.reset(SPEC), enable_hold=True)
    res_ref = ts_ref.hold(steps=5)
    assert res_ref.data["outcome"] == "refused"
    assert res_ref.data["executed_steps"] == 0
    assert "unavailable" in res_ref.data["message"]
    assert ts_ref._pending_arrival_text is None


def test_hier_toolset_forwards_enable_hold():
    emb = _FakeHoldableEmbodiment()
    policy = VLAPolicyClient(infer=Mock())
    ts_off = HierBimanualToolset(emb, emb.reset(SPEC), vla_policies=policy, enable_hold=False)
    assert {t.name for t in ts_off.tools()} == {"move_eef", "give_up", "vla_act"}

    ts_on = HierBimanualToolset(emb, emb.reset(SPEC), vla_policies=policy, enable_hold=True)
    assert {t.name for t in ts_on.tools()} == {"move_eef", "give_up", "vla_act", "hold"}


# --- ToolCallPlanner & CLI integration tests ---


def test_tool_call_planner_hold_episode_and_meta_flag(tmp_path):
    emb = _FakeHoldableEmbodiment(step_limit=50, succeed_at=25)
    llm = ScriptedLLM([
        _reply("hold", steps=15, note="wait for external motion"),
        _reply("hold", steps=15, note="finish waiting"),
    ])
    out = tmp_path / "hold_on"
    res = ToolCallPlanner(llm, max_turns=5, enable_hold=True).run(emb, SPEC, Recorder(out))
    assert res.success is True
    assert res.end_reason == "success"
    assert res.steps == 25
    assert emb.hold_calls == [15, 15]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["enable_hold"] is True
    assert "hold" in {t["function"]["name"] for t in meta["tools"]}

    # Default planner has enable_hold=False
    emb_off = _FakeHoldableEmbodiment(step_limit=10)
    llm_off = ScriptedLLM([
        _reply("give_up", reason="stop"),
        _reply("give_up", reason="confirm"),
    ])
    out_off = tmp_path / "hold_off"
    ToolCallPlanner(llm_off, max_turns=3).run(emb_off, SPEC, Recorder(out_off))
    meta_off = json.loads((out_off / "meta.json").read_text())
    assert meta_off["enable_hold"] is False
    assert "hold" not in {t["function"]["name"] for t in meta_off["tools"]}


def test_tool_call_planner_refused_hold_does_not_burn_motion_turn(tmp_path):
    emb = _FakeHoldableEmbodiment(step_limit=20, refuse_msg="missing joints")
    llm = ScriptedLLM([
        _reply("hold", steps=5),
        _reply("move_eef", targets={"left_x": -0.15}),
    ])
    res = ToolCallPlanner(llm, max_turns=1, enable_hold=True).run(emb, SPEC, Recorder(tmp_path / "refused"))
    assert res.end_reason == "max_turns"
    assert res.llm_turns == 2
    assert res.steps == 1  # refused hold did not consume the single motion turn


def test_cli_enable_hold_boolean_optional_action_and_forwarding(monkeypatch, tmp_path):
    # Default is False
    base = ["--out", str(tmp_path)]
    assert run.build_parser().parse_args(base).enable_hold is False
    assert run.build_parser().parse_args([*base, "--enable-hold"]).enable_hold is True
    assert run.build_parser().parse_args([*base, "--enable-hold", "--no-enable-hold"]).enable_hold is False

    seen: List[List[str]] = []

    def capture(argv):
        seen.append(list(argv))
        raise SystemExit(0)

    monkeypatch.setattr(run, "main", capture)
    for extra, expect_flag in [([], False), (["--enable-hold"], True), (["--no-enable-hold"], False)]:
        with pytest.raises(SystemExit) as stop:
            benchmark_robodojo.main(["run", "--out", str(tmp_path), *extra])
        assert stop.value.code == 0
        assert ("--enable-hold" in seen[-1]) is expect_flag

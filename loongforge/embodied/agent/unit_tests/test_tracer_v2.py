# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Unified Sys2 + Sys1 Tracer v2 (meta.json, enriched trace.jsonl, sys1/ writer)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from loongforge.embodied.agent import benchmark_robodojo
from loongforge.embodied.agent import run as agent_run
from loongforge.embodied.agent.core.recorder import TRACER_SCHEMA_VERSION, Recorder
from loongforge.embodied.agent.core.types import ArmState, ArmTarget, CameraFrame, EpisodeSpec, MoveResult, Obs
from loongforge.embodied.agent.planners.llm import LLMConfig
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.vla import VLAPolicyClient

SPEC = EpisodeSpec("open", "general_pickup", 0)


def _rgb(seed: int) -> np.ndarray:
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    arr[:, :, 0] = (seed * 37) % 255
    arr[:, :, 1] = (seed * 73) % 255
    arr[:, :, 2] = 128
    return arr


def _arm(x: float, q0: float = 0.0, grip: float = 1.0) -> ArmState:
    return ArmState(
        eef_pos=np.array([x, -0.2, 0.9], dtype=np.float64),
        eef_quat=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        gripper_gap=grip * 0.08,
        gripper_open=grip,
        joint_pos=np.array([q0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )


class _DummyHierRobot:
    """Minimal bimanual + joint-step embodiment with configurable per-step score schedule."""

    name = "robodojo"
    arms = ("left", "right")
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    arm_step_rad = 0.05
    depth_enabled = False

    def __init__(self, scores_by_step: Optional[Dict[int, float]] = None, step_limit: int = 20) -> None:
        self._scores = scores_by_step or {}
        self._step_limit = step_limit
        self._steps = 0
        self._score = 0.0
        self._q0 = 0.0
        self._cb: Optional[Callable[..., None]] = None

    def set_step_callback(self, callback: Optional[Callable[..., None]]) -> None:
        self._cb = callback

    def _obs(self) -> Obs:
        cams = {c: CameraFrame(rgb=_rgb(self._steps + i)) for i, c in enumerate(self.cameras)}
        arms = {"left": _arm(-0.3, self._q0), "right": _arm(0.3, self._q0)}
        return Obs(
            instruction="Pick up the mint green scissors by 10 cm.",
            cameras=cams,
            eef_pos=arms["left"].eef_pos,
            eef_quat=arms["left"].eef_quat,
            gripper_gap=arms["left"].gripper_gap,
            success=self._score >= 1.0,
            score=self._score,
            steps=self._steps,
            step_limit=self._step_limit,
            arms=arms,
            done=self._score >= 1.0 or self._steps >= self._step_limit,
        )

    def reset(self, spec: EpisodeSpec) -> Obs:
        del spec
        self._steps = 0
        self._score = 0.0
        self._q0 = 0.0
        return self._obs()

    def observe(self, *, depth: bool = False) -> Obs:
        del depth
        return self._obs()

    def step_joints(self, command: Dict[str, List[float]]) -> Obs:
        obs_before = self._obs()
        self._steps += 1
        self._q0 += 0.02
        self._score = self._scores.get(self._steps, self._score)
        obs_after = self._obs()
        if self._cb is not None:
            q14 = (
                list(command["left_arm_joint_state"])[:6]
                + list(command["left_ee_joint_state"])[:1]
                + list(command["right_arm_joint_state"])[:6]
                + list(command["right_ee_joint_state"])[:1]
            )
            self._cb(step_idx=obs_before.steps, obs_before=obs_before, action_q14=q14, obs_after=obs_after)
        return obs_after

    def move_arms(self, targets: Dict[str, ArmTarget], max_steps: Optional[int] = None) -> MoveResult:
        del targets, max_steps
        executed = 0
        for _ in range(2):
            obs_before = self._obs()
            self._steps += 1
            self._q0 += 0.03
            self._score = self._scores.get(self._steps, self._score)
            obs_after = self._obs()
            executed += 1
            if self._cb is not None:
                q14 = [self._q0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] * 2
                self._cb(step_idx=obs_before.steps, obs_before=obs_before, action_q14=q14, obs_after=obs_after)
        return MoveResult("reached", executed)

    def move(self, pos, quat, opening, max_steps=None) -> MoveResult:
        del pos, quat, opening, max_steps
        return self.move_arms({})

    def base_pose(self):
        return np.zeros(3), np.eye(3)

    def close(self) -> None:
        pass


class _ScriptedLLM:
    def __init__(self, replies: List[Dict[str, Any]]) -> None:
        self.config = LLMConfig(model="Test-Sys2-VLM")
        self.usage = SimpleNamespace(calls=0, prompt_tokens=0, completion_tokens=0)
        self._replies = list(replies)

    def chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        del messages, tools
        self.usage.calls += 1
        item = self._replies.pop(0)
        return {
            "content": item.get("content", ""),
            "reasoning_content": item.get("reasoning_content"),
            "reasoning": item.get("reasoning"),
            "tool_calls": item.get("tool_calls", []),
        }


def _call(name: str, **kwargs: Any) -> Dict[str, Any]:
    return {"id": f"call_{name}", "name": name, "arguments": json.dumps(kwargs)}


def _load_sys1_steps(sys1_dir: Path) -> List[Dict[str, Any]]:
    manifest = json.loads((sys1_dir / "manifest.json").read_text())
    steps_path = sys1_dir / manifest["steps_file"]
    if steps_path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(steps_path).to_pylist()
    with gzip.open(steps_path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_tracer_v2_meta_trace_and_partial_failure_max_score(tmp_path: Path) -> None:
    """Verify meta.json, per-turn score/frame_paths/sys1_span, and max_score_turn on failure."""
    robot = _DummyHierRobot(scores_by_step={2: 0.5, 4: 0.0}, step_limit=20)
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call("move_eef", targets={"left_z": 0.85}, note="grasp")]},
            {"tool_calls": [_call("move_eef", targets={"left_z": 0.92}, note="dropped")]},
            {"tool_calls": [_call("give_up", reason="lost")]},
            {"tool_calls": [_call("give_up", reason="confirmed")]},
        ]
    )
    recorder = Recorder(tmp_path, record_sys1=False)
    result = ToolCallPlanner(llm, max_turns=6).run(robot, SPEC, recorder)

    assert not (tmp_path / "sys1").exists()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["schema_version"] == TRACER_SCHEMA_VERSION
    assert meta["model"] == "Test-Sys2-VLM"
    assert meta["record_sys1"] is False
    tool_names = {t["function"]["name"] for t in meta["tools"]}
    assert {"move_eef", "give_up"}.issubset(tool_names)

    traces = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines() if line.strip()]
    assert len(traces) == 4
    assert traces[0]["turn_idx"] == 0
    assert (traces[0]["score_before"], traces[0]["score_after"], traces[0]["delta_score"]) == (0.0, 0.5, 0.5)
    assert traces[0]["sys1_span"] == [0, 2]
    assert len(traces[0]["frame_paths_before"]) == 3
    assert len(traces[0]["frame_paths_after"]) == 3
    assert traces[0]["images"] == traces[0]["frame_paths_after"]

    assert traces[1]["turn_idx"] == 1
    assert (traces[1]["score_before"], traces[1]["score_after"], traces[1]["delta_score"]) == (0.5, 0.0, -0.5)
    assert traces[1]["sys1_span"] == [2, 4]

    assert result.extra["max_score"] == 0.5
    assert result.extra["max_score_turn"] == 0


def test_tracer_v2_sys1_records_both_vla_act_and_move_eef(tmp_path: Path) -> None:
    """Verify --record-sys1 records both vla_act (with rpc_chunk_id) and move_eef (DAgger) steps."""
    robot = _DummyHierRobot(scores_by_step={2: 0.4, 4: 1.0}, step_limit=20)
    action_chunk = np.zeros((2, 14), dtype=np.float32)
    action_chunk[:, 0] = 0.1
    action_chunk[:, 6] = 1.0
    action_chunk[:, 13] = 1.0
    vla = VLAPolicyClient(infer=lambda **_: {"actions": action_chunk})
    llm = _ScriptedLLM(
        [
            {"tool_calls": [_call("vla_act", max_steps=2)]},
            {"tool_calls": [_call("move_eef", targets={"right_z": 0.95}, note="recover and finish")]},
        ]
    )
    recorder = Recorder(tmp_path, record_sys1=True)
    result = ToolCallPlanner(llm, max_turns=4, vla_policies={"pi05": vla}).run(robot, SPEC, recorder)

    assert result.success is True
    assert result.extra["max_score"] == 1.0
    assert result.extra["max_score_turn"] == 1

    sys1_dir = tmp_path / "sys1"
    manifest = json.loads((sys1_dir / "manifest.json").read_text())
    assert manifest["schema_version"] == TRACER_SCHEMA_VERSION
    assert manifest["num_steps"] == 4
    assert manifest["cameras"] == ["cam_head", "cam_left_wrist", "cam_right_wrist"]

    steps = _load_sys1_steps(sys1_dir)
    assert [s["step_idx"] for s in steps] == [0, 1, 2, 3]
    assert [s["turn_idx"] for s in steps] == [0, 0, 1, 1]
    assert [s["source"] for s in steps] == ["vla_act", "vla_act", "move_eef", "move_eef"]
    assert [s["rpc_chunk_id"] for s in steps] == [0, 0, -1, -1]
    assert steps[0]["instruction"] == "Pick up the mint green scissors by 10 cm."
    assert steps[2]["instruction"] == "recover and finish"
    assert len(steps[0]["state_q14"]) == 14
    assert len(steps[0]["action_q14"]) == 14
    assert steps[1]["delta_score"] == 0.4
    assert steps[3]["score"] == 1.0 and steps[3]["success"] is True


def test_cli_record_sys1_flag() -> None:
    run_args = agent_run.build_parser().parse_args(["--out", "/tmp/x", "--record-sys1"])
    assert run_args.record_sys1 is True
    bench_args = benchmark_robodojo.build_parser().parse_args(["run", "--out", "/tmp/x", "--record-sys1"])
    assert bench_args.record_sys1 is True

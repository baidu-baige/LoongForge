# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for episode-level triage, capability-based free routing, and per-call reasoning_effort."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from loongforge.embodied.agent import benchmark_robodojo, run as agent_run
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import CameraFrame, EpisodeSpec, Obs
from loongforge.embodied.agent.planners.llm import LLMClient, LLMConfig, LLMError, Usage
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.planners.triage import (
    EpisodeTriagePolicy,
    policy_capability_profile,
)
from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset
from loongforge.embodied.agent.unit_tests.test_hier_vla import JointRobot
from loongforge.embodied.agent.vla import VLAPolicyClient


def _sample_obs(instruction: str = "Stack the bowls.") -> Obs:
    robot = JointRobot()
    robot.reset(EpisodeSpec("robodojo", "stack_bowls", 0))
    obs = robot.observe()
    obs.instruction = instruction
    return obs


class _RecordingLLM:
    """Minimal LLM double recording per-call reasoning_effort, tools, and message counts."""

    def __init__(self, replies: List[Dict[str, Any]], *, model: str = "test-vlm") -> None:
        self.config = LLMConfig(model=model)
        self.usage = Usage()
        self._replies = list(replies)
        self.calls: List[Dict[str, Any]] = []

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        reasoning_effort: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "reasoning_effort": reasoning_effort,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        self.usage.calls += 1
        self.usage.prompt_tokens += 100
        self.usage.completion_tokens += 20
        item = self._replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.mark.parametrize("api_style", ["chat", "responses"])
def test_llm_chat_per_call_reasoning_effort_override_and_413_retry(monkeypatch, api_style: str) -> None:
    seen_requests: List[Dict[str, Any]] = []
    attempt = {"n": 0}

    def _fake_chat(**kw):
        seen_requests.append(kw)
        attempt["n"] += 1
        if attempt["n"] == 1:
            raise RuntimeError("Error code: 413 - Request Entity Too Large")
        return SimpleNamespace(
            model="test-model",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[], reasoning_content=None))],
        )

    def _fake_responses(**kw):
        seen_requests.append(kw)
        attempt["n"] += 1
        if attempt["n"] == 1:
            raise RuntimeError("Error code: 413 - Request Entity Too Large")
        return SimpleNamespace(
            model="test-model",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, input_tokens_details=None),
            output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="ok")])],
        )

    cfg = LLMConfig(
        model="test-model",
        api_key="dummy",
        api_style=api_style,
        reasoning_effort="medium",
        extra_body={"reasoning_effort": "medium"} if api_style == "chat" else {},
        max_retries=0,
    )
    client = LLMClient(cfg)
    monkeypatch.setattr(client._client.chat.completions, "create", _fake_chat)
    monkeypatch.setattr(client._client.responses, "create", _fake_responses)

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    from loongforge.embodied.agent.planners.llm import image_part, text_part

    msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                text_part("hi"),
                image_part(img, "f0"),
                image_part(img, "f1"),
            ],
        },
    ]
    reply = client.chat(msgs, reasoning_effort="low", max_tokens=777, temperature=0.0)
    assert reply["content"] == "ok"
    assert len(seen_requests) == 2  # initial 413 + shrunk retry
    for req in seen_requests:
        assert req["temperature"] == 0.0
        if api_style == "chat":
            assert req["extra_body"]["reasoning_effort"] == "low"
            assert req["max_tokens"] == 777
        else:
            assert req["reasoning"]["effort"] == "low"
            assert req["max_output_tokens"] == 777

    # Subsequent call without override restores config default ("medium")
    attempt["n"] = 10
    client.chat([{"role": "user", "content": "next"}])
    last_req = seen_requests[-1]
    if api_style == "chat":
        assert last_req["extra_body"]["reasoning_effort"] == "medium"
    else:
        assert last_req["reasoning"]["effort"] == "medium"


def test_hier_free_routing_minimal_diff_keeps_guardrails_and_profiles_triage_only() -> None:
    robot = JointRobot()
    robot.reset(EpisodeSpec("robodojo", "stack_bowls", 0))
    obs = robot.observe()
    pi05 = VLAPolicyClient(model_type="pi05", infer=lambda **kw: {"actions": np.zeros((10, 14))})
    vpp2 = VLAPolicyClient(model_type="vpp2", infer=lambda **kw: {"actions": np.zeros((10, 14))})

    ts_pi05 = HierBimanualToolset(robot, obs, vla_policies=pi05, free_routing=True)
    ts_vpp2 = HierBimanualToolset(robot, obs, vla_policies=vpp2, free_routing=True)
    ts_legacy = HierBimanualToolset(robot, obs, vla_policies=pi05, free_routing=False)

    p_pi05 = ts_pi05.system_prompt()
    p_vpp2 = ts_vpp2.system_prompt()
    p_legacy = ts_legacy.system_prompt()

    # Capability profiles stay in 1-shot triage only (never bloated into main episode system_prompt)
    assert "Temporal memory: NONE" not in p_pi05
    assert "VERY SHORT / REACTIVE ONLY" not in p_vpp2
    assert "Temporal memory: NONE" in policy_capability_profile("pi05")
    assert "VERY SHORT / REACTIVE ONLY" in policy_capability_profile("vpp2")
    assert "generic" in policy_capability_profile("generic_vla").lower()

    # Hardcoded task-type skip rules are removed in free_routing, while PR #409 guardrails stay verbatim
    for forbidden in ("pushing objects without lifting", "never on memory", "spatial swaps", "shovel"):
        assert forbidden not in p_pi05
        assert forbidden not in p_vpp2
    for required in (
        "two consecutive `vla_act` chunks",
        "lift to a safe clearance height",
        "adjust wrist orientation in smaller increments",
        "Verbatim task pass-through",
    ):
        assert required in p_pi05
        assert required in p_vpp2
    assert "When to skip `vla_act`" in p_legacy


def test_triage_policy_parsing_mapping_and_graceful_fallback() -> None:
    obs = _sample_obs("Stack the bowls.")
    policy = EpisodeTriagePolicy(triage_effort="low", low_effort="none", medium_effort="medium", high_effort="high")

    llm_ok = _RecordingLLM(
        [{"content": '{"effort": "low", "start_mode": "vla_first", "reason": "Routine visible stack."}', "reasoning": None, "tool_calls": []}]
    )
    pi05 = VLAPolicyClient(model_type="pi05", infer=lambda **kw: {"actions": np.zeros((10, 14))})
    decision = policy.run_triage(llm_ok, obs, policies={"pi05": pi05})
    assert decision.tier == "low"
    assert decision.reasoning_effort == "none"
    assert decision.start_mode == "vla_first"
    assert decision.fallback is False
    assert llm_ok.calls[0]["tools"] is None
    assert llm_ok.calls[0]["reasoning_effort"] == "low"
    assert llm_ok.calls[0]["max_tokens"] == 2048

    # Empty CoT truncation retries once with reasoning_effort="none" and succeeds
    llm_retry = _RecordingLLM(
        [
            {"content": "", "reasoning": "thinking...", "tool_calls": []},
            {"content": '{"effort": "high", "start_mode": "direct_eef", "reason": "Memory protocol."}', "reasoning": None, "tool_calls": []},
        ]
    )
    ok_retry = policy.run_triage(llm_retry, obs, policies={"pi05": pi05})
    assert ok_retry.fallback is False
    assert ok_retry.tier == "high"
    assert ok_retry.start_mode == "direct_eef"
    assert [c["reasoning_effort"] for c in llm_retry.calls] == ["low", "none"]
    assert policy.format_initial_guidance(decision) == ""
    assert "use locate and move_eef throughout" in policy.format_initial_guidance(ok_retry).lower()
    assert "do not delegate to vla_act" in policy.format_initial_guidance(ok_retry).lower()

    # Persistent unparseable response (initial + retry) -> clean fallback, never raises
    llm_bad = _RecordingLLM(
        [
            {"content": "not json at all", "reasoning": None, "tool_calls": []},
            {"content": "still not json", "reasoning": None, "tool_calls": []},
        ]
    )
    fb = policy.run_triage(llm_bad, obs, policies={"pi05": pi05})
    assert fb.fallback is True
    assert fb.tier == "medium"
    assert fb.reasoning_effort == "medium"
    assert fb.start_mode == "vla_first"

    # LLMError -> clean fallback, never raises
    llm_err = _RecordingLLM([LLMError("gateway hiccup")])
    fb2 = policy.run_triage(llm_err, obs, policies={"pi05": pi05})
    assert fb2.fallback is True
    assert fb2.tier == "medium"


def test_planner_episode_triage_locks_effort_and_escalates_one_way_on_stall_or_takeover(tmp_path) -> None:
    # 1. Smooth episode stays locked in low effort (0 switches)
    robot1 = JointRobot()
    vla_progress = VLAPolicyClient(
        model_type="pi05",
        infer=lambda **kw: {"actions": np.tile(np.linspace(0.0, 0.25, 14), (10, 1))},
    )
    llm1 = _RecordingLLM(
        [
            {"content": '{"effort": "low", "start_mode": "vla_first", "reason": "Routine."}', "reasoning": None, "tool_calls": []},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c1", "name": "vla_act", "arguments": '{"max_steps": 10}'}]},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c2", "name": "vla_act", "arguments": '{"max_steps": 10}'}]},
        ]
    )
    triage = EpisodeTriagePolicy(triage_effort="low", low_effort="none", high_effort="high")
    planner1 = ToolCallPlanner(llm1, max_turns=2, vla_policies=vla_progress, episode_triage=triage)
    rec1 = Recorder(tmp_path / "ep_smooth")
    res1 = planner1.run(robot1, EpisodeSpec("robodojo", "stack_bowls", 0), rec1)

    assert res1.end_reason == "max_turns"
    # Call 0 = triage ("low"), Calls 1 & 2 = episode turns locked at mapped low ("none")
    assert [c["reasoning_effort"] for c in llm1.calls] == ["low", "none", "none"]
    # Triage call stays isolated outside main episode messages
    assert "Episode Triage planner" not in llm1.calls[1]["messages"][0]["content"]
    assert res1.extra["triage"]["tier"] == "low"
    assert res1.extra["triage"]["escalations"] == []
    # Verify trace.jsonl records per-turn reasoning_effort
    traces1 = [json.loads(line) for line in (tmp_path / "ep_smooth" / "trace.jsonl").read_text().splitlines() if line.strip()]
    assert traces1[0]["llm_usage"]["reasoning_effort"] == "none"

    # 2. Geometric takeover from low/vla_first triggers one-way escalation to high
    robot2 = JointRobot()
    llm2 = _RecordingLLM(
        [
            {"content": '{"effort": "low", "start_mode": "vla_first", "reason": "Looks simple."}', "reasoning": None, "tool_calls": []},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c1", "name": "vla_act", "arguments": '{"max_steps": 10}'}]},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c2", "name": "move_eef", "arguments": '{"targets": {"left_dz": 0.02}}'}]},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c3", "name": "vla_act", "arguments": '{"max_steps": 10}'}]},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c4", "name": "vla_act", "arguments": '{"max_steps": 10}'}]},
        ]
    )
    planner2 = ToolCallPlanner(llm2, max_turns=4, vla_policies=vla_progress, episode_triage=triage)
    rec2 = Recorder(tmp_path / "ep_escalate")
    res2 = planner2.run(robot2, EpisodeSpec("robodojo", "general_pickup", 0), rec2)

    assert res2.end_reason == "max_turns"
    # Triage="low", turn0(vla_act)="none", turn1(move_eef)="none" -> escalates to "high",
    # turn2(vla_act)="high" (one-way stays high), turn3(vla_act)="high"
    assert [c["reasoning_effort"] for c in llm2.calls] == ["low", "none", "none", "high", "high"]
    escs = res2.extra["triage"]["escalations"]
    assert len(escs) == 1
    assert escs[0]["trigger"] == "geometric_takeover"
    assert escs[0]["from_effort"] == "none" and escs[0]["to_effort"] == "high"

    # 3. Escalation disabled keeps low effort throughout
    robot3 = JointRobot()
    llm3 = _RecordingLLM(
        [
            {"content": '{"effort": "low", "start_mode": "vla_first", "reason": "Looks simple."}', "reasoning": None, "tool_calls": []},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c1", "name": "move_eef", "arguments": '{"targets": {"left_dz": 0.02}}'}]},
            {"content": "", "reasoning": None, "tool_calls": [{"id": "c2", "name": "move_eef", "arguments": '{"targets": {"left_dz": 0.02}}'}]},
        ]
    )
    triage_no_esc = EpisodeTriagePolicy(triage_effort="low", low_effort="none", escalate_on_anomaly=False)
    planner3 = ToolCallPlanner(llm3, max_turns=2, vla_policies=vla_progress, episode_triage=triage_no_esc)
    res3 = planner3.run(robot3, EpisodeSpec("robodojo", "general_pickup", 0), Recorder(tmp_path / "ep_no_esc"))
    assert [c["reasoning_effort"] for c in llm3.calls] == ["low", "none", "none"]
    assert res3.extra["triage"]["escalations"] == []


def test_cli_parsers_accept_triage_and_free_routing_flags() -> None:
    run_args = agent_run.build_parser().parse_args(
        ["--out", "/tmp/out", "--mode", "hier", "--episode-triage", "--triage-effort", "none", "--triage-low-effort", "none", "--no-triage-escalate"]
    )
    assert run_args.episode_triage is True
    assert run_args.triage_effort == "none"
    assert run_args.triage_low_effort == "none"
    assert run_args.no_triage_escalate is True

    bm_args = benchmark_robodojo.build_parser().parse_args(
        ["run", "--out", "/tmp/out", "--mode", "hier", "--free-routing", "--episode-triage", "--triage-low-effort", "low"]
    )
    assert bm_args.free_routing is True
    assert bm_args.episode_triage is True
    assert bm_args.triage_low_effort == "low"


def test_triage_should_escalate_triggers_and_one_way_ceiling() -> None:
    policy = EpisodeTriagePolicy(triage_effort="low", low_effort="low", escalate_on_anomaly=True)
    assert policy.effort_for_tier("high") == ""  # native unrestricted default
    assert policy.should_escalate("low", "vla_first", "vla_act", {"outcome": "chunk_budget"}) is None
    assert policy.should_escalate("low", "vla_first", "vla_act", {"outcome": "contact_stall"}) == "vla_contact_stall"
    assert policy.should_escalate("medium", "vla_first", "vla_act", {"outcome": "no_progress"}) == "vla_no_progress"
    assert policy.should_escalate("medium", "vla_first", "vla_act", {"outcome": "policy_error"}) == "vla_policy_error"
    assert policy.should_escalate("low", "vla_first", "move_eef", {"outcome": "reached"}) == "geometric_takeover"
    assert policy.should_escalate("medium", "vla_first", "move_eef", {"outcome": "reached"}) == "geometric_takeover"
    assert policy.should_escalate("medium", "direct_eef", "move_eef", {"outcome": "refused"}) == "move_eef_refused"
    assert policy.should_escalate("high", "vla_first", "vla_act", {"outcome": "contact_stall"}) is None


@pytest.mark.parametrize("api_style", ["chat", "responses"])
def test_llm_chat_empty_string_effort_omits_reasoning_effort_field(monkeypatch, api_style: str) -> None:
    seen: List[Dict[str, Any]] = []

    def _fake_chat(**kw):
        seen.append(kw)
        return SimpleNamespace(
            model="test-model",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[], reasoning_content=None))],
        )

    def _fake_responses(**kw):
        seen.append(kw)
        return SimpleNamespace(
            model="test-model",
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, input_tokens_details=None),
            output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="ok")])],
        )

    cfg = LLMConfig(
        model="test-model",
        api_key="dummy",
        api_style=api_style,
        reasoning_effort="medium",
        extra_body={"reasoning_effort": "medium"} if api_style == "chat" else {},
        max_retries=0,
    )
    client = LLMClient(cfg)
    monkeypatch.setattr(client._client.chat.completions, "create", _fake_chat)
    monkeypatch.setattr(client._client.responses, "create", _fake_responses)

    client.chat([{"role": "user", "content": "hi"}], reasoning_effort="")
    req = seen[-1]
    if api_style == "chat":
        assert "reasoning_effort" not in req.get("extra_body", {})
    else:
        assert "reasoning" not in req


def test_triage_guidance_respects_pose_mode_and_missing_locate() -> None:
    policy = EpisodeTriagePolicy()
    obs = _sample_obs("Move the block.")
    llm = _RecordingLLM(
        [{"content": '{"effort": "high", "start_mode": "direct_eef", "reason": "Complex."}', "reasoning": None, "tool_calls": []}]
    )
    dec = policy.run_triage(llm, obs, policies=None)
    assert dec.start_mode == "direct_eef"
    assert dec.fallback is False
    # Pose-only mode has no vla_act tool -> guidance must be empty (no dangling vla_act/locate mention)
    assert policy.format_initial_guidance(dec, has_vla=False, has_locate=False) == ""
    assert policy.format_initial_guidance(dec, has_vla=False, has_locate=True) == ""
    # Hier mode without segmenter omits locate
    g_no_loc = policy.format_initial_guidance(dec, has_vla=True, has_locate=False)
    assert "move_eef throughout" in g_no_loc and "locate" not in g_no_loc


def test_triage_responses_api_skips_temperature_and_none_retry_and_flags_bad_mode() -> None:
    obs = _sample_obs("Stack the bowls.")
    policy = EpisodeTriagePolicy(triage_effort="low")
    pi05 = VLAPolicyClient(model_type="pi05", infer=lambda **kw: {"actions": np.zeros((10, 14))})

    llm_resp = _RecordingLLM(
        [{"content": "", "reasoning": "thinking...", "tool_calls": []}],
        model="gpt-reasoning",
    )
    llm_resp.config.api_style = "responses"
    fb = policy.run_triage(llm_resp, obs, policies={"pi05": pi05})
    assert fb.fallback is True
    assert len(llm_resp.calls) == 1  # did NOT send chat-only reasoning_effort="none" retry
    assert llm_resp.calls[0]["temperature"] is None

    llm_bad_mode = _RecordingLLM(
        [{"content": '{"effort": "low", "start_mode": "invalid_mode", "reason": "bad"}', "reasoning": None, "tool_calls": []}]
    )
    dec_bad = policy.run_triage(llm_bad_mode, obs, policies={"pi05": pi05})
    assert dec_bad.start_mode == "vla_first"
    assert dec_bad.fallback is True


def test_benchmark_robodojo_forwards_empty_triage_effort(monkeypatch, tmp_path) -> None:
    captured: Dict[str, Any] = {}
    monkeypatch.setattr(benchmark_robodojo.agent_run, "main", lambda argv: captured.setdefault("argv", argv))
    args = benchmark_robodojo.build_parser().parse_args(
        [
            "run",
            "--out",
            str(tmp_path),
            "--mode",
            "hier",
            "--episode-triage",
            "--triage-effort",
            "",
            "--triage-high-effort",
            "",
        ]
    )
    assert benchmark_robodojo._cmd_run(args) == 0
    argv = captured["argv"]
    idx = argv.index("--triage-effort")
    assert argv[idx + 1] == ""

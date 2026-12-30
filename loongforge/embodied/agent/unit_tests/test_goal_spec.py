# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Turn-(-1) initial-frame Goal Step anchoring and KV-cache invariants."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from loongforge.embodied.agent import benchmark_robodojo, run
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import ArmState, CameraFrame, EpisodeSpec, MoveResult, Obs
from loongforge.embodied.agent.planners import llm as llm_mod
from loongforge.embodied.agent.planners.goal_spec import (
    GOAL_SPEC_HIER_NOTE,
    GOAL_SPEC_SECTION_TITLE,
    GoalSpecConfig,
    GoalSpecifier,
)
from loongforge.embodied.agent.planners.llm import (
    LLMClient,
    LLMConfig,
    LLMError,
    Usage,
    for_transcript,
    image_part,
    text_part,
    to_openai,
    to_responses_input,
)
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.rsi.demos import _initial_state
from loongforge.embodied.agent.unit_tests.fakes import FakeEmbodiment

LIBERO_SPEC = EpisodeSpec("libero_spatial", 0, 0)
RD_SPEC = EpisodeSpec("robodojo", "demo_task", 0)


def _call(name: str, **arguments: Any) -> Dict[str, Any]:
    return {"id": f"call_{name}", "name": name, "arguments": json.dumps(arguments)}


class _CountingLLM:
    """Fake LLM that supports reasoning, cached tokens, custom model, and optional errors."""

    def __init__(
        self,
        replies: List[Dict[str, Any]],
        *,
        model: str = "test-vlm",
        served_model: Optional[str] = None,
        prompt_per_call: int = 100,
        completion_per_call: int = 20,
        cached_per_call: int = 0,
        error: Optional[Exception] = None,
    ) -> None:
        self.replies = list(replies)
        self.sent: List[List[Dict[str, Any]]] = []
        self.tools_seen: List[Any] = []
        self.usage = Usage()
        self.config = LLMConfig(model=model, api_key="test")
        self.served_model = served_model or model
        self._prompt_per_call = prompt_per_call
        self._completion_per_call = completion_per_call
        self._cached_per_call = cached_per_call
        self._error = error

    def chat(self, messages: List[Dict[str, Any]], tools: Any = None) -> Dict[str, Any]:
        self.sent.append(list(messages))
        self.tools_seen.append(tools)
        if self._error is not None:
            raise self._error
        self.usage.calls += 1
        self.usage.prompt_tokens += self._prompt_per_call
        self.usage.completion_tokens += self._completion_per_call
        self.usage.cached_tokens += self._cached_per_call
        reply = self.replies.pop(0)
        out: Dict[str, Any] = {
            "content": reply.get("content", ""),
            "reasoning": reply.get("reasoning"),
            "tool_calls": reply.get("tool_calls", []),
        }
        if "reasoning_content" in reply:
            out["reasoning_content"] = reply["reasoning_content"]
        return out


class _FakeBimanualEmbodiment:
    """Minimal dual-arm RoboDojo-shaped embodiment supporting both move_arms and step_joints."""

    name = "robodojo"
    arms = ("left", "right")
    cameras = ("cam_head", "cam_left_wrist", "cam_right_wrist")
    environment_notes = "Dual-arm workspace."
    arm_step_rad = 0.05

    def __init__(self, *, instruction: str = "place the red cube on the tray", step_limit: int = 200) -> None:
        self.instruction = instruction
        self.step_limit = step_limit
        self.steps = 0
        self.success = False
        self.score = 0.0
        self.observe_calls = 0
        self.left_pos = np.array([-0.20, -0.10, 0.90], dtype=np.float64)
        self.right_pos = np.array([0.20, -0.10, 0.90], dtype=np.float64)
        self.quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._frames = {
            "cam_head": np.full((32, 48, 3), 10, dtype=np.uint8),
            "cam_left_wrist": np.full((24, 32, 3), 20, dtype=np.uint8),
            "cam_right_wrist": np.full((24, 32, 3), 30, dtype=np.uint8),
        }

    def reset(self, spec: EpisodeSpec) -> Obs:
        del spec
        self.steps = 0
        self.success = False
        self.score = 0.0
        return self.observe()

    def observe(self, *, depth: bool = False) -> Obs:
        del depth
        self.observe_calls += 1
        arms = {
            "left": ArmState(
                eef_pos=self.left_pos.copy(),
                eef_quat=self.quat.copy(),
                gripper_gap=1.0,
                gripper_open=1.0,
                joint_pos=np.zeros(6, dtype=np.float64),
            ),
            "right": ArmState(
                eef_pos=self.right_pos.copy(),
                eef_quat=self.quat.copy(),
                gripper_gap=1.0,
                gripper_open=1.0,
                joint_pos=np.zeros(6, dtype=np.float64),
            ),
        }
        return Obs(
            instruction=self.instruction,
            cameras={cam: CameraFrame(rgb=rgb.copy()) for cam, rgb in self._frames.items()},
            eef_pos=self.left_pos.copy(),
            eef_quat=self.quat.copy(),
            gripper_gap=1.0,
            success=self.success,
            steps=self.steps,
            step_limit=self.step_limit,
            score=self.score,
            arms=arms,
        )

    def move_arms(self, targets: Dict[str, Any], max_steps: Optional[int] = None) -> MoveResult:
        del max_steps
        self.steps += 5
        if "left" in targets and targets["left"].pos is not None:
            self.left_pos = np.array(targets["left"].pos, dtype=np.float64)
        self.success = True
        self.score = 1.0
        return MoveResult("success", 5)

    def step_joints(self, command: Dict[str, List[float]]) -> Obs:
        del command
        self.steps += 1
        if self.steps >= 2:
            self.success = True
            self.score = 1.0
        return self.observe()

    def close(self) -> None:
        pass


class _FakeVLAPolicy:
    model_type = "pi05"

    def __init__(self) -> None:
        self.seen_instructions: List[str] = []

    def predict(self, obs: Obs, instruction: str, episode_id: str) -> np.ndarray:
        del obs, episode_id
        self.seen_instructions.append(str(instruction))
        return np.zeros((4, 14), dtype=np.float32)

    def note_env_action(self, action: Any) -> None:
        del action

    def close(self) -> None:
        pass


# --- 1. Default-off backward compatibility ---


def test_goal_spec_default_off_backward_compatible(tmp_path) -> None:
    emb = _FakeBimanualEmbodiment()
    llm = _CountingLLM(
        [{"tool_calls": [_call("move_eef", targets={"left_x": -0.15})]}],
        prompt_per_call=200,
        completion_per_call=30,
        cached_per_call=150,
    )
    out = tmp_path / "off"
    res = ToolCallPlanner(llm, max_turns=5).run(emb, RD_SPEC, Recorder(out))
    assert res.success is True
    assert not (out / "goal_spec.json").exists()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["goal_spec_enabled"] is False
    assert "goal_spec" not in meta
    assert GOAL_SPEC_SECTION_TITLE not in llm.sent[0][0]["content"]
    for key in ("goal_spec_status", "goal_spec_model", "goal_spec_seconds", "main_cache_hit_rate"):
        assert key not in res.extra
    assert res.prompt_tokens == 200
    assert res.completion_tokens == 30
    assert res.extra["cached_tokens"] == 150


# --- 2. Lifecycle, artifacts, zero extra env steps, single frame save, rsi/demos compatibility ---


def test_goal_spec_lifecycle_artifacts_and_rsi_demos_compat(tmp_path) -> None:
    emb = _FakeBimanualEmbodiment(instruction="place the red cube on the tray")
    goal_llm = _CountingLLM(
        [
            {
                "content": (
                    "1. Visible entities:\n- red cube: center-left\n"
                    "2. Initial visual facts:\n- none\n"
                    "3. Observable goal state:\n- red cube resting upright inside tray"
                ),
                "reasoning": "private goal step CoT that must stay out of main history",
            }
        ],
        model="spec-vlm",
        served_model="spec-vlm-served",
        prompt_per_call=500,
        completion_per_call=80,
        cached_per_call=0,
    )
    main_llm = _CountingLLM(
        [{"tool_calls": [_call("move_eef", targets={"left_x": -0.15})]}],
        model="main-vlm",
        prompt_per_call=1000,
        completion_per_call=40,
        cached_per_call=800,
    )
    out = tmp_path / "on"
    res = ToolCallPlanner(main_llm, max_turns=5, goal_spec=GoalSpecifier(goal_llm)).run(
        emb, RD_SPEC, Recorder(out)
    )
    assert res.success is True
    assert res.end_reason == "success"
    assert res.llm_turns == 1  # main-loop turns only
    # Honest billable totals = main + goal_spec
    assert res.prompt_tokens == 1500
    assert res.completion_tokens == 120
    assert res.extra["cached_tokens"] == 800
    assert res.extra["main_cache_hit_rate"] == 0.8
    assert res.extra["goal_spec_status"] == "ok"
    assert res.extra["goal_spec_model"] == "spec-vlm"
    assert res.extra["goal_spec_prompt_tokens"] == 500
    assert res.extra["goal_spec_completion_tokens"] == 80
    assert res.extra["goal_spec_cached_tokens"] == 0
    assert res.extra["goal_spec_seconds"] >= 0.0

    # Zero duplicate initial frames written (only 3 initial cameras saved)
    saved_frames = sorted(p.name for p in (out / "frames").glob("*.png"))
    assert saved_frames == ["0000_cam_head.png", "0001_cam_left_wrist.png", "0002_cam_right_wrist.png"]

    # Goal Step called with tools=None and explicit camera labels
    assert goal_llm.tools_seen == [None]
    goal_user_parts = goal_llm.sent[0][1]["content"]
    label_texts = [p["text"] for p in goal_user_parts if p["type"] == "text"][1:]
    assert label_texts == ["[cam_head] 48x32", "[cam_left_wrist] 32x24", "[cam_right_wrist] 32x24"]

    # goal_spec.json written with full audit details
    gs_json = json.loads((out / "goal_spec.json").read_text())
    assert gs_json["status"] == "ok"
    assert gs_json["model"] == "spec-vlm"
    assert gs_json["served_model"] == "spec-vlm-served"
    assert gs_json["cameras"] == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
    assert gs_json["frame_paths"] == [
        "frames/0000_cam_head.png",
        "frames/0001_cam_left_wrist.png",
        "frames/0002_cam_right_wrist.png",
    ]
    assert "private goal step CoT" in gs_json["reasoning"]

    # meta.json updated
    meta = json.loads((out / "meta.json").read_text())
    assert meta["goal_spec_enabled"] is True
    assert meta["goal_spec"]["status"] == "ok"

    # transcript.jsonl preserves line 0 = system (with Goal Anchor at tail, no CoT) and line 1 = init_msg
    transcript = [json.loads(line) for line in (out / "transcript.jsonl").read_text().splitlines()]
    assert transcript[0]["role"] == "system"
    assert GOAL_SPEC_SECTION_TITLE in transcript[0]["content"]
    assert GOAL_SPEC_HIER_NOTE not in transcript[0]["content"]
    assert "private goal step CoT" not in transcript[0]["content"]
    assert transcript[1]["role"] == "user"

    # rsi/demos.py _initial_state still parses bimanual proprioception cleanly
    init_state = _initial_state(out)
    assert init_state["left_x"] == pytest.approx(-0.2)
    assert init_state["right_x"] == pytest.approx(0.2)

    # trace.jsonl stays strictly tool calls starting at turn_idx == 0
    traces = [json.loads(line) for line in (out / "trace.jsonl").read_text().splitlines()]
    assert len(traces) == 1
    assert traces[0]["turn_idx"] == 0
    assert traces[0]["tool"] == "move_eef"


# --- 3. KV-cache immutable prefix redline & single JPEG encode proof ---


@pytest.mark.parametrize("max_img,batch", [(16, 8), (7, 4)])
def test_goal_spec_preserves_kv_cache_prefix_and_single_jpeg_encode(
    monkeypatch, max_img: int, batch: int
) -> None:
    encode_calls: List[int] = []
    real_encode = llm_mod._image_data_url

    def counting_encode(rgb, *, quality=95):
        encode_calls.append(id(rgb))
        return real_encode(rgb, quality=quality)

    monkeypatch.setattr(llm_mod, "_image_data_url", counting_encode)

    emb = _FakeBimanualEmbodiment()
    obs0 = emb.reset(RD_SPEC)
    # Build init_msg identically to ToolCallPlanner._frames_message
    init_parts: List[Dict[str, Any]] = [text_part("Initial observation.\nstate")]
    part_by_cam: Dict[str, Dict[str, Any]] = {}
    for idx, (cam, frame) in enumerate(obs0.cameras.items()):
        h, w = frame.rgb.shape[:2]
        init_parts.append(text_part(f"[{cam}] {w}x{h}"))
        part = image_part(frame.rgb, f"frames/{idx:04d}_{cam}.png")
        init_parts.append(part)
        part_by_cam[cam] = part
    init_msg = {"role": "user", "content": init_parts}

    # Run Turn -1 Goal Step through real LLMClient.to_openai path
    goal_client = LLMClient(
        LLMConfig(
            model="test-model",
            api_key="test",
            max_image_messages=0,
            image_evict_batch=1,
            reasoning_history="none",
            image_jpeg_quality=95,
        )
    )

    def _fake_create(**kw):
        assert "tools" not in kw
        return SimpleNamespace(
            model="test-model",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="1. Visible entities:\n- red cube",
                        reasoning_content="goal-step-internal-cot",
                        tool_calls=[],
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=50),
        )

    monkeypatch.setattr(goal_client._client.chat.completions, "create", _fake_create)
    gs = GoalSpecifier(goal_client, cameras="all")
    result = gs.generate(obs0.instruction, obs0, image_parts=part_by_cam)
    assert result.status == "ok"
    assert len(encode_calls) == 3  # 3 initial cameras encoded ONCE in Turn -1

    # Construct main messages with immutable system prompt + Goal Anchor
    base_sys = "BASE SYSTEM PROMPT"
    sys_with_goal = f"{base_sys}\n\n{gs.format_section(result, is_hier=False)}"
    base_messages: List[Dict[str, Any]] = [{"role": "system", "content": base_sys}, init_msg]
    goal_messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_with_goal}, init_msg]

    # Simulate 20 turns with reasoning_history="all"
    sent_systems: List[str] = []
    sent_resp_instructions: List[Optional[str]] = []
    for t in range(20):
        base_sent = to_openai(
            base_messages,
            max_image_messages=max_img,
            image_evict_batch=batch,
            reasoning_history="all",
            image_jpeg_quality=95,
        )
        goal_sent = to_openai(
            goal_messages,
            max_image_messages=max_img,
            image_evict_batch=batch,
            reasoning_history="all",
            image_jpeg_quality=95,
        )
        sent_systems.append(goal_sent[0]["content"])
        resp_instr, _ = to_responses_input(
            goal_messages,
            max_image_messages=max_img,
            image_evict_batch=batch,
            reasoning_history="all",
            image_jpeg_quality=95,
        )
        sent_resp_instructions.append(resp_instr)

        # Eviction boundaries on messages[1:] must be 100% identical to baseline
        assert goal_sent[1:] == base_sent[1:]
        # Goal Step reasoning must never leak into main request
        assert "goal-step-internal-cot" not in json.dumps(goal_sent)

        # Initial 3 frames must NEVER be re-encoded across Turn 0..19 (hits _data_url_cache)
        init_ids = {id(frame.rgb) for frame in obs0.cameras.values()}
        assert sum(1 for eid in encode_calls if eid in init_ids) == 3

        # Append one assistant turn + one new image-bearing user turn
        asst = {"role": "assistant", "content": None, "reasoning_content": f"turn-{t}-cot", "tool_calls": []}
        fresh_rgb = np.full((8, 8, 3), t + 40, dtype=np.uint8)
        next_user = {
            "role": "user",
            "content": [
                text_part(f"turn {t + 1}"),
                image_part(fresh_rgb, f"f_{t}_head.png"),
                image_part(fresh_rgb, f"f_{t}_lw.png"),
                image_part(fresh_rgb, f"f_{t}_rw.png"),
            ],
        }
        base_messages.extend([asst, next_user])
        goal_messages.extend([asst, next_user])

    # System prompt (Chat Completions) and instructions (Responses API) byte-identical across all 20 turns
    assert len(set(sent_systems)) == 1
    assert len(set(sent_resp_instructions)) == 1
    # Transcript serialization strips _data_url_cache cleanly
    logged_init = for_transcript(init_msg)
    assert all("_data_url_cache" not in p for p in logged_init["content"])


# --- 4. mode=hier verbatim pass-through & guardrail ---


def test_goal_spec_hier_preserves_verbatim_vla_instruction_and_adds_guardrail(tmp_path) -> None:
    emb = _FakeBimanualEmbodiment(instruction="stack the blocks")
    vla = _FakeVLAPolicy()
    goal_llm = _CountingLLM([{"content": "1. Visible entities:\n- blue block: center"}])
    main_llm = _CountingLLM([{"tool_calls": [_call("vla_act", max_steps=10)]}])
    out = tmp_path / "hier"
    res = ToolCallPlanner(
        main_llm,
        max_turns=3,
        vla_policies={"pi05": vla},
        goal_spec=GoalSpecifier(goal_llm),
    ).run(emb, RD_SPEC, Recorder(out))
    assert res.success is True
    # Verbatim obs.instruction passed untouched to VLA when instruction is omitted
    assert vla.seen_instructions == ["stack the blocks"]
    # Hier guardrail note injected in messages[0]
    sys_prompt = main_llm.sent[0][0]["content"]
    assert GOAL_SPEC_SECTION_TITLE in sys_prompt
    assert GOAL_SPEC_HIER_NOTE in sys_prompt


# --- 5. Camera selection, chat+responses parity, LLMError fail-fast, empty reply ---


def test_goal_spec_camera_selection_head_vs_all_across_embodiments() -> None:
    # RoboDojo: cam_head selected
    rd_obs = _FakeBimanualEmbodiment().reset(RD_SPEC)
    llm_rd = _CountingLLM([{"content": "ok"}])
    res_rd = GoalSpecifier(llm_rd, cameras="head").generate("task", rd_obs)
    assert res_rd.cameras == ["cam_head"]
    assert [p["text"] for p in llm_rd.sent[0][1]["content"] if p["type"] == "text"][1:] == ["[cam_head] 48x32"]

    # LIBERO: agentview selected via _is_overview_camera
    lib_obs = FakeEmbodiment().reset(LIBERO_SPEC)
    llm_lib = _CountingLLM([{"content": "ok"}])
    res_lib = GoalSpecifier(llm_lib, cameras="head").generate("task", lib_obs)
    assert res_lib.cameras == ["agentview"]

    with pytest.raises(ValueError, match="goal_spec_cameras"):
        GoalSpecConfig(cameras="bogus")


@pytest.mark.parametrize("api_style", ["chat", "responses"])
def test_goal_spec_real_llm_client_chat_and_responses_parity(monkeypatch, api_style: str) -> None:
    obs = _FakeBimanualEmbodiment().reset(RD_SPEC)
    client = LLMClient(
        LLMConfig(
            model="test-model",
            api_style=api_style,
            api_key="test",
            max_image_messages=0,
            reasoning_effort="medium",
        )
    )
    captured: Dict[str, Any] = {}

    if api_style == "chat":
        def _fake_chat(**kw):
            captured.update(kw)
            return SimpleNamespace(
                model="test-model-dated",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="1. Visible entities:\n- cup",
                            reasoning_content="chat thought",
                            tool_calls=[],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=400, completion_tokens=60),
            )
        monkeypatch.setattr(client._client.chat.completions, "create", _fake_chat)
    else:
        def _fake_resp(**kw):
            captured.update(kw)
            return SimpleNamespace(
                model="test-model-dated",
                output=[
                    SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text="resp thought")]),
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="1. Visible entities:\n- cup")],
                    ),
                ],
                usage=SimpleNamespace(input_tokens=400, output_tokens=60),
            )
        monkeypatch.setattr(client._client.responses, "create", _fake_resp)

    res = GoalSpecifier(client, cameras="all").generate("pick cup", obs)
    assert "tools" not in captured
    assert res.status == "ok"
    assert res.text == "1. Visible entities:\n- cup"
    assert res.reasoning == ("chat thought" if api_style == "chat" else "resp thought")
    assert res.served_model == "test-model-dated"
    assert res.prompt_tokens == 400
    assert res.completion_tokens == 60
    # All 3 images kept when max_image_messages=0
    if api_style == "chat":
        imgs = [p for p in captured["messages"][1]["content"] if p.get("type") == "image_url"]
    else:
        imgs = [p for p in captured["input"][0]["content"] if p.get("type") == "input_image"]
    assert len(imgs) == 3


def test_goal_spec_llm_error_fails_fast_with_llm_error_end_reason(tmp_path) -> None:
    emb = _FakeBimanualEmbodiment()
    goal_llm = _CountingLLM([], error=LLMError("gateway 503"))
    main_llm = _CountingLLM([{"tool_calls": [_call("move_eef", targets={"left_x": -0.15})]}])
    out = tmp_path / "err"
    res = ToolCallPlanner(main_llm, max_turns=5, goal_spec=GoalSpecifier(goal_llm)).run(
        emb, RD_SPEC, Recorder(out)
    )
    assert res.success is False
    assert res.end_reason == "llm_error"
    assert res.llm_turns == 0
    assert "goal_spec: gateway 503" in (res.error or "")
    assert main_llm.usage.calls == 0
    gs_json = json.loads((out / "goal_spec.json").read_text())
    assert gs_json["status"] == "error"
    assert "gateway 503" in gs_json["error"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["goal_spec"]["status"] == "error"


def test_goal_spec_empty_reply_degrades_gracefully(tmp_path) -> None:
    emb = _FakeBimanualEmbodiment()
    goal_llm = _CountingLLM([{"content": "   ", "reasoning": "ran out of tokens"}])
    main_llm = _CountingLLM([{"tool_calls": [_call("move_eef", targets={"left_x": -0.15})]}])
    out = tmp_path / "empty"
    res = ToolCallPlanner(main_llm, max_turns=5, goal_spec=GoalSpecifier(goal_llm)).run(
        emb, RD_SPEC, Recorder(out)
    )
    assert res.success is True
    assert res.extra["goal_spec_status"] == "empty"
    assert GOAL_SPEC_SECTION_TITLE not in main_llm.sent[0][0]["content"]
    gs_json = json.loads((out / "goal_spec.json").read_text())
    assert gs_json["status"] == "empty"
    assert gs_json["reasoning"] == "ran out of tokens"


# --- 6. CLI parsing, config resolution, and benchmark_robodojo forwarding ---


def test_cli_goal_spec_flags_config_and_benchmark_forwarding(monkeypatch, tmp_path) -> None:
    base = ["--out", str(tmp_path), "--model", "main-m"]
    args_default = run.build_parser().parse_args(base)
    assert args_default.enable_goal_spec is False
    assert args_default.goal_spec_cameras == "all"
    assert args_default.goal_spec_model is None
    assert args_default.goal_spec_max_tokens is None
    assert args_default.goal_spec_reasoning_effort is None

    args_on = run.build_parser().parse_args(
        [
            *base,
            "--max-image-messages",
            "16",
            "--image-evict-batch",
            "8",
            "--enable-goal-spec",
            "--goal-spec-cameras",
            "head",
            "--goal-spec-model",
            "spec-m",
            "--goal-spec-max-tokens",
            "4096",
            "--goal-spec-reasoning-effort",
            "low",
        ]
    )
    assert args_on.enable_goal_spec is True
    main_cfg = run.resolve_llm_config(args_on)
    goal_cfg = run.resolve_goal_spec_llm_config(args_on, main_cfg)
    assert goal_cfg.model == "spec-m"
    assert goal_cfg.max_tokens == 4096
    assert goal_cfg.reasoning_effort == "low"
    assert goal_cfg.extra_body.get("reasoning_effort") == "low"
    assert goal_cfg.max_image_messages == 0
    assert goal_cfg.image_evict_batch == 1
    assert goal_cfg.reasoning_history == "none"
    # Main config untouched
    assert main_cfg.model == "main-m"
    assert main_cfg.max_image_messages == 16
    assert main_cfg.max_tokens is None

    # Default goal_spec_max_tokens inherits None cleanly
    goal_cfg_default = run.resolve_goal_spec_llm_config(args_default, run.resolve_llm_config(args_default))
    assert goal_cfg_default.max_tokens is None
    assert goal_cfg_default.model == "main-m"

    # Toggle off works
    assert run.build_parser().parse_args([*base, "--enable-goal-spec", "--no-enable-goal-spec"]).enable_goal_spec is False

    # Unsupported mode rejected
    with pytest.raises(SystemExit):
        run.main(["--mode", "pose_delta", "--model", "m", "--out", str(tmp_path), "--enable-goal-spec"])

    # benchmark_robodojo forwarding
    seen: List[List[str]] = []

    def capture(argv):
        seen.append(list(argv))
        raise SystemExit(0)

    monkeypatch.setattr(run, "main", capture)
    with pytest.raises(SystemExit) as stop:
        benchmark_robodojo.main(
            [
                "run",
                "--out",
                str(tmp_path),
                "--enable-goal-spec",
                "--goal-spec-cameras",
                "head",
                "--goal-spec-model",
                "spec-m",
                "--goal-spec-max-tokens",
                "2048",
                "--goal-spec-reasoning-effort",
                "low",
            ]
        )
    assert stop.value.code == 0
    fwd = seen[-1]
    assert "--enable-goal-spec" in fwd
    assert fwd[fwd.index("--goal-spec-cameras") + 1] == "head"
    assert fwd[fwd.index("--goal-spec-model") + 1] == "spec-m"
    assert fwd[fwd.index("--goal-spec-max-tokens") + 1] == "2048"
    assert fwd[fwd.index("--goal-spec-reasoning-effort") + 1] == "low"

    with pytest.raises(SystemExit) as stop_off:
        benchmark_robodojo.main(["run", "--out", str(tmp_path), "--no-enable-goal-spec"])
    assert stop_off.value.code == 0
    assert "--enable-goal-spec" not in seen[-1]

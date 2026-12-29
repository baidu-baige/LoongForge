# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Both direct-drive modes end to end on a point robot with a scripted LLM."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.types import EpisodeSpec, MoveResult
from loongforge.embodied.agent.planners.json_block import JsonBlockPlanner
from loongforge.embodied.agent.planners.llm import (
    OMITTED_IMAGE,
    LLMClient,
    ContextPolicy,
    LLMConfig,
    Usage,
    for_transcript,
    image_part,
    text_part,
    to_openai,
    to_responses_input,
)
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
from loongforge.embodied.agent.toolsets.pose_delta import InvalidAction, PoseDeltaSession, parse_action
from loongforge.embodied.agent.unit_tests.fakes import FakeEmbodiment, ScriptedLLM

SPEC = EpisodeSpec("libero_spatial", 0, 0)


def block(dx=0.0, dy=0.0, dz=0.0, width=0.0) -> str:
    action = {"arm": {"x": dx, "y": dy, "z": dz, "roll": 0, "pitch": 0, "yaw": 0}, "gripper": {"width": width}}
    return "thinking...\n```json\n" + json.dumps(action) + "\n```"


def test_parse_action_takes_the_last_block_and_checks_the_schema() -> None:
    assert parse_action("```json\n{}\n```\n" + block(dx=1))["arm"]["x"] == 1
    for bad in [
        "no block",
        '```json\n{"arm": {}}\n```',
        block().replace('"yaw": 0', '"yaw": "0"'),
        "```json\n{oops}\n```",
    ]:
        with pytest.raises(InvalidAction):
            parse_action(bad)


def test_pose_delta_uses_base_frame_centimetres_and_pear_image_convention() -> None:
    robot = FakeEmbodiment()
    obs = robot.reset(SPEC)
    session = PoseDeltaSession(robot)
    assert session.state(obs)["arm"]["x"] == 50.0  # base at x = -0.5 m
    assert "move to the right target" in session.system_prompt(obs)  # left/right swapped with the mirrored frames
    assert session.frames(obs)["agentview"][0, -1, 0] == 255  # white left half shown on the right
    session.act(obs, parse_action(block(dx=10, dz=-30, width=-1)))
    move = robot.moves[-1]
    assert np.allclose(move["pos"], [0.1, 0.0, 0.2]) and move["opening"] == -1.0


def test_json_block_planner_reaches_success(tmp_path) -> None:
    llm = ScriptedLLM([{"content": block(dx=5)}, {"content": block(dx=5, dz=-30)}])
    result = JsonBlockPlanner(llm).run(FakeEmbodiment(), SPEC, Recorder(tmp_path))
    assert (result.success, result.end_reason, result.llm_turns, result.steps) == (True, "success", 2, 20)
    turn = llm.sent[0][1]["content"]
    assert json.loads(turn[0]["text"].split("\n\n")[0])["arm"]["z"] == 50.0
    assert [p["text"] for p in turn if p["type"] == "text"][1:] == ["[agentview]", "[wrist]"]
    assert len((tmp_path / "trace.jsonl").read_text().splitlines()) == 2


def test_json_block_planner_stops_on_invalid_answer(tmp_path) -> None:
    result = JsonBlockPlanner(ScriptedLLM([{"content": "I am not sure."}])).run(
        FakeEmbodiment(), SPEC, Recorder(tmp_path)
    )
    assert (result.success, result.end_reason) == (False, "parse")


def test_json_block_planner_stops_at_step_budget(tmp_path) -> None:
    llm = ScriptedLLM([{"content": block(dy=1)}] * 5)
    result = JsonBlockPlanner(llm).run(FakeEmbodiment(step_limit=30), SPEC, Recorder(tmp_path))
    assert (result.end_reason, result.steps, result.llm_turns) == ("budget", 30, 3)


def call(name, **arguments):
    return {"id": f"call_{name}", "name": name, "arguments": json.dumps(arguments)}


def test_tool_call_planner_moves_and_succeeds(tmp_path) -> None:
    llm = ScriptedLLM(
        [
            {"tool_calls": [call("pixel_to_world", camera="agentview", pixels=[[32, 42]])]},
            {"content": "go", "tool_calls": [call("move_to", xyz=[0.1, 0.0, 0.2], gripper="close")]},
        ]
    )
    robot = FakeEmbodiment()
    result = ToolCallPlanner(llm, max_turns=1).run(robot, SPEC, Recorder(tmp_path))
    assert (result.success, result.end_reason, result.llm_turns) == (True, "success", 2)
    tool_reply = json.loads(llm.sent[1][-1]["content"])
    assert np.allclose(tool_reply["points"][0]["xyz"], [0.1, 0.0, 0.0])
    assert robot.moves[-1]["opening"] == -1.0
    assert any(p["type"] == "image" for p in llm.sent[0][1]["content"])


def test_tool_call_planner_finish_errors_and_frames(tmp_path) -> None:
    llm = ScriptedLLM(
        [
            {"tool_calls": [call("move_to", xyz=[0.3, 0.0])]},  # bad arguments: no motion, no frames
            {"tool_calls": [call("move_to", xyz=[0.3, 0.0, 0.3])]},
            {"content": "thinking aloud"},  # no tool call: reminded
            {"tool_calls": [call("finish", summary="gave up")]},
        ]
    )
    result = ToolCallPlanner(llm).run(FakeEmbodiment(), SPEC, Recorder(tmp_path))
    assert (result.success, result.end_reason, result.extra["summary"]) == (False, "finish", "gave up")
    after_bad, after_move, after_text = llm.sent[1][-1], llm.sent[2][-1], llm.sent[3][-1]
    assert after_bad["role"] == "tool" and "bad arguments" in after_bad["content"]
    assert after_move["role"] == "user" and any(p["type"] == "image" for p in after_move["content"])
    assert after_text["role"] == "user" and "Call a tool" in after_text["content"]


def test_tool_call_planner_stops_at_motion_turn_limit(tmp_path) -> None:
    move = {"tool_calls": [call("move_to", xyz=[0.3, 0.0, 0.3])]}
    llm = ScriptedLLM([move] * 3)
    result = ToolCallPlanner(llm, max_turns=2).run(FakeEmbodiment(), SPEC, Recorder(tmp_path))
    assert (result.end_reason, result.llm_turns, result.steps) == ("max_turns", 2, 20)


def test_image_window_keeps_only_recent_images() -> None:
    rgb = np.zeros((2, 2, 3), np.uint8)
    messages = [{"role": "user", "content": [text_part(str(i)), image_part(rgb)]} for i in range(3)]
    sent = to_openai(messages, max_image_messages=1)
    kinds = [[p["type"] for p in m["content"]] for m in sent]
    assert kinds == [["text", "text"], ["text", "text"], ["text", "image_url"]]
    assert sent[0]["content"][1]["text"] == OMITTED_IMAGE
    assert sum(p["type"] == "image_url" for m in to_openai(messages) for p in m["content"]) == 3


def test_chat_reasoning_replays_across_tool_turns(tmp_path) -> None:
    reply_fields = [
        {"reasoning_content": "first thought", "reasoning": "ignored alias"},
        {"reasoning_content": "", "reasoning": "second thought"},
        {},
        {},
    ]
    requests = []

    def create(**request):
        turn = len(requests)
        requests.append(request["messages"])
        tool_call = SimpleNamespace(
            id=f"call_{turn}",
            function=SimpleNamespace(name="pixel_to_world", arguments='{"camera":"agentview","pixels":[[32,42]]}'),
        )
        message = SimpleNamespace(content=None, tool_calls=[tool_call], **reply_fields[turn])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    llm = LLMClient.__new__(LLMClient)
    llm.config = LLMConfig(model="test-chat")
    llm.usage = Usage()
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = ToolCallPlanner(llm, max_turns=2).run(FakeEmbodiment(), SPEC, Recorder(tmp_path))

    assert result.llm_turns == 4
    history = [[m for m in request if m["role"] == "assistant"] for request in requests]
    assert [[m.get("reasoning_content") for m in turn] for turn in history] == [
        [],
        ["first thought"],
        ["first thought", "second thought"],
        ["first thought", "second thought", None],
    ]
    assert "reasoning_content" not in history[3][-1]
    transcript = [json.loads(line) for line in (tmp_path / "transcript.jsonl").read_text().splitlines()]
    assistants = [m for m in transcript if m["role"] == "assistant"]
    assert [m["reasoning_content"] for m in assistants[:2]] == ["first thought", "second thought"]
    assert "reasoning_content" not in assistants[2]
    assert all("reasoning_content" not in item for item in to_responses_input(requests[2])[1])


@pytest.mark.parametrize("fields", [{}, {"reasoning_content": None}, {"reasoning_content": ""}])
def test_chat_omits_empty_reasoning_content(fields) -> None:
    message = {"role": "assistant", "content": "answer", **fields}
    assert to_openai([message]) == [{"role": "assistant", "content": "answer"}]


def test_responses_passes_optional_reasoning_summary_env(monkeypatch):
    monkeypatch.setenv("LOONGFORGE_REASONING_SUMMARY", "detailed")
    captured = {}

    class _FakeResp:
        model = "gpt-6.3-astra"
        output = []
        usage = type("U", (), {"input_tokens": 10, "output_tokens": 5})()

    client = LLMClient(LLMConfig(model="gpt-6.3-astra", api_style="responses", reasoning_effort="medium", api_key="test"))
    monkeypatch.setattr(client._client.responses, "create", lambda **kw: (captured.update(kw), _FakeResp())[1])
    client.chat([{"role": "user", "content": "hi"}])
    assert captured["reasoning"] == {"effort": "medium", "summary": "detailed"}


def test_image_limit_and_413_auto_trim(monkeypatch):
    from loongforge.embodied.agent.planners.llm import image_limit_in, is_payload_too_large

    assert image_limit_in("Too many images in request: 51, maximum allowed: 50.") == 50
    assert is_payload_too_large("Error code: 413 - request body exceeds 10 MiB")

    calls = []
    class _FakeResp:
        model = "gpt-6.3-astra"
        output = []
        usage = type("U", (), {"input_tokens": 10, "output_tokens": 5})()

    client = LLMClient(LLMConfig(model="gpt-6.3-astra", api_style="responses", api_key="test"))
    def _fake_create(**kw):
        calls.append(kw)
        if len(calls) == 1:
            raise RuntimeError("Error code: 413 - request body exceeds 10 MiB")
        return _FakeResp()

    monkeypatch.setattr(client._client.responses, "create", _fake_create)
    import numpy as np
    img = {"type": "image", "image": np.zeros((4, 4, 3), dtype=np.uint8)}
    msgs = [{"role": "user", "content": [img] * 20}]
    client.chat(msgs)
    assert len(calls) == 2
    assert client.max_images == 10


def test_monotonic_watermark_eviction_preserves_prefix_between_batches() -> None:
    rgb = np.zeros((4, 4, 3), np.uint8)
    messages = []
    sent_turns = []
    for turn in range(1, 13):
        messages.append({"role": "user", "content": [text_part(f"u{turn}"), image_part(rgb)]})
        messages.append({"role": "assistant", "content": f"a{turn}"})
        sent = to_openai(messages, max_image_messages=7, image_evict_batch=4)
        sent_turns.append(sent)
        img_indices = [
            i for i, m in enumerate(sent)
            if isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
        ]
        assert len(img_indices) <= 7
        if turn >= 8:
            assert len(img_indices) >= 4
    # Turns 9, 10, 11 must share an identical prefix with turn 8 (watermark stays at 4 evicted)
    for t in (8, 9, 10):  # 0-based indices for turns 9, 10, 11
        prev = sent_turns[t - 1]
        assert sent_turns[t][: len(prev)] == prev
    # Turn 12 (index 11) advances the watermark from 4 to 8 evicted (keeps last 4 image msgs)
    img_count_12 = sum(
        1 for m in sent_turns[11]
        if isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
    )
    assert img_count_12 == 4


def test_reasoning_history_strips_prior_user_turns_but_keeps_current_turn() -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": None, "reasoning_content": "old thought 1", "tool_calls": []},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": None, "reasoning_content": "cur thought 2a", "tool_calls": []},
        {"role": "tool", "tool_call_id": "c2", "content": "{}"},
    ]
    # Default preserves full reasoning_content across user turns
    default_sent = to_openai(messages)
    assert default_sent[2]["reasoning_content"] == "old thought 1"
    assert default_sent[5]["reasoning_content"] == "cur thought 2a"

    cur = to_openai(messages, reasoning_history="current_turn")
    assert "reasoning_content" not in cur[2]
    assert cur[5]["reasoning_content"] == "cur thought 2a"
    # Original internal messages must not be mutated (transcript preserves full CoT)
    assert messages[2]["reasoning_content"] == "old thought 1"

    kept = to_openai(messages, reasoning_history="all")
    assert kept[2]["reasoning_content"] == "old thought 1"
    assert kept[5]["reasoning_content"] == "cur thought 2a"

    none = to_openai(messages, reasoning_history="none")
    assert "reasoning_content" not in none[2]
    assert "reasoning_content" not in none[5]


def test_image_encoding_cache_encodes_each_frame_once_and_stays_out_of_transcript(monkeypatch) -> None:
    import loongforge.embodied.agent.planners.llm as llm_mod
    from loongforge.embodied.agent.planners.llm import for_transcript

    calls = 0
    real_encode = llm_mod._image_data_url

    def counting_encode(rgb, *, quality=95):
        nonlocal calls
        calls += 1
        return real_encode(rgb, quality=quality)

    monkeypatch.setattr(llm_mod, "_image_data_url", counting_encode)
    part = image_part(np.zeros((8, 8, 3), np.uint8), frame="0000.png")
    msgs = [{"role": "user", "content": [text_part("obs"), part]}]
    first = to_openai(msgs, image_jpeg_quality=95)
    second = to_openai(msgs, image_jpeg_quality=95)
    assert calls == 1
    assert first == second
    # Transcript representation must not leak internal cache dict
    logged = for_transcript(msgs[0])
    assert logged["content"][1] == {"type": "image", "frame": "0000.png"}


def test_usage_accumulates_cached_tokens(monkeypatch) -> None:
    resp = SimpleNamespace(
        model="DeepSeek-V4.1-Flash-1214",
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
        usage=SimpleNamespace(
            prompt_tokens=2000,
            completion_tokens=40,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1536),
        ),
    )
    client = LLMClient(LLMConfig(model="DeepSeek-V4.1-Flash-1214", api_key="test"))
    monkeypatch.setattr(client._client.chat.completions, "create", lambda **kw: resp)
    client.chat([{"role": "user", "content": "hi"}])
    assert client.usage.prompt_tokens == 2000
    assert client.usage.completion_tokens == 40
    assert client.usage.cached_tokens == 1536


@pytest.mark.parametrize("api_style", ["chat", "responses"])
def test_413_retry_shrinks_from_effective_sent_images(monkeypatch, api_style: str) -> None:
    """Regression: 12 msgs x 3 imgs with max_image_messages=4 sends 12 imgs, so 413 retry must drop to 6."""
    sent_image_counts: list[int] = []
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    msgs = [
        {"role": "user", "content": [text_part(f"turn {i}"), image_part(rgb), image_part(rgb), image_part(rgb)]}
        for i in range(12)
    ]

    client = LLMClient(
        LLMConfig(
            model="test-model",
            api_style=api_style,
            max_image_messages=4,
            image_evict_batch=1,
            api_key="test",
        )
    )

    if api_style == "chat":
        def _fake_chat(**kw):
            n_imgs = sum(
                1
                for m in kw["messages"]
                if isinstance(m.get("content"), list)
                for p in m["content"]
                if isinstance(p, dict) and p.get("type") == "image_url"
            )
            sent_image_counts.append(n_imgs)
            if len(sent_image_counts) == 1:
                raise RuntimeError("Error code: 413 - payload too large")
            return SimpleNamespace(
                model="test-model",
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        monkeypatch.setattr(client._client.chat.completions, "create", _fake_chat)
    else:
        def _fake_responses(**kw):
            n_imgs = sum(
                1
                for item in kw["input"]
                if isinstance(item.get("content"), list)
                for p in item["content"]
                if isinstance(p, dict) and p.get("type") == "input_image"
            )
            sent_image_counts.append(n_imgs)
            if len(sent_image_counts) == 1:
                raise RuntimeError("Error code: 413 - payload too large")
            return SimpleNamespace(
                model="test-model",
                output=[],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

        monkeypatch.setattr(client._client.responses, "create", _fake_responses)

    client.chat(msgs)
    assert sent_image_counts == [12, 6]
    assert client.max_images == 6


def test_pin_initial_images_head_and_all_preserve_kv_prefix():
    """Turn-0 pinning retains initial overview across monotonic batch evictions without breaking KV prefixes."""
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)

    def make_turn(t: int):
        return {
            "role": "user",
            "content": [
                text_part(f"turn {t}"),
                image_part(rgb, frame=f"{t:04d}_cam_head.png", camera="cam_head"),
                image_part(rgb, frame=f"{t:04d}_cam_left_wrist.png", camera="cam_left_wrist"),
                image_part(rgb, frame=f"{t:04d}_cam_right_wrist.png", camera="cam_right_wrist"),
            ],
        }

    messages = [{"role": "system", "content": "sys"}]
    prev_head = None
    prev_all = None
    for turn in range(14):
        messages.append(make_turn(turn))
        sent_head = to_openai(
            messages, max_image_messages=7, image_evict_batch=4, pin_initial_images="head"
        )
        sent_all = to_openai(
            messages, max_image_messages=7, image_evict_batch=4, pin_initial_images="all"
        )

        # Turn 0 head image is ALWAYS kept as image_url; after turn 7, wrist images are evicted in "head" mode.
        t0_types_head = [part["type"] for part in sent_head[1]["content"]]
        t0_types_all = [part["type"] for part in sent_all[1]["content"]]
        if turn < 7:
            assert t0_types_head == ["text", "image_url", "image_url", "image_url"]
        else:
            assert t0_types_head == ["text", "image_url", "text", "text"]
        assert t0_types_all == ["text", "image_url", "image_url", "image_url"]

        # Between batch eviction boundaries (turns 8,9,10 and 12,13), entire prefix is byte-identical.
        if turn in (8, 9, 10, 12, 13):
            assert sent_head[: len(prev_head)] == prev_head
            assert sent_all[: len(prev_all)] == prev_all
        # Even across the 2nd eviction boundary (turn 11), [system + Turn 0..3] prefix stays immutable!
        if turn == 11:
            assert sent_head[:5] == prev_head[:5]
            assert sent_all[:5] == prev_all[:5]

        prev_head = sent_head
        prev_all = sent_all
        messages.append({"role": "assistant", "content": f"ok {turn}"})

    # Verify unlabeled fallback: pins the first image of Turn 0 when no camera/head hint exists.
    unlabeled = [
        {"role": "user", "content": [text_part(f"u{i}"), image_part(rgb), image_part(rgb)]}
        for i in range(4)
    ]
    sent_unlabeled = to_openai(unlabeled, max_image_messages=1, pin_initial_images="head")
    assert [p["type"] for p in sent_unlabeled[0]["content"]] == ["text", "image_url", "text"]
    assert [p["type"] for p in sent_unlabeled[3]["content"]] == ["text", "image_url", "image_url"]


@pytest.mark.parametrize("api_style", ["chat", "responses"])
def test_pin_initial_images_413_priority_and_strict_shrink(monkeypatch, api_style: str) -> None:
    """Under repeated 413 halving, latest turn > pinned Turn-0 head > rolling turns, strictly shrinking to 1."""
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    msgs = [
        {
            "role": "user",
            "content": [
                text_part(f"turn {i}"),
                image_part(rgb, frame=f"{i:04d}_cam_head.png", camera="cam_head"),
                image_part(rgb, frame=f"{i:04d}_cam_left_wrist.png", camera="cam_left_wrist"),
                image_part(rgb, frame=f"{i:04d}_cam_right_wrist.png", camera="cam_right_wrist"),
            ],
        }
        for i in range(12)
    ]

    client = LLMClient(
        LLMConfig(
            model="test-model",
            api_style=api_style,
            max_image_messages=4,
            image_evict_batch=1,
            pin_initial_images="head",
            api_key="test",
        )
    )

    sent_counts: list[int] = []
    t0_has_img: list[bool] = []
    last_img_counts: list[int] = []

    def _inspect(items, img_type: str):
        total = sum(
            1
            for m in items
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == img_type
        )
        t0_img = any(
            isinstance(p, dict) and p.get("type") == img_type for p in items[0].get("content", [])
        )
        last_imgs = sum(
            1 for p in items[-1].get("content", []) if isinstance(p, dict) and p.get("type") == img_type
        )
        sent_counts.append(total)
        t0_has_img.append(t0_img)
        last_img_counts.append(last_imgs)

    if api_style == "chat":
        def _fake_chat(**kw):
            _inspect(kw["messages"], "image_url")
            if len(sent_counts) < 2:
                raise RuntimeError("Error code: 413 - payload too large")
            return SimpleNamespace(
                model="test-model",
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        monkeypatch.setattr(client._client.chat.completions, "create", _fake_chat)
    else:
        def _fake_responses(**kw):
            _inspect(kw["input"], "input_image")
            if len(sent_counts) < 2:
                raise RuntimeError("Error code: 413 - payload too large")
            return SimpleNamespace(
                model="test-model",
                output=[],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

        monkeypatch.setattr(client._client.responses, "create", _fake_responses)

    # First attempt sends 13 (1 pinned Turn-0 head + 4*3 rolling), 413 halves to 6 (latest 3 + pinned 1 + 2 rolling).
    client.chat(msgs)
    assert sent_counts == [13, 6]
    assert t0_has_img == [True, True]
    assert last_img_counts == [3, 3]
    assert client.max_images == 6

    # Further hard cap down to 3 and 1 yields pinned Turn-0 cleanly in favor of latest observation.
    sent_3 = to_openai(msgs, max_image_messages=4, max_images=3, pin_initial_images="head")
    assert not any(p["type"] == "image_url" for p in sent_3[0]["content"])
    assert sum(1 for p in sent_3[-1]["content"] if p["type"] == "image_url") == 3
    sent_1 = to_openai(msgs, max_image_messages=4, max_images=1, pin_initial_images="head")
    assert sum(1 for p in sent_1[-1]["content"] if p["type"] == "image_url") == 1


def test_pin_initial_images_validation_and_explicit_pin():
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="pin_initial_images"):
        LLMClient(LLMConfig(model="m", pin_initial_images="bogus", api_key="k"))

    msgs = [
        {"role": "user", "content": [text_part("t0"), image_part(rgb, camera="cam_head")]},
        {"role": "user", "content": [text_part("t1"), image_part(rgb, camera="cam_head", pinned=True)]},
        {"role": "user", "content": [text_part("t2"), image_part(rgb, camera="cam_head")]},
        {"role": "user", "content": [text_part("t3"), image_part(rgb, camera="cam_head")]},
    ]
    sent = to_openai(msgs, max_image_messages=1, pin_initial_images="head")
    assert [any(p["type"] == "image_url" for p in m["content"]) for m in sent] == [True, True, False, True]


def test_tight_max_images_preserves_overview_camera_over_wrists():
    """When max_images <= 2, keep overview camera (cam_head / agentview) instead of trailing wrist cameras."""
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    msgs = [
        {
            "role": "user",
            "content": [
                text_part("turn 0"),
                image_part(rgb, frame="0000_cam_head.png", camera="cam_head"),
                image_part(rgb, frame="0001_cam_left_wrist.png", camera="cam_left_wrist"),
                image_part(rgb, frame="0002_cam_right_wrist.png", camera="cam_right_wrist"),
            ],
        }
    ]
    sent_1 = to_openai(msgs, max_images=1, policy=ContextPolicy(pin_initial_images="head"))
    assert [p["type"] for p in sent_1[0]["content"]] == ["text", "image_url", "text", "text"]

    sent_2 = to_openai(msgs, max_images=2, policy=ContextPolicy(pin_initial_images="none"))
    assert [p["type"] for p in sent_2[0]["content"]] == ["text", "image_url", "image_url", "text"]

    # Cross-embodiment overview detection (LIBERO agentview placed after wrist camera).
    libero_msgs = [
        {
            "role": "user",
            "content": [
                text_part("obs"),
                image_part(rgb, frame="dir_head/0000_eye_in_hand.png", camera="eye_in_hand"),
                image_part(rgb, frame="0001_agentview.png", camera="agentview"),
            ],
        }
    ]
    sent_lib = to_openai(libero_msgs, max_images=1, policy=ContextPolicy(pin_initial_images="head"))
    assert [p["type"] for p in sent_lib[0]["content"]] == ["text", "text", "image_url"]


@pytest.mark.parametrize("api_style", ["chat", "responses"])
def test_multistep_413_retry_loop_shrinks_until_success(monkeypatch, api_style: str) -> None:
    """Multiple consecutive 413 responses keep halving until under the gateway image cap."""
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    msgs = [
        {
            "role": "user",
            "content": [
                text_part(f"turn {i}"),
                image_part(rgb, camera="cam_head"),
                image_part(rgb, camera="cam_left_wrist"),
                image_part(rgb, camera="cam_right_wrist"),
            ],
        }
        for i in range(10)
    ]
    client = LLMClient(
        LLMConfig(
            model="test-model",
            api_style=api_style,
            max_image_messages=7,
            image_evict_batch=4,
            pin_initial_images="head",
            api_key="test",
        )
    )
    sent_counts: list[int] = []

    def _count(items, img_type: str) -> int:
        return sum(
            1
            for m in items
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == img_type
        )

    if api_style == "chat":
        def _fake(**kw):
            n = _count(kw["messages"], "image_url")
            sent_counts.append(n)
            if n > 8:
                raise RuntimeError("Error code: 413 - payload too large")
            return SimpleNamespace(
                model="test-model",
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        monkeypatch.setattr(client._client.chat.completions, "create", _fake)
    else:
        def _fake(**kw):
            n = _count(kw["input"], "input_image")
            sent_counts.append(n)
            if n > 8:
                raise RuntimeError("Error code: 413 - payload too large")
            return SimpleNamespace(
                model="test-model",
                output=[],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

        monkeypatch.setattr(client._client.responses, "create", _fake)

    client.chat(msgs)
    # 10 msgs with M=7, B=4 keeps last 6 turns (18 imgs) + 1 pinned Turn-0 head = 19 -> 9 -> 4.
    assert sent_counts == [19, 9, 4]
    assert client.max_images == 4


def test_context_policy_max_pinned_images_unlimited_and_prefix_stable():
    """Default max_pinned_images=0 does not truncate multi-camera 'all'; positive cap keeps earliest pins."""
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    five_cam = [
        {"role": "user", "content": [text_part("t0")] + [image_part(rgb, camera=f"cam_{k}") for k in range(5)]},
        {"role": "user", "content": [text_part("t1"), image_part(rgb, camera="cam_0")]},
        {"role": "user", "content": [text_part("t2"), image_part(rgb, camera="cam_0")]},
    ]
    sent_all = to_openai(five_cam, policy=ContextPolicy(max_image_messages=1, pin_initial_images="all"))
    assert sum(1 for p in sent_all[0]["content"] if p["type"] == "image_url") == 5

    # Prefix-stable cap on explicit pins: earlier pinned frames stay pinned when later pins exceed budget.
    pin_msgs = [
        {"role": "user", "content": [text_part("t0"), image_part(rgb, camera="cam_head")]},
        {"role": "user", "content": [text_part("t1"), image_part(rgb, camera="cam_head", pinned=True)]},
        {"role": "user", "content": [text_part("t2"), image_part(rgb, camera="cam_head", pinned=True)]},
        {"role": "user", "content": [text_part("t3"), image_part(rgb, camera="cam_head")]},
    ]
    pol = ContextPolicy(max_image_messages=1, pin_initial_images="head", max_pinned_images=2)
    sent = to_openai(pin_msgs, policy=pol)
    assert [any(p["type"] == "image_url" for p in m["content"]) for m in sent] == [True, True, False, True]

    # Responses API obeys the same ContextPolicy batch eviction & pinning.
    _, resp_items = to_responses_input(pin_msgs, policy=pol)
    assert [any(p["type"] == "input_image" for p in m["content"]) for m in resp_items] == [True, True, False, True]


def test_for_transcript_preserves_optional_camera_and_pinned():
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    msg = {
        "role": "user",
        "content": [
            image_part(rgb, frame="a.png"),
            image_part(rgb, frame="b.png", camera="cam_head", pinned=True),
        ],
    }
    logged = for_transcript(msg)
    assert logged["content"][0] == {"type": "image", "frame": "a.png"}
    assert logged["content"][1] == {"type": "image", "frame": "b.png", "camera": "cam_head", "pinned": True}


def test_tool_call_planner_distinguishes_env_done_from_budget(tmp_path):
    """Early environment termination (obs.done=True with remaining budget) reports end_reason='env_done'."""
    class EarlyDoneEmbodiment(FakeEmbodiment):
        def move_to(self, pos, quat, gripper, budget, **kwargs):
            res = super().move_to(pos, quat, gripper, budget, **kwargs)
            return MoveResult("env_done", res.executed)

        def observe(self, *, depth=True):
            obs = super().observe(depth=depth)
            if obs.steps > 0:
                obs.done = True
            return obs

    llm = ScriptedLLM([
        {
            "content": "",
            "tool_calls": [
                call("move_to", xyz=[0.0, 0.3, 0.4]),
            ],
        }
    ])
    emb = EarlyDoneEmbodiment(step_limit=100, steps_per_move=10)
    result = ToolCallPlanner(llm, max_turns=5).run(emb, SPEC, Recorder(tmp_path))
    assert not result.success
    assert result.end_reason == "env_done"
    assert result.steps == 10

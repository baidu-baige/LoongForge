# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual planner with fake model endpoints and no simulator or weights."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from examples.embodied.hier_distill.native.eval_server import tool_reply
from examples.embodied.hier_distill.native.evaluate import compare, run, validate_trace
from loongforge.embodied.agent.unit_tests.test_hier_vla import JointRobot, chunk


def test_closed_loop(tmp_path):
    out = tmp_path / "base"
    sys1 = Mock(metadata={"side": "sys1", "config": "arx_x5"})
    sys2 = Mock(metadata={"side": "sys2", "model": "qwen", "max_pixels": 50176})
    sys1.request.return_value = dict(ok=True, data=dict(actions=chunk(length=50)))
    reply = tool_reply('<tool_call>{"name":"vla_act","arguments":{"max_steps":20}}</tool_call>', 2)
    sys2.request.return_value = dict(ok=True, data=dict(reply=reply, prompt_tokens=12, completion_tokens=8))
    args = SimpleNamespace(
        tasks="stack_bowls",
        episodes=1,
        sys1_port=1,
        sys2_port=2,
        sam3_url=None,
        robodojo_root=None,
        device_id=0,
        out=out,
    )
    with (
        patch("loongforge.embodied.eval.transport.client.PolicyClient", side_effect=[sys1, sys2]),
        patch(
            "loongforge.embodied.agent.embodiments.robodojo.env.RoboDojoEmbodiment", return_value=JointRobot(limit=11)
        ),
    ):
        run(args)
    assert sys2.request.call_count == 1
    assert sys1.request.call_count == 2
    payload = sys1.request.call_args.args[1]
    assert payload["state"].shape == (14,)
    assert len(payload["images"]) == 3
    assert payload["instruction"] == "stack the bowls"
    assert compare([out])[0]["wins"] == 0
    assert json.loads((out / "results.jsonl").read_text())["steps"] == 11


def test_reply():
    assert tool_reply("no tool call", 1)["tool_calls"] == []
    assert tool_reply('{"name":"move_eef","arguments":null}', 1)["tool_calls"] == []
    response = tool_reply('{"name":"locate","arguments":"{}"}', 1)
    assert response["tool_calls"][0]["name"] == "locate"


def make_run(path, *rows):
    path.mkdir()
    (path / "config.json").write_text(json.dumps(dict(spec=dict(tasks=["stack_bowls"], episodes=2))))
    (path / "results.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    return path


def case(idx, score):
    return dict(
        task="stack_bowls",
        suite="generalization",
        init_idx=idx,
        instruction="stack the bowls",
        success=score == 1,
        score=score,
        error=None,
        steps=10,
        step_limit=100,
        llm_turns=3,
        end_reason="success" if score == 1 else "max_turns",
    )


def test_paired_results(tmp_path):
    base = make_run(tmp_path / "base", case(0, 1), case(1, 0.25))
    joint = make_run(tmp_path / "joint", case(1, 1), case(0, 0))
    first, second = compare([base, joint])
    assert first["mean_score"] == 62.5
    assert second["success_pct"] == 50
    assert second["gained"] == second["lost"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"error": "timeout"},
        {"score": float("nan")},
        {"success": True},
        {"step_limit": 11},
        {"instruction": "other"},
        {"init_idx": 0},
    ],
)
def test_invalid_pairs(tmp_path, change):
    base = make_run(tmp_path / "base", case(0, 1), case(1, 0.25))
    other = make_run(tmp_path / "joint", case(0, 1), dict(case(1, 0.25), **change))
    with pytest.raises(ValueError):
        compare([base, other])


def test_partial_run(tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        compare([make_run(tmp_path / "partial", case(0, 0))])


def test_unavailable_inference_is_not_a_policy_loss():
    row = dict(case(0, 0), tool_calls=1)
    call = dict(tool="vla_act", steps_before=0, steps_after=10)
    for result in [{"outcome": "policy_error"}, {"error": "segmentation service unavailable: timeout"}]:
        with pytest.raises(RuntimeError):
            validate_trace(row, [dict(call, result=result)])
    with pytest.raises(ValueError):
        validate_trace(row, [dict(call, result={}, steps_before=1)])
    assert validate_trace(row, [dict(call, result={"outcome": "contact_stall"})]) == 1


def test_empty_reply_can_be_rendered_on_retry():
    from pathlib import Path

    import torch
    from transformers.utils.chat_template_utils import render_jinja_template

    from examples.embodied.hier_distill.native.eval_server import Qwen

    template = Path(__file__).resolve().parents[3] / "loongforge/data/chat_templates/qwen3_vl_hf_training.jinja"

    def render(messages, **kwargs):
        texts, _ = render_jinja_template([messages], chat_template=template.read_text(), **kwargs)
        return texts[0]

    qwen = Qwen.__new__(Qwen)
    qwen.processor = Mock()
    qwen.processor.apply_chat_template.side_effect = render
    qwen.processor.return_value.input_ids = torch.tensor([[1]])
    qwen.processor.return_value.to.return_value = {}
    qwen.processor.tokenizer.decode.return_value = "<|im_end|>"
    qwen.model = Mock()
    qwen.model.generate.return_value = torch.tensor([[1, 2]])
    messages = [{"role": "user", "content": "Pick up the bowl"}]
    reply = qwen.predict_action(messages, [])["reply"]
    assert reply["content"] == "" and not reply["tool_calls"]
    messages.append({"role": "assistant", "content": reply["content"] or None})
    messages.append({"role": "user", "content": "Try again"})
    qwen.predict_action(messages, [])
    assert "<|im_start|>assistant\n<|im_end|>" in qwen.processor.call_args.kwargs["text"][0]


def test_unknown_policy_is_a_planner_mistake():
    from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset
    from loongforge.embodied.agent.unit_tests.test_hier_vla import SPEC

    robot = JointRobot()
    policy = Mock(model_type="pi05")
    tools = HierBimanualToolset(robot, robot.reset(SPEC), vla_policies=policy)
    result = tools.vla_act(policy="missing").data
    policy.predict.assert_not_called()
    row = dict(case(0, 0), steps=0, tool_calls=1)
    call = dict(tool="vla_act", steps_before=0, steps_after=0, result=result)
    assert validate_trace(row, [call]) == 1
    for change in (dict(rpc_calls=1), dict(message="unavailable"), dict(traceback="failure")):
        with pytest.raises(RuntimeError, match="Inference failure"):
            validate_trace(row, [dict(call, result=dict(result, **change))])

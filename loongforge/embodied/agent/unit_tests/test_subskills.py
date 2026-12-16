# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from loongforge.embodied.agent.rsi import loop, methods, skills, subskills
from loongforge.embodied.agent.rsi.experience import source_digest
from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM
from loongforge.embodied.agent.unit_tests.test_methods import PROCEDURE


def trace(skill_id=None, retained=True):
    return [
        {"api": "move", "steps": step, "skill": {"id": skill_id, "call": 1} if skill_id else None,
         "targets": targets, "result": {"executed_steps": 1, "outcome": "reached"},
         "measured": {"left_gripper": gap, "left_z": z}}
        for step, gap, z, targets in [
            (1, 1.0, 0.78, {"left_gripper": 1}),
            (2, 0.3, 0.78, {"left_gripper": 0}),
            (3, 0.3 if retained else 0, 0.86, {"left_z": 0.86}),
        ]
    ]


def test_physical_measurement_needs_real_motion_and_retained_grip():
    assert subskills.measured_lift(trace())
    assert not subskills.measured_lift(trace(retained=False))
    moves = trace()
    moves[-1]["measured"]["left_z"] = 0.78
    assert not subskills.measured_lift(moves)
    assert not subskills.measured_lift(trace()[1:])
    assert not subskills.measured_lift([])


def test_runtime_attributes_measured_moves_to_one_invocation(tmp_path):
    from loongforge.embodied.agent.core.recorder import Recorder
    from loongforge.embodied.agent.core.types import EpisodeSpec
    from loongforge.embodied.agent.planners.program import ProgramPlanner
    from loongforge.embodied.agent.rsi.attribute import collect
    from loongforge.embodied.agent.unit_tests.test_robodojo import FakeBimanualEmbodiment

    class ObstructedGrip(FakeBimanualEmbodiment):
        def move_arms(self, targets, max_steps=None):
            result = super().move_arms(targets, max_steps)
            self.grippers["right"] = max(0.3, self.grippers["right"])
            return result

    card = skills._card({
        "name": "skill_lift", "trigger": "lift", "limits": "table", "tags": "lift",
        "source": "def skill_lift(api):\n    api.move(right_gripper=0.0)\n"
                  "    api.move(right_z=0.97)\n    return True\n",
    })
    source, _ = skills.compose("def run(api):\n    skill_lift(api)\n    api.move(right_gripper=1.0)\n", [card])
    path = tmp_path / "driver.py"
    path.write_text(source)
    recorder = Recorder(tmp_path / "robodojo" / "stack_blocks" / "init0")
    result = ProgramPlanner(str(path)).run(ObstructedGrip(), EpisodeSpec("robodojo", "stack_blocks", 0), recorder)
    recorder.result(result.to_dict())
    episode, = collect(tmp_path, "robodojo", "stack_blocks", [0]).episodes
    assert subskills.observe(episode, source, card["id"])["arm"] == "right"
    assert subskills.observe(episode, source, "unrelated") is None
    assert not episode.success


@pytest.mark.parametrize("dev_hits,verify_hits,transfer_hits", [(2, 10, 5), (3, 7, 5), (3, 8, 3), (3, 8, 4)])
def test_measured_pipeline_without_whole_task_success(tmp_path, monkeypatch, dev_hits, verify_hits, transfer_hits):
    source = "def run(api):\n    api.move(left_gripper=0)\n"
    seed = tmp_path / "seed.py"
    seed.write_text(source)
    helper = {"name": "skill_lift_block", "trigger": "lift a block", "limits": "visible block", "tags": "block lift",
              "source": "def skill_lift_block(api):\n    api.move(left_z=0.86)\n    return True\n"}
    skill_id = skills._card(helper)["id"]
    driver = "def run(api):\n    skill_lift_block(api)\n"
    control = "def skill_lift_block(api):\n    return False\n\n" + driver
    replies = [json.dumps(helper), f"```python\n{driver}```", f"```python\n{control}```", json.dumps(PROCEDURE)]
    replies.extend([f"```python\n{source}```"] * 6)
    llm = ScriptedLLM([{"content": text} for text in replies])
    monkeypatch.setattr(loop, "LLMClient", lambda config: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    args = loop.build_parser().parse_args([
        "--task", "stack_blocks", "--model", "fake", "--seed-program", str(seed), "--max-asks", "0",
        "--out", str(tmp_path / "out"), "--dev", "0-2", "--rounds", "0",
        "--skill-library", str(tmp_path / "skills"), "--skill-verify", "3-12",
        "--transfer-task", "stack_blocks_random", "--transfer-layouts", "0-4",
        "--method-library", str(tmp_path / "methods"), "--method-verify", "5-9",
    ])
    current = loop.Loop(args)

    def episodes(program, layouts, directory, attempt, *args, task=None, **kwargs):
        text = program.read_text()
        tracked = "api.track_skill" in text
        hits = transfer_hits if task else verify_hits if tracked else dev_hits
        for i, layout in enumerate(layouts):
            out = directory / current.args.suite / (task or current.args.task) / f"init{layout}"
            out.mkdir(parents=True)
            (out / "program.py").write_text(text)
            rows = trace(skill_id if tracked else None, retained=i < hits)
            (out / "trace.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (out / "result.json").write_text(json.dumps({
                "success": False, "steps": 3, "score": 0.0, "end_reason": "finish",
                "program_sha": source_digest(text)[:12],
                "skill_calls": [{"id": skill_id, "outcome": "success"}] if tracked else [],
            }))

    monkeypatch.setattr(current, "_run_episodes", episodes)
    summary = current.run()
    result = summary["skills"]["discovery"]
    assert summary["best_dev"]["successes"] == 0
    assert len(summary["experience"]["records"]) == 1
    if dev_hits < 3:
        assert result["status"] == "skipped"
        return
    assert result["assessment"]["passes"] == verify_hits
    if verify_hits < 8:
        assert result["status"] == "refuted"
        assert not list((tmp_path / "skills").glob("*.json"))
        return
    assert result["status"] == "published"
    card, = current.skill_library.retrieve("block", task="other", reserved=[], limit=1)
    with pytest.raises(ValueError, match="transfer"):
        methods.project(card)
    assert result["transfer"]["passed"] == (transfer_hits >= 4)
    if transfer_hits < 4:
        assert not list((tmp_path / "methods").rglob("*.md"))
        return
    assert len(result["method_test"]) == 3
    assert current.method_library.retrieve("block", "stack_blocks_random", [0], 1) == []
    method, = current.method_library.retrieve("block", "stack_blocks_random", [5], 1)
    assert method["skill_id"] == skill_id
    for arm in ("control", "method"):
        prompt = (current.out / "method_test" / f"pair1_{arm}" / "prompt.txt").read_text()
        assert (method["id"] in prompt) == (arm == "method")
        assert helper["source"] not in prompt

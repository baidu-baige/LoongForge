# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from loongforge.embodied.agent.rsi import knowledge, loop
from loongforge.embodied.agent.rsi.experience import source_digest
from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM

SOURCE = 'def run(api):\n    api.log("private source")\n    api.move(left_z=0.9)\n'
PATTERN = dict(
    topic="grasp",
    name="Lift block",
    trigger="visible block",
    steps="lift then observe",
    why="check grip",
    limits="clear table",
    failure_recovery="reobserve",
    tags="lift block stack",
    start=3,
    end=3,
)


@pytest.mark.parametrize("changes", [{"topic": "../escape"}, {"start": 0}, {"end": 40}, {"name": "```"}])
def test_invalid_entry(changes):
    with pytest.raises(ValueError):
        knowledge.candidate({**PATTERN, **changes}, SOURCE)


def test_feedback_is_scoped_to_visible_entries():
    assert knowledge.grades(
        "KNOWLEDGE: x useful observed\nKNOWLEDGE: y wrong invalid\n```python\nKNOWLEDGE: x wrong fabricated", ["x"]
    ) == {"x": {"grade": "useful", "reason": "observed"}}
    assert knowledge.render_prompt([knowledge.candidate(PATTERN, SOURCE)], 10) == ("", [])


@pytest.mark.parametrize("transfer", [False, True])
def test_independent_knowledge_round_trip(tmp_path, monkeypatch, transfer):
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    library = tmp_path / "lib"
    raw = [PATTERN, {**PATTERN, "topic": "recovery", "name": "Retry"}]
    first, second = [knowledge.candidate(x, SOURCE)["id"] for x in raw]

    def answer(k):
        return {
            "content": f"PLAN: apply pattern\nKNOWLEDGE: {k} useful lift\n```python\ndef run(api):\n    api.move(left_z=0.9)\n```"
        }

    replies = [{"content": json.dumps(raw)}, answer(first)]
    if transfer:
        replies.extend([{"content": f"```python\n{SOURCE}```"}, answer(first)])
    llm = ScriptedLLM(replies + [answer(second), answer(second), answer(first)])
    monkeypatch.setattr(loop, "LLMClient", lambda config: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def episodes(self, program, layouts, directory, attempt, *args, **kwargs):
        text = program.read_text()
        hits = 3 if "candidate_2" in str(directory) else 4
        if "knowledge_verification" not in directory.parts:
            hits = 5 if transfer and directory.name == "v001" else 6
        if "transfer" in directory.parts:
            assert kwargs["task"] == "stack_blocks_random"
            assert layouts == list(range(10))
            hits = 6 if directory.name == "control" else 8
        if "knowledge_verification" in str(directory):
            assert kwargs["no_help"]
        for i, layout in enumerate(layouts):
            out = directory / self.args.suite / kwargs.get("task", self.args.task) / f"init{layout}"
            out.mkdir(parents=True)
            (out / "program.py").write_text(text)
            (out / "result.json").write_text(
                json.dumps(
                    {
                        "success": i < hits,
                        "steps": 3,
                        "score": float(i < hits),
                        "end_reason": "success" if i < hits else "finish",
                        "program_sha": source_digest(text)[:12],
                    }
                )
            )

    monkeypatch.setattr(loop.Loop, "_run_episodes", episodes)

    def build(task, *args):
        return loop.Loop(
            loop.build_parser().parse_args(
                [
                    "--task",
                    task,
                    "--model",
                    "fake",
                    "--rounds",
                    "0",
                    "--dev",
                    "0-9",
                    "--holdout",
                    "19",
                    "--out",
                    str(tmp_path / task),
                    "--knowledge-library",
                    str(library),
                    "--max-asks",
                    "0",
                    *args,
                ]
            )
        )

    with pytest.raises(SystemExit):
        build("bad", "--knowledge-verify", "5-9")
    args = ["--seed-program", str(seed), "--knowledge-verify", "10-14"]
    with pytest.raises(SystemExit, match="ten distinct"):
        build("short", *args, "--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-8,8")
    if transfer:
        args.extend(["--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-9"])
    if transfer:
        args.append("--until-knowledge")
        program = {"content": f"```python\n{SOURCE}```"}
        llm = ScriptedLLM([program, {"content": "[]"}, program, {"content": json.dumps(raw)},
                           answer(first), program, answer(first), answer(first)])
    source = build("stack_blocks", *args)
    summary = source.run()
    root = source.out / "knowledge_verification"
    if transfer:
        cycles = [json.loads(line) for line in (source.out / "knowledge_cycles.jsonl").read_text().splitlines()]
        assert len(cycles) == 3 and cycles[0]["results"][0]["status"] == "skipped"
        assert cycles[1]["results"] == [] and cycles[2]["results"][0]["status"] == "published"
        assert summary["rounds_done"] == 2
        root = root / "cycle_0003"
    gate = json.loads((root / "extraction_gate.json").read_text())
    assert gate["passed"] and gate["rate"] == 0.6
    results = summary["knowledge"]["discovery"]
    assert [x["status"] for x in results] == (["published"] if transfer else ["published", "refuted"])
    if transfer:
        pair = results[0]["transfer"]
        assert pair["control"]["judged"] == pair["knowledge"]["judged"] == 10
        assert pair["gained"] == [6, 7] and pair["lost"] == [] and pair["delta_pp"] == 20
        assert not source.knowledge_library.retrieve("block", "stack_blocks_random", [9], 3)
    else:
        assert len(results[1]["attempts"]) == 2
    assert "private source" not in (root / "candidate_1/attempt1/prompt.txt").read_text()
    (path,) = library.rglob("*.md")
    assert "api.move(left_z=0.9)" in path.read_text()
    assert not source.knowledge_library.retrieve("block", "stack_blocks", [14], 3)
    assert not knowledge.KnowledgeLibrary(library, {}).retrieve("block", "other", [], 3)
    target = build("stack_bowls")
    result = target.run()
    assert result["knowledge"]["retrieved"][0]["origin"]["task"] == "stack_blocks"
    assert result["knowledge"]["reported_by_version"]["1"]["grades"][first]["grade"] == "useful"
    assert "track_skill" not in target.program_path(1).read_text()
    path.write_text(path.read_text() + "tampered")
    assert not source.knowledge_library.retrieve("block", "other", [], 3)


@pytest.mark.parametrize("count,hits", [(9, 9), (10, 5), (11, 6)])
def test_insufficient_development_skips_extraction(tmp_path, count, hits):
    from loongforge.embodied.agent.rsi.attribute import collect

    current = loop.Loop(loop.build_parser().parse_args([
        "--task", "stack_blocks", "--model", "fake", "--dev", f"0-{count-1}",
        "--knowledge-verify", "15-19", "--knowledge-library", str(tmp_path / "library"),
        "--out", str(tmp_path / "run"),
    ]))
    current.program_path(1).write_text(SOURCE)
    for i in current.split.dev:
        folder = tmp_path / "robodojo" / "stack_blocks" / f"init{i}"
        folder.mkdir(parents=True)
        (folder / "program.py").write_text(SOURCE)
        (folder / "result.json").write_text(json.dumps({
            "success": i < hits, "end_reason": "finish", "steps": 1, "program_sha": source_digest(SOURCE)[:12],
        }))
    report = collect(tmp_path, "robodojo", "stack_blocks", current.split.dev)
    result, = knowledge.discover(current, 1, report)
    assert result["status"] == "skipped" and not result["gate"]["passed"]
    assert not (current.out / "knowledge_verification/prompt.json").exists()

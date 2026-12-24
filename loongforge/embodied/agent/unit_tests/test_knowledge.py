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


@pytest.mark.parametrize("gap,height,help_calls", [(0.5, 0.9, 0), (0.3, 0.82, 0), (0.3, 0.9, 1)])
def test_unreliable_lift_is_not_evidence(tmp_path, gap, height, help_calls):
    from types import SimpleNamespace

    episode = SimpleNamespace(directory=tmp_path, valid=True, help_calls=help_calls, steps=2, layout=1)
    moves = [
        dict(
            api="move",
            result={"executed_steps": 1},
            targets={"left_gripper": 0},
            before={"left_gripper": before},
            measured={"left_gripper": opening, "left_z": z},
            steps=step,
        )
        for step, before, opening, z in [(1, 1, 0.3, 0.8), (2, 0.3, gap, height)]
    ]
    (tmp_path / "trace.jsonl").write_text("\n".join(map(json.dumps, moves)))
    assert knowledge.measured_lift(episode) is None


@pytest.mark.parametrize("transfer,partial", [(False, False), (True, False), (False, True)])
def test_independent_knowledge_round_trip(tmp_path, monkeypatch, transfer, partial):
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    library = tmp_path / "lib"
    raw = [PATTERN, {**PATTERN, "topic": "recovery", "name": "Retry"}]
    first, second = [knowledge.candidate(x, SOURCE)["id"] for x in raw]

    def answer(k):
        return {
            "content": f"PLAN: apply pattern\nKNOWLEDGE: {k} wrong premature\n```python\ndef run(api):\n    api.move(left_z=0.9)\n```"
        }

    def reviewed(k):
        return {"content": f"KNOWLEDGE: {k} useful lift observed in first layout"}

    replies = [{"content": json.dumps(raw)}, answer(first), reviewed(first)]
    if not partial:
        replies += [answer(second), reviewed(second)] * 2
    llm = ScriptedLLM(replies + [answer(first), reviewed(first)])
    monkeypatch.setattr(loop, "LLMClient", lambda config: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def episodes(self, program, layouts, directory, attempt, *args, **kwargs):
        text = program.read_text()
        hits = 3 if "candidate_2" in str(directory) else 4
        if "knowledge_verification" not in directory.parts:
            hits = 5 if transfer and directory.name == "v001" else 6
            if partial:
                hits = 0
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
            if partial and (i < 3 or "knowledge_verification" in directory.parts):
                moves = [
                    dict(
                        api="move",
                        result={"executed_steps": 1},
                        targets={"left_gripper": 0},
                        before={"left_gripper": gap},
                        measured={"left_gripper": 0.3, "left_z": z},
                        steps=step,
                    )
                    for step, gap, z in [(1, 1, 0.8), (2, 0.3, 0.9)]
                ]
                (out / "trace.jsonl").write_text("\n".join(map(json.dumps, moves)))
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
        llm = ScriptedLLM(
            [
                program,
                {"content": "[]"},
                program,
                {"content": json.dumps(raw)},
                answer(first),
                reviewed(first),
                program,
                answer(first),
                reviewed(first),
                answer(first),
                reviewed(first),
            ]
        )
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
    assert gate["passed"] and gate["rate"] == (0 if partial else 0.6)
    results = summary["knowledge"]["discovery"]
    assert results[0]["status"] == "published"
    assert "results" in (root / "candidate_1/attempt1/review_prompt.json").read_text()
    if transfer:
        pair = results[0]["transfer"]
        assert pair["control"]["judged"] == pair["knowledge"]["judged"] == 10
        assert pair["gained"] == [6, 7] and pair["lost"] == [] and pair["delta_pp"] == 20
        assert not source.knowledge_library.retrieve("block", "stack_blocks_random", [9], 3)
    elif partial:
        assert len(gate["measured_lifts"]) == 3 and gate["mode"] == "grasp_lift"
        assert len(results[0]["attempts"][0]["measured_lifts"]) == 4
        assert results[1]["status"] == "void"
    else:
        assert results[1]["status"] == "refuted"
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


def test_process_score_milestone_round_trip(tmp_path, monkeypatch):
    """Zero whole-task successes with repeatable 0.15 process score publishes & transfers sub-skill."""
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    library = tmp_path / "lib"
    sub_pattern = {**PATTERN, "topic": "manipulation", "name": "Stack first pair", "tags": "bowl block stack pair"}
    refuted_pattern = {**PATTERN, "topic": "recovery", "name": "Weak retry", "tags": "bowl block retry"}
    raw = [sub_pattern, refuted_pattern]
    first, second = [knowledge.candidate(x, SOURCE)["id"] for x in raw]

    def answer(k):
        return {"content": f"PLAN: stack first pair\n```python\ndef run(api):\n    api.move(left_z=0.9)\n```"}

    def reviewed(k):
        return {"content": f"KNOWLEDGE: {k} useful reached 0.15 stage-1 stack on four layouts"}

    replies = [
        {"content": json.dumps(raw)},
        answer(first),
        reviewed(first),
        answer(second),
        reviewed(second),
        answer(second),
        reviewed(second),
        answer(first),
        reviewed(first),
    ]
    llm = ScriptedLLM(replies)
    monkeypatch.setattr(loop, "LLMClient", lambda config: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def episodes(self, program, layouts, directory, attempt, *args, **kwargs):
        text = program.read_text()
        # Dev: 0 whole-task successes, 5/10 layouts earn 0.15 official process score.
        # Verify candidate_1: 0 whole-task successes, 4/5 layouts earn 0.15.
        # Verify candidate_2: 0 whole-task successes, only 3/5 earn 0.15 -> refuted.
        milestone_hits = 5
        if "knowledge_verification" in str(directory):
            assert kwargs["no_help"]
            milestone_hits = 3 if "candidate_2" in str(directory) else 4
        for i, layout in enumerate(layouts):
            out = directory / self.args.suite / kwargs.get("task", self.args.task) / f"init{layout}"
            out.mkdir(parents=True)
            (out / "program.py").write_text(text)
            (out / "result.json").write_text(
                json.dumps(
                    {
                        "success": False,
                        "steps": 12,
                        "score": 0.15 if i < milestone_hits else 0.0,
                        "end_reason": "finish",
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

    source = build("stack_blocks", "--seed-program", str(seed), "--knowledge-verify", "10-14")
    summary = source.run()
    root = source.out / "knowledge_verification"
    gate = json.loads((root / "extraction_gate.json").read_text())
    assert gate["passed"] and gate["mode"] == "process_score"
    assert gate["rate"] == 0.0 and gate["milestone_score"] == 0.15
    assert len(gate["milestone_layouts"]) == 5

    results = summary["knowledge"]["discovery"]
    assert [r["status"] for r in results] == ["published", "refuted"]
    assert len(results[0]["attempts"][0]["milestone_layouts"]) == 4
    assert len(results[1]["attempts"]) == 2

    (md_path,) = library.rglob("*.md")
    doc_text = md_path.read_text()
    assert "reached process score >= 0.15" in doc_text

    # Downstream target task retrieves the verified process-score sub-skill and shows verified_milestone_score
    target = build("stack_bowls")
    assert len(target.knowledge) == 1
    assert target.knowledge[0]["verification_mode"] == "process_score"
    assert target.knowledge[0]["milestone_score"] == 0.15
    prompt_text, shown_ids = knowledge.render_prompt(target.knowledge)
    assert '"verified_milestone_score": 0.15' in prompt_text and shown_ids == [first]
    target_summary = target.run()
    assert target_summary["knowledge"]["reported_by_version"]["1"]["grades"][first]["grade"] == "useful"


@pytest.mark.parametrize("count,hits", [(9, 9), (10, 5), (11, 6)])
def test_insufficient_development_skips_extraction(tmp_path, count, hits):
    from loongforge.embodied.agent.rsi.attribute import collect

    current = loop.Loop(
        loop.build_parser().parse_args(
            [
                "--task",
                "stack_blocks",
                "--model",
                "fake",
                "--dev",
                f"0-{count-1}",
                "--knowledge-verify",
                "15-19",
                "--knowledge-library",
                str(tmp_path / "library"),
                "--out",
                str(tmp_path / "run"),
            ]
        )
    )
    current.program_path(1).write_text(SOURCE)
    for i in current.split.dev:
        folder = tmp_path / "robodojo" / "stack_blocks" / f"init{i}"
        folder.mkdir(parents=True)
        (folder / "program.py").write_text(SOURCE)
        (folder / "result.json").write_text(
            json.dumps(
                {
                    "success": i < hits,
                    "end_reason": "finish",
                    "steps": 1,
                    "program_sha": source_digest(SOURCE)[:12],
                }
            )
        )
    report = collect(tmp_path, "robodojo", "stack_blocks", current.split.dev)
    (result,) = knowledge.discover(current, 1, report)
    assert result["status"] == "skipped" and not result["gate"]["passed"]
    assert not (current.out / "knowledge_verification/prompt.json").exists()


def test_review_feedback_context_and_startup_timeout_annotation():
    from loongforge.embodied.agent.rsi import attribute

    entry = knowledge.candidate(PATTERN, SOURCE)
    kid = entry["id"]
    ctx = knowledge.review_feedback_context(
        {"grades": {kid: {"grade": "not-applicable", "reason": "dropped post-release locate"}}},
        [entry],
        version=2,
    )
    assert "CURRENT BEST (v002)" in ctx
    assert "not-applicable" in ctx and "Restore and preserve" in ctx

    ctx_useful = knowledge.review_feedback_context(
        {"grades": {kid: {"grade": "useful", "reason": "confirmed occluded placement"}}},
        [entry],
        version=2,
    )
    assert "preserve its mechanism" in ctx_useful

    startup = attribute.EpisodeReport(
        layout=0, success=False, end_reason="timeout", steps=0, stdout="",
        record={"api_calls": {"state": 1}}, error="program exceeded its wall-clock limit",
    )
    real_fail = attribute.EpisodeReport(
        layout=1, success=False, end_reason="finish", steps=120, stdout="moved arm",
        record={"api_calls": {"state": 20, "locate": 2, "move": 15}},
    )
    assert attribute.is_startup_timeout(startup)
    assert not attribute.is_startup_timeout(real_fail)
    assert "simulator startup timeout" in startup.line()
    report = attribute.VersionReport(1, [startup, real_fail])
    detailed = attribute.detailed_episodes(report, max_detailed=1)
    assert [e.layout for e in detailed] == [1]


def test_write_version_injects_knowledge_review_feedback(tmp_path, monkeypatch):
    from loongforge.embodied.agent.rsi import attribute

    entry = knowledge.candidate(PATTERN, SOURCE)
    entry.setdefault("exposure", {})
    kid = entry["id"]
    llm = ScriptedLLM([{"content": "PLAN: restore pattern\n```python\ndef run(api):\n    api.move(left_z=0.9)\n```"}])
    monkeypatch.setattr(loop, "LLMClient", lambda config: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    current = loop.Loop(
        loop.build_parser().parse_args(
            [
                "--task", "stack_blocks_random",
                "--out", str(tmp_path / "run"),
                "--model", "fake", "--base-url", "http://127.0.0.1:1", "--rounds", "2",
                "--dev", "0",
                "--holdout", "1",
                "--no-images",
            ]
        )
    )
    current.knowledge = [entry]
    current.program_path(1).write_text(SOURCE)
    current.knowledge_uses["1"] = {
        "shown": [kid],
        "grades": {kid: {"grade": "not-applicable", "reason": "dropped post-release locate"}},
    }
    report = attribute.VersionReport(
        1,
        [attribute.EpisodeReport(layout=0, success=False, end_reason="finish", score=0.06, steps=50)],
    )
    current.write_version(2, best_version=1, best_report=report, rejected=[])
    prompt_text = (current.out / "evolve" / "v002_prompt.txt").read_text()
    assert "POST-EXECUTION KNOWLEDGE REVIEW OF CURRENT BEST (v001)" in prompt_text
    assert "Restore and preserve" in prompt_text



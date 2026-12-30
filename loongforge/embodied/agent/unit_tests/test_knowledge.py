# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
import json
import re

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
STAGE = dict(stage="first block stacked on second", remaining="third block not yet stacked")


@pytest.mark.parametrize("changes", [{"topic": "../escape"}, {"start": 0}, {"end": 40}, {"name": "```"}])
def test_invalid_entry(changes):
    with pytest.raises(ValueError):
        knowledge.candidate({**PATTERN, **changes}, SOURCE)


def test_feedback_is_scoped_to_visible_entries():
    assert knowledge.grades(
        "KNOWLEDGE: x useful observed\nKNOWLEDGE: y wrong invalid\n```python\nKNOWLEDGE: x wrong fabricated", ["x"]
    ) == {"x": {"grade": "useful", "reason": "observed"}}
    assert knowledge.render_prompt([knowledge.candidate(PATTERN, SOURCE)], 10) == ("", [])


def test_candidate_accepts_decimal_string_source_lines():
    assert knowledge.candidate({**PATTERN, "start": "3", "end": "3"}, SOURCE)["code"] == 'api.move(left_z=0.9)'


def test_subskill_candidate_requires_stage_fields():
    task_card = knowledge.candidate(PATTERN, SOURCE)
    assert task_card["id"] == knowledge.source_digest(
        knowledge._json({k: task_card[k] for k in (*knowledge.FIELDS, "code")})
    ), "whole-task identity must stay compatible with existing libraries"
    with pytest.raises(ValueError, match="stage"):
        knowledge.candidate(PATTERN, SOURCE, 0.15)
    with pytest.raises(ValueError, match="milestone"):
        knowledge.candidate({**PATTERN, **STAGE}, SOURCE, 1.0)
    sub = knowledge.candidate({**PATTERN, **STAGE}, SOURCE, 0.15)
    assert sub["kind"] == "subskill" and sub["milestone_score"] == 0.15 and sub["stage"] == STAGE["stage"]
    assert sub["id"] != task_card["id"]
    assert knowledge.candidate({**PATTERN, **STAGE}, SOURCE, 0.3)["id"] != sub["id"]
    assert "## Stage (sub-skill, process score >= 0.15)" in knowledge.body(sub)
    assert "stage" not in task_card and "## Stage" not in knowledge.body(task_card)


class RoutedLLM:
    """Answers by prompt type so nested target runs need no fixed reply order."""

    def __init__(self, proposals):
        self.proposals = proposals
        self.usage = ScriptedLLM([]).usage
        self.config = ScriptedLLM([]).config
        self.programs = 0

    def chat(self, messages, tools=None):
        self.usage.calls += 1
        system = messages[0]["content"] if messages[0]["role"] == "system" else ""
        if system.startswith("Extract up to three"):
            return {"content": json.dumps(self.proposals), "reasoning": None, "tool_calls": []}
        if system.startswith("Review executed robot code"):
            payload = json.loads(messages[1]["content"][0]["text"])
            ids = re.findall(r'"id": "([0-9a-f]{64})"', payload["patterns"])
            text = "\n".join(f"KNOWLEDGE: {k} useful pattern adopted and observed in layout 0" for k in ids)
            return {"content": text, "reasoning": None, "tool_calls": []}
        self.programs += 1
        program = "PLAN: apply pattern\n```python\ndef run(api):\n    api.move(left_z=0.9)\n```"
        return {"content": program, "reasoning": None, "tool_calls": []}


# Successes per version of the target arms (10 layouts, rate 0.6): control reaches 6/10 in round 3,
# candidate 1 in round 1, candidate 2 follows the control curve.
CONTROL_HITS = [2, 3, 4, 6, 6, 6]
FASTER_HITS = [4, 7, 8, 8, 8, 8]


@pytest.mark.parametrize("mode", ["no_transfer", "transfer", "until"])
def test_whole_task_knowledge_needs_faster_iterative_target(tmp_path, monkeypatch, mode):
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    library = tmp_path / "lib"
    raw = [PATTERN, {**PATTERN, "topic": "recovery", "name": "Retry"}]
    first, second = [knowledge.candidate(x, SOURCE)["id"] for x in raw]
    llm = RoutedLLM(raw)
    monkeypatch.setattr(loop, "LLMClient", lambda config: llm)
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def episodes(self, program, layouts, directory, attempt, cap=0, **kwargs):
        text = program.read_text()
        path = str(directory)
        if "knowledge_transfer_control" in path or "transfer/knowledge" in path:
            assert self.args.task == "stack_blocks_random" and layouts == list(range(10)) and cap == 0
            assert self.args.max_asks == 0 and not self.help_mode
            curve = FASTER_HITS if "candidate_1" in path else CONTROL_HITS
            hits = curve[int(directory.name.removeprefix("v")) - 1]
        elif "knowledge_verification" in path:
            assert kwargs["no_help"]
            hits = 4
        else:
            hits = 6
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
                ["--task", task, "--model", "fake", "--rounds", "0", "--dev", "0-9", "--holdout", "19",
                 "--out", str(tmp_path / task), "--knowledge-library", str(library), "--max-asks", "0", *args]
            )
        )

    with pytest.raises(SystemExit):
        build("bad", "--knowledge-verify", "5-9")
    args = ["--seed-program", str(seed), "--knowledge-verify", "10-14"]
    with pytest.raises(SystemExit, match="ten distinct"):
        build("short", *args, "--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-8,8")
    with pytest.raises(SystemExit, match="knowledge-transfer-rounds"):
        build("rounds", *args, "--knowledge-transfer-rounds", "0")
    if mode != "no_transfer":
        args += ["--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-9"]
    if mode == "until":
        args.append("--until-knowledge")
    source = build("stack_blocks", *args)
    summary = source.run()
    root = source.out / "knowledge_verification"
    if mode == "until":
        cycles = [json.loads(line) for line in (source.out / "knowledge_cycles.jsonl").read_text().splitlines()]
        assert len(cycles) == 1 and cycles[0]["results"][0]["status"] == "published"
        root = root / "cycle_0001"
    gate = json.loads((root / "extraction_gate.json").read_text())
    assert gate["passed"] and gate["rate"] == 0.6 and gate["mode"] == "whole_task"
    results = summary["knowledge"]["discovery"]
    assert "results" in (root / "candidate_1/attempt1/review_prompt.json").read_text()
    # Verification starts from the source best program and applies the pattern to it.
    first_prompt = (root / "candidate_1/attempt1/prompt.txt").read_text()
    assert "private source" in first_prompt
    assert "Apply the proposed pattern to the current best program" in first_prompt

    if mode == "no_transfer":
        # Same-task reproduction alone no longer publishes whole-task knowledge.
        assert [r["status"] for r in results] == ["needs_transfer", "needs_transfer"]
        assert not list(library.rglob("*.md"))
        return

    pair = results[0]["transfer"]
    assert results[0]["status"] == "published" and pair["metric"] == "iterative" and pair["passed"]
    assert pair["rounds"] == 5 and pair["rate"] == 0.6 and pair["rate_metric"] == "whole_task"
    assert [p["successes"] for p in pair["control"]["curve"]] == [2, 3, 4, 6, 6, 6]
    assert [p["successes"] for p in pair["knowledge"]["curve"]] == [4, 7, 8, 8, 8, 8]
    assert pair["knowledge"]["rounds_to_rate"] == 1 and pair["control"]["rounds_to_rate"] == 3
    assert pair["faster"] and pair["higher_score"] and pair["final_not_worse"]
    assert pair["knowledge"]["score_area"] == 4.3 and pair["control"]["score_area"] == 2.7
    assert (root / "candidate_1" / "transfer" / "control_curve.json").is_file()
    if mode == "transfer":
        # Candidate 2 also reproduces on the source task but only matches the shared control curve.
        assert results[1]["status"] == "transfer_failed"
        other = results[1]["transfer"]
        assert other["control"] == pair["control"] and not other["faster"] and not other["higher_score"]
        programs = [p for p in source.out.rglob("programs/v*.py") if "transfer" in str(p.relative_to(source.out))]
        assert len(programs) == 18, "one control arm shared by both candidates, six versions per arm"
    (path,) = library.rglob("*.md")
    assert path.parent == library / "grasp"
    doc = path.read_text()
    assert json.loads(doc.splitlines()[1])["kind"] == "task"
    assert "success rate >= 0.6: knowledge round 1 vs control round 3" in doc
    assert "api.move(left_z=0.9)" in doc
    assert not source.knowledge_library.retrieve("block", "stack_blocks", [14], 3)
    assert not source.knowledge_library.retrieve("block", "stack_blocks_random", [9], 3)
    assert not knowledge.KnowledgeLibrary(library, {}).retrieve("block", "other", [], 3)
    target = build("stack_bowls")
    result = target.run()
    assert result["knowledge"]["retrieved"][0]["origin"]["task"] == "stack_blocks"
    assert result["knowledge"]["reported_by_version"]["1"]["grades"][first]["grade"] == "useful"
    assert "track_skill" not in target.program_path(1).read_text()
    path.write_text(doc + "tampered")
    assert not source.knowledge_library.retrieve("block", "other", [], 3)


def test_knowledge_reextract_uses_completed_best_and_prior_refutations(tmp_path, monkeypatch):
    source_out = tmp_path / "source"
    source = source_out / "programs" / "v005.py"
    source.parent.mkdir(parents=True)
    source.write_text(SOURCE)
    entry = {"version": 5, "round": 4, "accepted": True, "reason": "best", "dev": {}}
    (source_out / "lineage.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"version": 1, "round": 0, "accepted": True}, entry,
    ]) + "\n")
    (source_out / "summary.json").write_text(json.dumps({
        "task": "stack_blocks", "dev_layouts": list(range(10)), "best_version": 5,
    }))
    run = source_out / "runs" / "v005" / "robodojo" / "stack_blocks"
    for layout in range(10):
        out = run / f"init{layout}"
        out.mkdir(parents=True)
        (out / "program.py").write_text(SOURCE)
        (out / "result.json").write_text(json.dumps({
            "success": layout < 9, "steps": 3, "score": 1.0 if layout < 9 else 0.0,
            "end_reason": "success" if layout < 9 else "finish", "program_sha": source_digest(SOURCE)[:12],
        }))
    prior = source_out / "knowledge_verification" / "candidate_1"
    prior.mkdir(parents=True)
    (prior / "verification_report.json").write_text(json.dumps({
        "status": "refuted", "attempts": [{
            "feedback": {"grade": "not-useful", "reason": "assumed a clear tabletop"},
            "report": {"successes": 0, "judged": 5, "mean_score": 0.0},
        }],
    }))
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    monkeypatch.setattr(loop, "LLMClient", lambda config: RoutedLLM([]))
    args = loop.build_parser().parse_args([
        "--task", "stack_blocks", "--dev", "0-9", "--holdout", "15-19", "--rounds", "0",
        "--model", "fake", "--out", str(tmp_path / "reextract"),
        "--knowledge-library", str(tmp_path / "library"), "--knowledge-verify", "10-14",
        "--knowledge-transfer-task", "stack_bowls", "--knowledge-transfer-layouts", "0-9",
        "--knowledge-reextract-from", str(source_out), "--max-asks", "0",
    ])
    current = loop.Loop(args)
    summary = current.run()
    assert summary["best_version"] == 5 and summary["best_dev"]["successes"] == 9
    assert current.program_path(5).read_text() == SOURCE
    assert (current.out / "lineage.jsonl").read_text() == (source_out / "lineage.jsonl").read_text()
    payload = json.loads((current.out / "knowledge_verification" / "prompt.json").read_text())[1]["content"][0]["text"]
    assert "prior_refutations" in payload and "assumed a clear tabletop" in payload
    assert summary["knowledge"]["discovery"] == []
    # Target arms develop from scratch and must not inherit the extraction-only mode.
    monkeypatch.setattr(loop.Loop, "run", lambda self: {"reextract": self.knowledge_reextract_from})
    _, arm_summary = current._knowledge_arm(tmp_path / "arm")
    assert arm_summary["reextract"] is None


def test_knowledge_reverify_reuses_completed_source_candidates(tmp_path, monkeypatch):
    source_out = tmp_path / "source"
    source = source_out / "programs" / "v005.py"
    source.parent.mkdir(parents=True)
    source.write_text(SOURCE)
    (source_out / "lineage.jsonl").write_text(json.dumps(
        {"version": 5, "round": 4, "accepted": True, "reason": "best", "dev": {}}
    ) + "\n")
    (source_out / "summary.json").write_text(json.dumps({
        "task": "stack_blocks", "dev_layouts": list(range(10)), "best_version": 5,
    }))
    run = source_out / "runs" / "v005" / "robodojo" / "stack_blocks"
    for layout in range(10):
        out = run / f"init{layout}"
        out.mkdir(parents=True)
        (out / "program.py").write_text(SOURCE)
        (out / "result.json").write_text(json.dumps({
            "success": layout < 9, "steps": 3, "score": 1.0 if layout < 9 else 0.0,
            "end_reason": "success" if layout < 9 else "finish", "program_sha": source_digest(SOURCE)[:12],
        }))
    item = knowledge.candidate(PATTERN, SOURCE)
    item.update(version=5, dev={}, extraction_gate={})
    cand = source_out / "knowledge_verification" / "candidate_1"
    cand.mkdir(parents=True)
    (cand / "candidate.json").write_text(json.dumps(item))
    (source_out / "knowledge_verification" / "extraction_gate.json").write_text(json.dumps({"passed": True}))
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    monkeypatch.setattr(loop, "LLMClient", lambda config: RoutedLLM([PATTERN]))

    def episodes(self, program, layouts, directory, attempt, cap=0, **kwargs):
        text = program.read_text()
        path = str(directory)
        if "knowledge_transfer_control" in path or "transfer/knowledge" in path:
            curve = FASTER_HITS if "transfer/knowledge" in path else CONTROL_HITS
            hits = curve[int(directory.name.removeprefix("v")) - 1]
        elif "knowledge_verification/candidate" in path:
            assert kwargs["no_help"]
            hits = 4
        else:
            hits = 6
        for i, layout in enumerate(layouts):
            out = directory / self.args.suite / kwargs.get("task", self.args.task) / f"init{layout}"
            out.mkdir(parents=True)
            (out / "program.py").write_text(text)
            (out / "result.json").write_text(json.dumps({
                "success": i < hits, "steps": 3, "score": float(i < hits),
                "end_reason": "success" if i < hits else "finish",
                "program_sha": source_digest(text)[:12],
            }))

    monkeypatch.setattr(loop.Loop, "_run_episodes", episodes)
    args = loop.build_parser().parse_args([
        "--task", "stack_blocks", "--dev", "0-9", "--holdout", "15-19", "--rounds", "0",
        "--model", "fake", "--out", str(tmp_path / "reverify"),
        "--knowledge-library", str(tmp_path / "library"), "--knowledge-verify", "10-14",
        "--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-9",
        "--knowledge-reverify-from", str(source_out), "--max-asks", "0",
    ])
    current = loop.Loop(args)
    summary = current.run()
    results = summary["knowledge"]["discovery"]
    assert results[0]["status"] == "published"
    assert (current.out / "knowledge_verification/candidate_1/attempt1/prompt.txt").is_file()
    assert (current.out / "knowledge_verification/candidate_1/candidate.json").is_file()
    assert list((tmp_path / "library").rglob("*.md"))


def test_learning_curve_carries_best_forward(tmp_path):
    def dev(hits):
        return {"not_judged": [], "layouts": {
            str(i): {"success": i < hits, "score": float(i < hits), "steps": 3, "help_calls": 0} for i in range(10)
        }}

    lineage = [
        {"round": 0, "version": 1, "accepted": True, "dev": dev(5)},
        {"round": 1, "version": 2, "accepted": False, "dev": dev(3)},
        {"round": 2, "version": 2, "error": "no new version"},
        {"round": 3, "version": 3, "accepted": True, "dev": dev(7)},
    ]
    (tmp_path / "lineage.jsonl").write_text("\n".join(map(json.dumps, lineage)))
    curve = knowledge.learning_curve(tmp_path / "lineage.jsonl", list(range(10)), 4)
    assert [(p["round"], p["version"], p["successes"]) for p in curve] == [(0, 1, 5), (1, 1, 5), (2, 1, 5), (3, 3, 7), (4, 3, 7)]
    summary = knowledge._arm_summary(tmp_path, list(range(10)), 4, 0.6)
    assert summary["rounds_to_rate"] == 3 and summary["final"]["successes"] == 7
    assert knowledge._arm_summary(tmp_path, list(range(10)), 4, 0.8)["rounds_to_rate"] == 5
    with pytest.raises(ValueError, match="incomplete"):
        knowledge.learning_curve(tmp_path / "lineage.jsonl", list(range(11)), 4)


# Layouts per target version (10 layouts, rate 0.6) reaching the 0.15 milestone; no whole-task successes.
CONTROL_MILESTONE = [1, 2, 2, 4, 6, 6]
FASTER_MILESTONE = [3, 6, 7, 7, 8, 8]


@pytest.mark.parametrize("transfer", [False, True])
def test_process_score_subskill_needs_faster_iterative_target(tmp_path, monkeypatch, transfer):
    """Zero whole-task successes with a repeatable 0.15 process score: sub-skill is published only when target
    development shown it reaches the milestone on 6/10 layouts in fewer rounds and scores higher."""
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    library = tmp_path / "lib"
    sub_pattern = {
        **PATTERN, **STAGE, "topic": "manipulation", "name": "Stack first pair", "tags": "bowl block stack pair",
    }
    refuted_pattern = {**PATTERN, **STAGE, "topic": "recovery", "name": "Weak retry", "tags": "bowl block retry"}
    raw = [sub_pattern, refuted_pattern]
    first, second = [knowledge.candidate(x, SOURCE, 0.15)["id"] for x in raw]
    monkeypatch.setattr(loop, "LLMClient", lambda config: RoutedLLM(raw))
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def episodes(self, program, layouts, directory, attempt, cap=0, **kwargs):
        text = program.read_text()
        path = str(directory)
        # Dev: 5/10 layouts earn 0.15. Verify candidate_1: 4/5; candidate_2: 3/5 -> refuted.
        hits = 5
        if "knowledge_transfer_control" in path or "transfer/knowledge" in path:
            assert self.args.task == "stack_blocks_random" and layouts == list(range(10)) and cap == 0
            curve = FASTER_MILESTONE if "candidate_1" in path else CONTROL_MILESTONE
            hits = curve[int(directory.name.removeprefix("v")) - 1]
        elif "knowledge_verification" in path:
            assert kwargs["no_help"]
            hits = 3 if "candidate_2" in path else 4
        for i, layout in enumerate(layouts):
            out = directory / self.args.suite / kwargs.get("task", self.args.task) / f"init{layout}"
            out.mkdir(parents=True)
            (out / "program.py").write_text(text)
            (out / "result.json").write_text(
                json.dumps(
                    {
                        "success": False,
                        "steps": 12,
                        "score": 0.15 if i < hits else 0.0,
                        "end_reason": "finish",
                        "program_sha": source_digest(text)[:12],
                    }
                )
            )

    monkeypatch.setattr(loop.Loop, "_run_episodes", episodes)

    def build(task, *args):
        return loop.Loop(
            loop.build_parser().parse_args(
                ["--task", task, "--model", "fake", "--rounds", "0", "--dev", "0-9", "--holdout", "19",
                 "--out", str(tmp_path / task), "--knowledge-library", str(library), "--max-asks", "0", *args]
            )
        )

    args = ["--seed-program", str(seed), "--knowledge-verify", "10-14", "--knowledge-verify-rounds", "2"]
    if transfer:
        args += ["--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-9"]
    source = build("stack_blocks", *args)
    summary = source.run()
    root = source.out / "knowledge_verification"
    gate = json.loads((root / "extraction_gate.json").read_text())
    assert gate["passed"] and gate["mode"] == "process_score"
    assert gate["rate"] == 0.0 and gate["milestone_score"] == 0.15
    assert len(gate["milestone_layouts"]) == 5

    results = summary["knowledge"]["discovery"]
    assert len(results[0]["attempts"][0]["milestone_layouts"]) == 4
    assert results[1]["status"] == "refuted" and len(results[1]["attempts"]) == 2
    if not transfer:
        assert results[0]["status"] == "needs_transfer"
        assert not list(library.rglob("*.md"))
        return

    assert results[0]["status"] == "published"
    pair = results[0]["transfer"]
    assert pair["metric"] == "iterative" and pair["rate_metric"] == "process_score>=0.15" and pair["passed"]
    assert [p["milestone_hits"] for p in pair["control"]["curve"]] == CONTROL_MILESTONE
    assert [p["milestone_hits"] for p in pair["knowledge"]["curve"]] == FASTER_MILESTONE
    assert all(p["successes"] == 0 for p in pair["knowledge"]["curve"])
    assert pair["knowledge"]["rounds_to_rate"] == 1 and pair["control"]["rounds_to_rate"] == 4
    assert pair["faster"] and pair["higher_score"] and pair["final_not_worse"]
    control_curve = json.loads((root / "candidate_1" / "transfer" / "control_curve.json").read_text())
    assert control_curve["rounds_to_rate"] == 4

    (md_path,) = library.rglob("*.md")
    assert md_path.parent == library / "subskill" / "manipulation"
    doc_text = md_path.read_text()
    assert "reached process score >= 0.15" in doc_text
    assert "rate of process score >= 0.15 >= 0.6: knowledge round 1 vs control round 4" in doc_text
    assert "## Stage (sub-skill, process score >= 0.15)\nfirst block stacked on second" in doc_text
    meta = json.loads(doc_text.splitlines()[1])
    assert meta["kind"] == "subskill" and meta["remaining"] == STAGE["remaining"]

    # Downstream target task retrieves the verified process-score sub-skill and shows verified_milestone_score
    target = build("stack_bowls")
    assert len(target.knowledge) == 1
    assert target.knowledge[0]["kind"] == "subskill"
    assert target.knowledge[0]["milestone_score"] == 0.15
    prompt_text, shown_ids = knowledge.render_prompt(target.knowledge)
    assert '"kind": "subskill"' in prompt_text and shown_ids == [first]
    assert '"verified_milestone_score": 0.15' in prompt_text
    target_summary = target.run()
    assert target_summary["knowledge"]["reported_by_version"]["1"]["grades"][first]["grade"] == "useful"

    # A sub-skill misplaced among whole-task cards is not retrieved.
    misplaced = library / "manipulation" / md_path.name
    misplaced.parent.mkdir()
    md_path.rename(misplaced)
    assert not target.knowledge_library.retrieve("bowl block stack", "stack_bowls", [], 3)


def test_knowledge_verification_iterates_from_accepted_driver(tmp_path, monkeypatch):
    """A candidate that misses the verify rate in round 1 is not refuted at once: round 2 continues from
    the accepted driver and can still pass."""
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    library = tmp_path / "lib"
    raw = [PATTERN]
    monkeypatch.setattr(loop, "LLMClient", lambda config: RoutedLLM(raw))
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)

    def episodes(self, program, layouts, directory, attempt, cap=0, **kwargs):
        text = program.read_text()
        path = str(directory)
        if "knowledge_transfer_control" in path or "transfer/knowledge" in path:
            curve = FASTER_HITS if "transfer/knowledge" in path else CONTROL_HITS
            hits = curve[int(directory.name.removeprefix("v")) - 1]
        elif "knowledge_verification/candidate" in path:
            assert kwargs["no_help"]
            hits = 2 if "attempt1" in path else 4
        else:
            hits = 6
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
    source = loop.Loop(
        loop.build_parser().parse_args(
            ["--task", "stack_blocks", "--model", "fake", "--rounds", "0", "--dev", "0-9", "--holdout", "19",
             "--out", str(tmp_path / "stack_blocks"), "--knowledge-library", str(library), "--max-asks", "0",
             "--seed-program", str(seed), "--knowledge-verify", "10-14", "--knowledge-verify-rounds", "4",
             "--knowledge-transfer-task", "stack_blocks_random", "--knowledge-transfer-layouts", "0-9"]
        )
    )
    summary = source.run()
    results = summary["knowledge"]["discovery"]
    assert results[0]["status"] == "published"
    assert len(results[0]["attempts"]) == 2
    assert results[0]["attempts"][0]["report"]["successes"] == 2
    assert results[0]["attempts"][1]["report"]["successes"] == 4
    second_prompt = (source.out / "knowledge_verification/candidate_1/attempt2/prompt.txt").read_text()
    assert "## Current best program (version 1)" in second_prompt
    assert "Apply the proposed pattern to the current best program" in second_prompt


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



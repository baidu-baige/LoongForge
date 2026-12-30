# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional experience module and integration; no robot, model or network."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from loongforge.embodied.agent.rsi import evolve, gate, loop
from loongforge.embodied.agent.rsi.attribute import EpisodeReport, VersionReport
from loongforge.embodied.agent.rsi.experience import (
    ExperienceStore,
    contract_digest,
    prompt_context,
    report_problem,
)

SOURCE = "def run(api):\n    api.log('fresh observations only')\n"
CONTEXT = {"task": "stack_bowls", "embodiment": "robodojo", "api": "test-v1"}


def report(version=1, *, layouts=(0, 1), wins=True, help_calls=0):
    return VersionReport(
        version,
        [EpisodeReport(i, wins, "success" if wins else "finish", float(wins), help_calls=help_calls) for i in layouts],
    )


def archive(store, source=SOURCE, evidence=None, *, accepted=True):
    return store.record(
        source,
        evidence or report(),
        plan="Changing the approach should improve alignment",
        accepted=accepted,
        reason="accepted" if accepted else "rolled back",
        help_cap=0,
    )


def args(tmp_path, enabled=False, **overrides):
    argv = [
        "--task",
        "stack_bowls",
        "--dev",
        "0-1",
        "--holdout",
        "5-6",
        "--model",
        "fake",
        "--out",
        str(tmp_path / "run"),
        "--no-images",
    ]
    if enabled:
        argv += ["--experience-dir", str(tmp_path / "memory"), "--experience-context", "test-robot-v1"]
    result = loop.build_parser().parse_args(argv)
    for key, value in overrides.items():
        setattr(result, key, value)
    return result


def test_default_has_no_memory_io_or_prompt_change(tmp_path, monkeypatch):
    current = loop.Loop(args(tmp_path))
    assert current.experience is None
    assert not (tmp_path / "memory").exists()
    assert not (current.out / "experience_context.json").exists()
    captured = []
    monkeypatch.setattr(loop, "LLMClient", lambda config: SimpleNamespace())

    def propose(*positional, **keywords):
        captured.append(keywords)
        return evolve.Proposal(SOURCE, "baseline", "prompt", "reply")

    monkeypatch.setattr(evolve, "propose", propose)
    current.write_version(1, None, None, [])
    assert "experience_text" not in captured[0]
    assert loop.build_parser().parse_args(["--task", "x", "--model", "fake", "--out", "unused"]).experience_dir is None


def test_persistence_confirmation_negative_evidence_and_dedup(tmp_path):
    first = ExperienceStore(tmp_path, CONTEXT, [0, 1], [5, 6])
    good = archive(first)
    assert good["status"] == "dev_confirmed"
    bad = archive(first, SOURCE + "# rejected\n", report(wins=False), accepted=False)
    helped = archive(first, SOURCE + "# helped\n", report(help_calls=1))
    assert bad["status"] == helped["status"] == "observed"
    archive(first)  # another record, but not another retrieved source
    second = ExperienceStore(tmp_path, CONTEXT, [0, 1], [5, 6])
    results = second.retrieve(limit=9)
    assert len(list(tmp_path.glob("*.json"))) == 4
    assert len(results) == 3 and results[0]["source"] == SOURCE
    assert any(not item["accepted"] for item in results)
    assert second.retrieve(limit=0) == []
    assert all(item["source"] != SOURCE for item in second.retrieve(exclude_source=SOURCE))


def test_single_success_is_not_confirmed(tmp_path):
    store = ExperienceStore(tmp_path, CONTEXT, [0], [])
    assert archive(store, evidence=report(layouts=(0,)))["status"] == "observed"


def test_split_context_and_transitive_exposure_isolation(tmp_path):
    first = ExperienceStore(tmp_path, CONTEXT, [0, 1], [5])
    archive(first)
    assert ExperienceStore(tmp_path, CONTEXT, [0, 1, 2], [5]).retrieve()
    # Prior development becomes holdout: quarantine the entire source/notes.
    assert ExperienceStore(tmp_path, CONTEXT, [0, 2], [1, 5]).retrieve() == []
    # Even outside current holdout, undeclared old exposure is not imported.
    assert ExperienceStore(tmp_path, CONTEXT, [0], [5]).retrieve() == []
    assert ExperienceStore(tmp_path, {**CONTEXT, "api": "new-v2"}, [0, 1], [5]).retrieve() == []
    assert ExperienceStore(tmp_path, {**CONTEXT, "task": "another"}, [0, 1], [5]).retrieve() == []
    with pytest.raises(ValueError, match="development evidence"):
        archive(first, evidence=report(layouts=(5,)))
    with pytest.raises(ValueError, match="disjoint"):
        ExperienceStore(tmp_path, CONTEXT, [0, 1], [1])


def test_corrupt_tampered_and_incomplete_entries_are_ignored(tmp_path):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [5])
    item = archive(store)
    path = tmp_path / f"{item['id']}.json"
    item["source"] += "# tampered\n"
    path.write_text(json.dumps(item))
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "oversized.json").write_bytes(b" " * 256_001)
    (tmp_path / "wrong-shape.json").write_text(
        json.dumps({"schema": 1, "context": CONTEXT, "status": "observed", "source": SOURCE})
    )
    missing = report()
    missing.episodes[1].end_reason = "missing"
    invalid = archive(store, SOURCE + "# invalid\n", missing)
    assert invalid["status"] == "invalid" and not invalid["accepted"]
    nan = report()
    nan.episodes[0].score = float("nan")
    retained = archive(store, SOURCE + "# nan\n", nan)
    assert retained["status"] == "invalid"
    assert retained["report"]["layouts"]["0"]["score"] is None
    assert store.retrieve() == []


def test_forged_confirmation_and_metric_mismatch_are_ignored(tmp_path):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [])
    item = archive(store, evidence=report(help_calls=1))
    item["status"] = "dev_confirmed"
    path = tmp_path / f"{item['id']}.json"
    path.write_text(json.dumps(item))
    assert store.retrieve() == []
    item["status"] = "observed"
    item["report"]["successes"] = 100
    path.write_text(json.dumps(item))
    assert store.retrieve() == []


def test_optional_gate_requires_complete_finite_unique_evidence(tmp_path):
    current = loop.Loop(args(tmp_path, enabled=True))
    partial = report(wins=False)
    partial.episodes[0].success = True
    partial.episodes[0].score = 1.0
    partial.episodes[1].end_reason = "missing"
    # Incomplete evaluations block promotion in both modes.
    assert not gate.decide(report(wins=False), partial).accept
    assert not current._decide(report(wins=False), partial).accept
    assert not current._decide(None, report(layouts=(0,))).accept
    assert report_problem(report(layouts=(0, 0)), [0, 1])
    nan = report()
    nan.episodes[0].score = float("nan")
    assert report_problem(nan, [0, 1])
    assert current._decide(report(wins=False), report()).accept


def test_bounded_prompt_never_truncates_code(tmp_path):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [5])
    item = archive(store)
    text = prompt_context([item])
    assert "UNTRUSTED DATA" in text and "falsifiable" in text and "fresh observations" in text
    assert SOURCE in json.loads(text.split("\n")[-3])["source"]
    assert len(prompt_context([item], max_chars=900)) <= 900
    assert '"source"' not in prompt_context([item], max_chars=900)
    assert prompt_context([item], max_chars=1) == ""


def test_local_contract_fingerprints_code_and_prompts_not_tests(tmp_path):
    (tmp_path / "policy.py").write_text("old")
    before = contract_digest(tmp_path)
    (tmp_path / "unit_tests").mkdir()
    (tmp_path / "unit_tests/test_x.py").write_text("not part of runtime")
    assert contract_digest(tmp_path) == before
    (tmp_path / "policy.py").write_text("new")
    assert contract_digest(tmp_path) != before


def test_full_optional_loop_archives_dev_only_and_reuses_memory(tmp_path, monkeypatch):
    current = loop.Loop(args(tmp_path, enabled=True, rounds=1))
    proposals, evaluations = [], []
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    monkeypatch.setattr(loop, "LLMClient", lambda config: SimpleNamespace())

    def propose(*positional, **keywords):
        proposals.append(keywords.get("experience_text", ""))
        source = SOURCE + f"# candidate {len(proposals)}\n"
        return evolve.Proposal(source, "hypothesis: improve placement", proposals[-1], "reply")

    def episodes(program, layouts, run_out, attempt, cap=0):
        version = int(program.stem[1:])
        evaluations.append(list(layouts))
        for i in layouts:
            folder = run_out / current.args.suite / current.args.task / f"init{i}"
            folder.mkdir(parents=True, exist_ok=True)
            ok = version > 1 or i == 0
            (folder / "result.json").write_text(
                json.dumps({"success": ok, "score": float(ok), "end_reason": "success" if ok else "finish"})
            )

    monkeypatch.setattr(evolve, "propose", propose)
    monkeypatch.setattr(current, "_run_episodes", episodes)
    summary = current.run()
    assert summary["best_version"] == 2
    assert len(summary["experience"]["records"]) == 2
    assert evaluations == [[0, 1], [0, 1], [5, 6]]
    entries = current.experience.retrieve(limit=10)
    assert len(entries) == 2 and all(item["exposed_layouts"] == [0, 1] for item in entries)
    assert "candidate 1" not in proposals[1]  # current best already appears in the normal RSI prompt
    later = loop.Loop(args(tmp_path, enabled=True, out=str(tmp_path / "later")))
    later.write_version(1, None, None, [])
    assert "candidate 2" in proposals[-1]  # a new run reads persistent experience


@pytest.mark.parametrize("stop, best", [({"stop_rate": 0.5}, 2), ({"stop_score": 0.75}, 3), ({}, 4)])
def test_stop_target_ends_development_before_rounds(tmp_path, monkeypatch, stop, best):
    current = loop.Loop(args(tmp_path, dev="0-3", rounds=3, **stop))
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    monkeypatch.setattr(loop, "LLMClient", lambda config: SimpleNamespace())
    monkeypatch.setattr(evolve, "propose", lambda *a, **k: evolve.Proposal(SOURCE, "plan", "prompt", "reply"))

    def episodes(program, layouts, run_out, attempt, cap=0):
        for i in layouts:  # version v succeeds on layouts below v
            folder = run_out / current.args.suite / current.args.task / f"init{i}"
            folder.mkdir(parents=True, exist_ok=True)
            ok = i < int(program.stem[1:])
            (folder / "result.json").write_text(
                json.dumps({"success": ok, "score": float(ok), "end_reason": "success" if ok else "finish"})
            )

    monkeypatch.setattr(current, "_run_episodes", episodes)
    summary = current.run()
    assert summary["best_version"] == summary["versions_written"] == best
    assert summary["rounds_done"] == best - 1


def test_invalid_baseline_is_retained_but_not_promoted(tmp_path, monkeypatch):
    seed = tmp_path / "seed.py"
    seed.write_text(SOURCE)
    current = loop.Loop(args(tmp_path, enabled=True, seed_program=str(seed)))
    monkeypatch.setattr(loop.SegmenterClient, "healthy", lambda self: True)
    monkeypatch.setattr(current, "_run_episodes", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="baseline cannot be promoted"):
        current.run()
    assert not (current.out / "best.py").exists()
    assert len(list(current.experience.directory.glob("*.json"))) == 1
    assert current.experience.retrieve() == []


def test_program_changed_during_evaluation_is_rejected(tmp_path, monkeypatch):
    current = loop.Loop(args(tmp_path, enabled=True))
    current.program_path(1).write_text(SOURCE)
    monkeypatch.setattr(current, "_run_episodes", lambda program, *a, **k: program.write_text("changed"))
    with pytest.raises(RuntimeError, match="source changed"):
        current.evaluate(1, [0, 1])


def test_demos_are_filtered_before_selection_when_enabled(tmp_path, monkeypatch):
    dev = SimpleNamespace(layout=0, headline=lambda: "dev")
    holdout = SimpleNamespace(layout=5, headline=lambda: "holdout")
    adapter = loop.get_adapter("robodojo")
    monkeypatch.setattr(adapter, "load_demos", lambda *a: [holdout, dev])
    monkeypatch.setattr(adapter, "select_demos", lambda demos, limit: demos[:limit])
    enabled = loop.Loop(args(tmp_path, enabled=True, demos="fake", max_demos=1))
    assert enabled.demos == [dev]
    disabled = loop.Loop(args(tmp_path, demos="fake", max_demos=1))
    assert disabled.demos == [holdout]


def test_evolve_includes_optional_experience_in_actual_model_messages(tmp_path):
    from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM

    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [5])
    appendix = prompt_context([archive(store)])
    llm = ScriptedLLM([{"content": "Hypothesis: align before release\n```python\n" + SOURCE + "```"}])
    proposal = evolve.propose(llm, "stack_bowls", with_images=False, experience_text=appendix, retry_wait_s=0.0)
    assert appendix in proposal.prompt_text
    assert appendix in llm.sent[0][1]["content"][0]["text"]
    assert proposal.source == SOURCE


def test_contract_change_stops_optional_run(tmp_path, monkeypatch):
    current = loop.Loop(args(tmp_path, enabled=True))
    current.program_path(1).write_text(SOURCE)
    from loongforge.embodied.agent.rsi import experience

    monkeypatch.setattr(experience, "contract_digest", lambda root: "changed")
    with pytest.raises(RuntimeError, match="contract changed"):
        current.evaluate(1, [0, 1])


def test_optional_run_refuses_reused_output(tmp_path):
    first = loop.Loop(args(tmp_path, enabled=True))
    first.program_path(1).write_text(SOURCE)
    with pytest.raises(SystemExit, match="fresh --out"):
        loop.Loop(args(tmp_path, enabled=True))
    # Default RSI behavior is unchanged.
    assert loop.Loop(args(tmp_path)).experience is None

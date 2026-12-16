# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Evidence, Markdown round trips, and exposure-safe revisions."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from loongforge.embodied.agent.rsi import methods, skills
from loongforge.embodied.agent.rsi.attribute import EpisodeReport, VersionReport
from loongforge.embodied.agent.rsi.experience import source_digest
from loongforge.embodied.agent.unit_tests.fakes import ScriptedLLM

TASK = "general_pickup"
LAYOUTS = [2, 3, 4, 5, 6]
PROCEDURE = {
    "name": "Grasp <object> [safely]",
    "topic": "grasp",
    "trigger": "Use with a visible object & a clear approach.",
    "steps": ["Locate the object with fresh observations.", "Check `gripper_gap` and visually confirm the pickup."],
    "failure_recovery": "Stop and re-observe if the gripper state cannot be confirmed.",
}


@pytest.fixture
def catalog(tmp_path):
    adapter = SimpleNamespace(
        name="robodojo",
        schema_version=1,
        embodiment="arx",
        api_doc=lambda **_: "RoboDojo contract",
        bounds_summary=lambda: "Robot workspace bounds",
    )
    context = skills.compatibility(adapter, False, "test")
    directory = tmp_path / "skills"
    skill_library = skills.SkillLibrary(directory, context)
    helper = skills._card(
        {
            "name": "skill_check_grasp",
            "trigger": "Check whether the grasp retained the block.",
            "limits": "The block must be visible to the camera.",
            "tags": "grasp pickup block",
            "source": "def skill_check_grasp(api):\n    return bool(api.locate('block'))\n",
        }
    )
    driver, _ = skills.compose("def run(api):\n    return skill_check_grasp(api)\n", [helper])
    evidence_dir = tmp_path / "verify poses"
    report = VersionReport(1, [])
    for layout in LAYOUTS:
        layout_dir = evidence_dir / str(layout)
        layout_dir.mkdir(parents=True)
        (layout_dir / "program.py").write_text(driver, encoding="utf-8")
        report.episodes.append(
            EpisodeReport(
                layout,
                layout != 6,
                "success" if layout != 6 else "task_failed",
                float(layout != 6),
                steps=8,
                directory=layout_dir,
                record={
                    "program_sha": source_digest(driver)[:12],
                    "skill_calls": [{"id": helper["id"], "outcome": "success" if layout != 6 else "failed"}],
                },
            )
        )
    skill_library.publish(
        helper,
        report,
        LAYOUTS,
        driver,
        origin={"task": TASK, "evidence_dir": str(evidence_dir)},
        exposure={TASK: [0, 1, *LAYOUTS], "stack_blocks": [12]},
    )
    path = next(directory.glob("*.json"))
    return methods.MethodLibrary(tmp_path / "methods", context), json.loads(path.read_text()), path


def test_round_trip_is_independent_markdown(catalog):
    library, card, card_path = catalog
    evidence_ref = card_path.parent / "report  with spaces.json"
    record = library.publish(card, PROCEDURE, evidence_ref=evidence_ref, policy_disposition="unassessed")
    path = library.directory / record["topic"] / f"{record['id']}.md"
    raw = path.read_text(encoding="utf-8")
    envelope, body = raw.split("\n```\n\n", 1)
    assert raw.startswith("```json\n")
    assert "## Trigger" in body and "## Failure recovery" in body and "## Source limits" in body
    assert '"steps"' not in envelope and '"trigger"' not in envelope
    assert source_digest(raw) == record["id"]
    assert record["skill_card_sha256"] == card_path.stem
    assert record["evidence_ref"] == str(evidence_ref)
    assert record["policy_disposition"] == "unassessed"
    assert record["skill_id"] == card["id"]
    assert {key: record[key] for key in PROCEDURE} == PROCEDURE

    card_path.unlink()
    reopened = methods.MethodLibrary(library.directory, library.context)
    assert reopened.retrieve("grasp the block", "stack_bowls", (), 1) == [record]
    assert reopened.retrieve("blue bowls", "stack_bowls", (), 1) == []
    assert reopened.retrieve("open the drawer with the other arm", "open_drawer", (), 1) == []
    assert reopened.retrieve("grasp", "stack_bowls", (), 0) == []
    assert reopened.retrieve("grasp", "stack_bowls", (), 1, topics={"localize"}) == []
    other = methods.MethodLibrary(library.directory, {**library.context, "depth": True})
    assert other.retrieve("grasp", task="stack_bowls", reserved=[], limit=5) == []


@pytest.mark.parametrize(
    "corruption",
    ["refuted", "defective", "identity", "missing_layout", "nan_score", "help", "stale_exposure", "bad_exposure"],
)
def test_reject_bad_source_before_discovery_or_publication(catalog, corruption):
    library, card, _ = catalog
    if corruption == "refuted":
        card["assessment"]["verdict"] = "refuted"
    elif corruption == "defective":
        card["assessment"]["skill"]["disposition"] = "defective"
    elif corruption == "identity":
        card["source"] = card["source"].replace("'block'", "'bowl'")
    elif corruption == "missing_layout":
        del card["verification"]["layouts"]["6"]
    elif corruption == "nan_score":
        card["verification"]["layouts"]["2"]["score"] = float("nan")
    elif corruption == "help":
        card["verification"]["layouts"]["2"]["help_calls"] = 1
    elif corruption == "stale_exposure":
        card["exposure"][TASK].remove(6)
    else:
        card["exposure"][TASK].append(True)
    llm = ScriptedLLM([])
    with pytest.raises(ValueError):
        methods.discover(llm, card)
    with pytest.raises(ValueError):
        library.publish(card, PROCEDURE)
    assert not llm.sent
    assert not list(library.directory.iterdir())


def test_catalog_skips_malformed_entries_and_filters_transitive_exposure(catalog):
    library, card, _ = catalog
    record = library.publish(card, PROCEDURE)
    assert library.retrieve("grasp", TASK, [6], 3) == []  # Failed verification trials still count as exposure.
    assert library.retrieve("grasp", "stack_blocks", [12], 3) == []
    assert library.retrieve("grasp", "another_task", [6, 12], 3) == [record]
    path = library.directory / record["topic"] / f"{record['id']}.md"
    raw = path.read_text()
    invalid = raw.replace('"grasp",\n', '"bogus",\n', 1)
    (library.directory / f"{source_digest(invalid)}.md").write_text(invalid)
    malformed = "```json\n[]\n```\n\n# Invalid envelope\n"
    (library.directory / f"{source_digest(malformed)}.md").write_text(malformed)
    path.write_text(raw.replace("clear approach", "tampered approach"))
    assert library.retrieve("grasp", "another_task", (), 3) == []


def test_concurrent_dedup_and_backfill(catalog):
    library, card, path = catalog
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: library.publish(card, PROCEDURE), range(8)))
    assert len({item["id"] for item in results}) == 1
    assert len(list(library.directory.iterdir())) == 1
    projection = library.backfill(path)
    assert projection["derivation"] == "provided"
    assert projection["topic"] == "grasp"
    assert projection == library.publish(card, methods.project(card))
    assert projection["evidence_ref"].endswith("verify poses/verification_report.json")
    assert projection["policy_disposition"] is None
    assert len(list(library.directory.glob("*/*.md"))) == 1
    assert library.retrieve("grasp", "other_task", [], 3) == results[:1]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="content hash"):
        library.backfill(path)


def test_linked_revisions_prefer_eligible_versions_and_keep_prior_exposure(catalog):
    library, card, _ = catalog
    first = library.publish(card, PROCEDURE)
    revision = {**PROCEDURE, "steps": ["Check for motion of the object relative to the fingers."]}
    updated_card = {**card, "exposure": {TASK: [*LAYOUTS], "stack_blocks": [22]}}
    second = library.publish(updated_card, revision)
    assert [first["revision"], second["revision"]] == [1, 2]
    assert second["supersedes"] == first["id"]
    assert second["exposure"]["stack_blocks"] == [12, 22]
    assert (library.directory / first["topic"] / f"{first['id']}.md").exists()
    assert library.retrieve("grasp", "stack_blocks", (), 3) == [second]
    assert library.retrieve("grasp", "stack_blocks", [22], 3) == [first]
    assert library.retrieve("grasp", "stack_blocks", [12], 3) == []
    assert library.publish(updated_card, revision, supersedes=first["id"]) == second
    with pytest.raises(ValueError, match="same context, topic, and skill name"):
        library.publish(updated_card, {**revision, "topic": "localize"}, supersedes=first["id"])


def test_discovery_and_bounded_prompt(catalog):
    library, card, path = catalog
    llm = ScriptedLLM([{"content": f"```json\n{json.dumps(PROCEDURE)}\n```"}])
    item = library.backfill(path, llm=llm, policy_disposition="unassessed")
    assert item["derivation"] == "llm"
    assert item["policy_disposition"] == "unassessed"
    assert card["id"] in llm.sent[0][1]["content"][0]["text"]
    assert methods.discover(ScriptedLLM([{"content": "null"}]), card) is None
    malformed = ScriptedLLM([{"content": json.dumps({**PROCEDURE, "steps": "one string"})}])
    with pytest.raises(ValueError, match="ordered steps"):
        methods.discover(malformed, card)
    with pytest.raises(ValueError, match="different skill card"):
        library.publish({**card, "origin": {**card["origin"], "version": 23}}, item)

    prompt = methods.prompt_context([item])
    assert item["id"] in prompt and item["steps"][0] in prompt
    assert card["source"] not in prompt
    assert methods.prompt_context([], max_chars=6000) == ""
    assert methods.prompt_context([item], max_chars=len(prompt) - 1) == ""
    assert methods.prompt_context([item], max_chars=len(prompt)) == prompt
    assert methods.prompt_context([{**item, "steps": ["x" * 999]}, item], max_chars=len(prompt)) == prompt


def test_hier_planner_records_the_method_used_for_each_delegation(catalog, tmp_path):
    from unittest.mock import Mock

    from loongforge.embodied.agent.core.recorder import Recorder
    from loongforge.embodied.agent.core.types import EpisodeSpec
    from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
    from loongforge.embodied.agent.unit_tests.test_hier_vla import JointRobot, chunk
    from loongforge.embodied.agent.unit_tests.test_robodojo import call
    from loongforge.embodied.agent.vla import VLAPolicyClient

    library, card, _ = catalog
    item = library.publish(card, PROCEDURE)
    unknown = call("vla_act", method_id="b" * 64, max_steps=1)
    guided = call("vla_act", method_id=item["id"], max_steps=1, policy="learned")

    def episode(name, method_top_k, replies):
        infer = Mock(return_value={"actions": chunk()})
        llm = ScriptedLLM(replies)
        result = ToolCallPlanner(
            llm, max_turns=1, vla_policies={"learned": VLAPolicyClient(infer=infer)},
            method_library=library, method_top_k=method_top_k,
            method_recipe=lambda task: "grasp the object",
        ).run(JointRobot(), EpisodeSpec("robodojo", "stack_bowls", 0), Recorder(tmp_path / name))
        lines = (tmp_path / name / "trace.jsonl").read_text().splitlines()
        transcript = (tmp_path / name / "transcript.jsonl").read_text()
        return llm, result, infer, [json.loads(line) for line in lines], transcript

    llm, result, infer, trace, transcript = episode("shown", 3, [
        {"tool_calls": [unknown]}, {"tool_calls": [guided]},
    ])
    assert result.extra["methods_retrieved"] == [item["id"]]
    assert result.extra["methods_used"] == [item["id"]]
    assert item["id"] in llm.sent[0][0]["content"]
    assert json.loads(llm.sent[1][-1]["content"]) == {"error": "Method ID was not provided for this episode"}
    assert [record["tool"] for record in trace] == ["vla_act", "vla_act"]
    assert (trace[1]["result"]["policy"], trace[1]["result"]["executed_steps"]) == ("learned", 1)
    assert (result.steps, result.llm_turns, infer.call_count) == (1, 2, 1)
    assert f"Method check ({PROCEDURE['name']})" in transcript

    llm, result, infer, trace, transcript = episode("hidden", 0, [
        {"tool_calls": [guided]}, {"tool_calls": [guided]},
    ])
    assert result.extra["methods_retrieved"] == [] and result.extra["methods_used"] == []
    assert all(record["result"] == {"error": "Method ID was not provided for this episode"} for record in trace)
    assert (result.steps, result.end_reason, infer.call_count) == (0, "max_turns", 0)
    assert "Method check" not in transcript


def test_program_proposal_tracks_only_shown_method_ids(catalog):
    from loongforge.embodied.agent.rsi.evolve import propose

    library, card, _ = catalog
    entry = library.publish(card, PROCEDURE)
    llm = ScriptedLLM([{"content": f"PLAN: Check the grasp.\nMETHODS: bad, {entry['id']}\n"
                                    "```python\ndef run(api):\n    pass\n```"}])
    proposal = propose(llm, "stack_blocks", methods=[entry])
    assert entry["id"] in proposal.prompt_text
    assert proposal.method_ids == [entry["id"]]
    assert not proposal.skill_ids


def test_model_revision_sees_previous_procedure(catalog):
    library, card, _ = catalog
    first = library.publish(card, PROCEDURE)
    changes = {**PROCEDURE, "steps": ["Check that the block rises with the gripper."]}
    llm = ScriptedLLM([{"content": json.dumps(changes)}])
    second = library.derive(llm, card)
    previous = json.loads(llm.sent[0][1]["content"][0]["text"])["previous"]
    assert previous[0]["steps"] == first["steps"]
    assert second["steps"] == changes["steps"]
    assert second["supersedes"] == first["id"]
    assert second["revision"] == 2

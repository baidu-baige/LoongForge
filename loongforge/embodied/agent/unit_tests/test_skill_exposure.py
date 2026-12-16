# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Transitive skill/experience provenance and independent verification layouts."""

import json
from types import SimpleNamespace

import pytest

from loongforge.embodied.agent.rsi import evolve, gate, loop, skills
from loongforge.embodied.agent.rsi.attribute import EpisodeReport, VersionReport
from loongforge.embodied.agent.rsi.experience import ExperienceStore, entry_exposure, source_digest

SOURCE = "def run(api):\n    api.log('observe and act')\n"
CONTEXT = {"task": "stack_bowls", "api": "exposure-test"}


def report(layouts=(0, 1)):
    return VersionReport(1, [
        EpisodeReport(layout, True, "success", 1.0, steps=10, record={"program_sha": source_digest(SOURCE)[:12]})
        for layout in layouts
    ])


def record(store, *, exposure=None, source=SOURCE):
    return store.record(
        source, report(), plan="use observed geometry", accepted=True, reason="baseline", help_cap=0,
        exposure=exposure,
    )


def test_inherited_exposure_survives_roundtrip_and_blocks_future_holdout(tmp_path):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [9])
    inherited = {"stack_bowls": [6, 5, 5], "stack_blocks": [9, 2]}
    entry = record(store, exposure=inherited)
    inherited["stack_bowls"].append(8)
    assert entry["schema"] == 1
    assert entry["exposed_layouts"] == [0, 1]
    assert entry["exposure"] == {"stack_bowls": [0, 1, 5, 6], "stack_blocks": [2, 9]}
    assert store.retrieve()[0]["exposure"] == entry["exposure"]
    assert ExperienceStore(tmp_path, CONTEXT, [0, 1], [5]).retrieve() == []
    assert store.retrieve(reserved=[6]) == []
    assert store.retrieve(reserved=[2])  # Other tasks' layout numbers remain independent.


def test_legacy_entries_derive_exposure_and_honor_reserved_layouts(tmp_path):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [9])
    entry = record(store)
    del entry["exposure"]
    (tmp_path / f"{entry['id']}.json").write_text(json.dumps(entry))
    retrieved = store.retrieve()
    assert len(retrieved) == 1
    assert entry_exposure(retrieved[0]) == {"stack_bowls": [0, 1]}
    assert store.retrieve(reserved=[1]) == []


@pytest.mark.parametrize("reserved_layout", [7, 9])
@pytest.mark.parametrize("exposure_task", ["stack_blocks", "stack_bowls"])
def test_previous_task_exposure_outside_dev_is_filtered_by_task(tmp_path, reserved_layout, exposure_task):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [9])
    inherited = {exposure_task: [reserved_layout, 42]}
    entry = record(store, exposure=inherited)
    retrieved = store.retrieve(reserved=[7, 8])
    if exposure_task == CONTEXT["task"]:
        assert retrieved == []
    else:
        assert [item["id"] for item in retrieved] == [entry["id"]]
        assert retrieved[0]["exposure"][exposure_task] == [reserved_layout, 42]


@pytest.mark.parametrize("exposure", [None, [], {"stack_bowls": [True]}, {"stack_bowls": ["0"]}, {"stack_bowls": []}])
def test_malformed_or_incomplete_exposure_is_not_retrieved(tmp_path, exposure):
    store = ExperienceStore(tmp_path, CONTEXT, [0, 1], [])
    entry = record(store)
    entry["exposure"] = exposure
    (tmp_path / f"{entry['id']}.json").write_text(json.dumps(entry))
    assert store.retrieve() == []


def test_loop_carries_all_shown_exposure_into_archive_and_published_skill(tmp_path, monkeypatch):
    args = loop.build_parser().parse_args([
        "--task", "stack_bowls", "--model", "fake", "--dev", "0-1", "--holdout", "9",
        "--skill-verify", "10-14", "--skill-library", str(tmp_path / "skills"),
        "--experience-dir", str(tmp_path / "memory"), "--out", str(tmp_path / "run"),
    ])
    current = loop.Loop(args)
    allowed = record(current.experience, exposure={"stack_blocks": [4], "stack_bowls": [5]})
    legacy = record(current.experience, source=SOURCE + "# legacy\n")
    del legacy["exposure"]
    (current.experience.directory / f"{legacy['id']}.json").write_text(json.dumps(legacy))
    blocked = record(current.experience, source=SOURCE + "# reserved\n", exposure={"stack_bowls": [10]})
    current.skill_cards = [
        {"exposure": {"stack_blocks": [2, 3]}},
        {"exposure": {"stack_cups": [6]}},
    ]
    captured = []
    published = []
    client = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, calls=0), served_model=None)
    monkeypatch.setattr(loop, "LLMClient", lambda config: client)

    def propose(*args, **kwargs):
        captured.append(kwargs)
        return evolve.Proposal(SOURCE, "baseline", "prompt", "reply")

    monkeypatch.setattr(evolve, "propose", propose)
    current.write_version(1, None, None, [])
    assert allowed["id"] in captured[0]["experience_text"]
    assert legacy["id"] in captured[0]["experience_text"]
    assert blocked["id"] not in captured[0]["experience_text"]
    assert len(captured[0]["skill_cards"]) == 2
    current._experience_sources[1] = SOURCE
    current.caps[1] = 0
    current._archive_experience(1, report(), "baseline", gate.Decision(True, "baseline"))
    archived = json.loads((current.experience.directory / f"{current._experience_records[-1]}.json").read_text())
    expected = {"stack_bowls": [0, 1, 5], "stack_blocks": [2, 3, 4], "stack_cups": [6]}
    assert archived["exposure"] == expected

    # A later proposal can inherit the earlier prompt through its parent even
    # after the original experience files and skill suggestions disappear.
    for path in current.experience.directory.glob("*.json"):
        path.unlink()
    current.skill_cards = []
    current.write_version(2, 1, report(), [])
    current._experience_sources[2] = SOURCE
    current.caps[2] = 0
    current._archive_experience(2, report(), "next", gate.Decision(True, "improved"))
    archived = json.loads((current.experience.directory / f"{current._experience_records[-1]}.json").read_text())
    assert archived["exposure"] == expected

    monkeypatch.setattr(skills, "discover", lambda *a: {"id": "new-skill", "name": "skill_new"})
    monkeypatch.setattr(
        skills,
        "verification_assessment",
        lambda *a: {
            "verdict": "verified",
            "reason": "",
            "trials": 5,
            "passes": 4,
            "skill": {"id": "new-skill", "disposition": "sound", "successful_calls": 4, "calls": 5},
        },
    )
    monkeypatch.setattr(current, "_blind_eval", lambda *a: report((10, 11, 12, 13, 14)))

    def publish(*args, **kwargs):
        published.append(kwargs)
        return kwargs

    monkeypatch.setattr(current.skill_library, "publish", publish)
    monkeypatch.setattr(current, "_record_artifact", lambda *args, **kwargs: None)
    result = current._discover_skill(2, report())
    assert result["status"] == "published"
    assert published[0]["exposure"] == {**expected, "stack_bowls": [0, 1, 5, 10, 11, 12, 13, 14]}

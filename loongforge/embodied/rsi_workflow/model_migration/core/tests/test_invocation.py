# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the natural-language skill invocation parser."""

import pytest

from loongforge.embodied.rsi_workflow.model_migration.core.invocation import (
    InvocationError,
    parse_invocation,
    parse_invocations,
)

MIGRATION = """1. 使用skill:model-adaptation对demo-brain0.7进行模型移植，
base_path = /workspace/base-a、/workspace/base-b、/workspace/base-c
transplant_path = /workspace/LoongForge
landing_dir = loongforge/embodied
scope = all
"""

ALIGNMENT = """2.使用precision-alignment对demo-brain0.7做精度对齐，
base_path = /workspace/base-a
transplant_path = /workspace/LoongForge
landing_dir = loongforge/embodied
scope = all
base_log_dir = /workspace/tmp/base_log
transplant_log_dir = /workspace/tmp/transplant_log
"""


def test_parses_migration_invocation():
    inv = parse_invocation(MIGRATION)
    assert inv.skill == "model-adaptation"
    assert inv.model == "demo-brain0.7"
    assert inv.paths("base_path") == (
        "/workspace/base-a",
        "/workspace/base-b",
        "/workspace/base-c",
    )
    assert inv.value("transplant_path") == "/workspace/LoongForge"
    assert inv.value("landing_dir") == "loongforge/embodied"
    assert inv.value("scope") == "all"


def test_parses_alignment_without_skill_prefix_and_with_log_dirs():
    inv = parse_invocation(ALIGNMENT)
    assert inv.skill == "precision-alignment"
    assert inv.model == "demo-brain0.7"
    assert inv.value("base_log_dir") == "/workspace/tmp/base_log"
    assert inv.value("transplant_log_dir") == "/workspace/tmp/transplant_log"


def test_parses_two_invocations_from_one_message():
    invs = parse_invocations(MIGRATION + "\n" + ALIGNMENT)
    assert [i.skill for i in invs] == ["model-adaptation", "precision-alignment"]


def test_fullwidth_equals_and_quoted_values():
    text = """使用skill:model-adaptation对 demo_model 进行模型移植
base_path ＝ "/data/base repo"
transplant_path = /work/target
landing_dir = loongforge/embodied
scope = all
"""
    inv = parse_invocation(text)
    assert inv.paths("base_path") == ("/data/base repo",)
    assert inv.value("transplant_path") == "/work/target"


def test_dataset_root_override_is_kept():
    text = MIGRATION + "dataset_root = /data/datasets/demo\n"
    inv = parse_invocation(text)
    assert inv.value("dataset_root") == "/data/datasets/demo"


@pytest.mark.parametrize(
    "text, missing",
    [
        ("使用skill:model-adaptation对m进行模型移植\ntransplant_path=/t\nlanding_dir=x\nscope=all", "base_path"),
        ("使用skill:model-adaptation对m进行模型移植\nbase_path=/b\nlanding_dir=x\nscope=all", "transplant_path"),
        ("使用skill:model-adaptation对m进行模型移植\nbase_path=/b\ntransplant_path=/t\nscope=all", "landing_dir"),
        ("使用skill:model-adaptation对m进行模型移植\nbase_path=/b\ntransplant_path=/t\nlanding_dir=x", "scope"),
    ],
)
def test_missing_required_param_raises(text, missing):
    with pytest.raises(InvocationError, match=missing):
        parse_invocation(text)


def test_placeholder_model_name_is_rejected():
    text = "使用skill:model-adaptation对[模型名]进行模型移植\nbase_path=/b\ntransplant_path=/t\nlanding_dir=x\nscope=all"
    with pytest.raises(InvocationError, match="placeholder"):
        parse_invocation(text)


def test_unknown_param_is_rejected():
    text = MIGRATION + "unknown_knob = 1\n"
    with pytest.raises(InvocationError, match="unknown_knob"):
        parse_invocation(text)


def test_unknown_scope_is_rejected():
    text = MIGRATION.replace("scope = all", "scope = everything")
    with pytest.raises(InvocationError, match="scope"):
        parse_invocation(text)


def test_non_skill_text_is_rejected():
    with pytest.raises(InvocationError):
        parse_invocation("please port the model")

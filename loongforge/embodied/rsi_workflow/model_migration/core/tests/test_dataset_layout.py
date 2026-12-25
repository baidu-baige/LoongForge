# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The dataset rule: one flat directory, at most one subdirectory named transforms."""

import json

import pytest

from loongforge.embodied.rsi_workflow.model_migration.core.dataset_layout import (
    LayoutConflict,
    apply_flatten,
    plan_flatten,
    validate_flat,
)


def test_flat_tree_is_valid(tmp_path):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "builder.py").write_text("x = 1\n")
    (root / "transforms").mkdir()
    (root / "transforms" / "ops.py").write_text("y = 2\n")
    assert validate_flat(root) == []
    plan = plan_flatten(root)
    assert plan.moves == ()


def test_plan_and_apply_flatten_nested_tree(tmp_path):
    root = tmp_path / "demo"
    (root / "deep" / "deeper").mkdir(parents=True)
    (root / "deep" / "deeper" / "reader.py").write_text("reader\n")
    (root / "deep" / "transforms").mkdir()
    (root / "deep" / "transforms" / "extra.py").write_text("extra\n")
    (root / "transforms").mkdir()
    (root / "transforms" / "base.py").write_text("base\n")
    (root / "keep.py").write_text("keep\n")

    plan = plan_flatten(root)
    assert plan.conflicts == ()
    assert {m.dst for m in plan.moves} == {root / "reader.py", root / "transforms" / "extra.py"}

    manifest = apply_flatten(plan, manifest_path=tmp_path / "manifest.json")
    assert manifest["moved"]
    assert (root / "reader.py").read_text() == "reader\n"
    assert (root / "transforms" / "extra.py").read_text() == "extra\n"
    assert validate_flat(root) == []
    assert not (root / "deep").exists()
    assert json.loads((tmp_path / "manifest.json").read_text())["root"] == str(root)


def test_conflict_blocks_apply_and_moves_nothing(tmp_path):
    root = tmp_path / "demo"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "keep.py").write_text("nested\n")
    (root / "keep.py").write_text("root\n")

    plan = plan_flatten(root)
    assert plan.conflicts
    with pytest.raises(LayoutConflict):
        apply_flatten(plan)
    assert (root / "nested" / "keep.py").exists()
    assert (root / "keep.py").read_text() == "root\n"


def test_validate_flags_extra_subdirectories(tmp_path):
    root = tmp_path / "demo"
    (root / "sub").mkdir(parents=True)
    violations = validate_flat(root)
    assert violations and "sub" in violations[0]


def test_missing_dir_is_a_violation(tmp_path):
    violations = validate_flat(tmp_path / "absent")
    assert violations and "does not exist" in violations[0]


def test_pycache_is_ignored_and_pruned(tmp_path):
    """Regenerated caches must not trip the flat-layout gate or be flattened."""
    root = tmp_path / "demo"
    (root / "__pycache__").mkdir(parents=True)
    (root / "__pycache__" / "builder.cpython-312.pyc").write_bytes(b"\x00")
    (root / "builder.py").write_text("builder\n")

    assert validate_flat(root) == []

    plan = plan_flatten(root)
    assert plan.conflicts == ()
    assert plan.moves == ()
    assert root / "__pycache__" in plan.dirs_to_delete

    apply_flatten(plan)
    assert not (root / "__pycache__").exists()
    assert (root / "builder.py").read_text() == "builder\n"
    assert validate_flat(root) == []

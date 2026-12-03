# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-name normalization and landing-path resolution."""

from pathlib import Path

from loongforge.embodied.rsi_workflow.model_migration.core.models import (
    dataset_dir_for,
    example_dir_for,
    model_name_candidates,
    normalize_model_name,
    resolve_model_package,
)


def test_normalizes_hyphen_and_dot_names():
    assert normalize_model_name("demo-brain0.7") == "demo_brain07"
    assert normalize_model_name("Demo-Brain-0.7") == "demo_brain07"
    assert normalize_model_name("demo_brain_0_7") == "demo_brain_0_7"
    assert normalize_model_name("  Qwen2.5-VL  ") == "qwen25_vl"


def test_candidates_cover_common_spellings():
    candidates = model_name_candidates("demo-brain0.7")
    assert "demo_brain07" in candidates
    assert "demo-brain0.7" in candidates
    assert candidates[0] == "demo_brain07"


def test_dataset_dir_uses_slug(tmp_path):
    landing = tmp_path / "loongforge" / "embodied"
    assert dataset_dir_for(landing, "demo-brain0.7") == landing / "data" / "datasets" / "demo_brain07"


def test_example_dir_uses_slug(tmp_path):
    transplant = tmp_path / "LoongForge"
    assert example_dir_for(transplant, "demo-brain0.7") == transplant / "examples" / "embodied" / "demo_brain07"


def test_resolve_model_package_finds_spelling_variants(tmp_path):
    landing = tmp_path / "loongforge" / "embodied"
    (landing / "model" / "demo_brain07").mkdir(parents=True)
    assert resolve_model_package(landing, "demo-brain0.7") == landing / "model" / "demo_brain07"


def test_resolve_model_package_returns_none_when_absent(tmp_path):
    assert resolve_model_package(Path(tmp_path), "missing-model") is None

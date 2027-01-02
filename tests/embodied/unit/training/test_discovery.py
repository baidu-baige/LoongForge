# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Cold imports and dummy inputs must work without building a model first."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from loongforge.models.catalog import (
    MODEL_CONFIG_REGISTRY,
    TrainingEngine,
    get_config_path,
    get_model_spec,
)
from tests.embodied.unit.training.recipes import build_recipe

_MODELS = Path(__file__).resolve().parents[4] / "configs/models"
_TORCH_RECIPES = [
    (family, name, path)
    for family, recipes in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].items()
    for name, path in recipes.items()
]


@pytest.mark.parametrize("family,name,path", _TORCH_RECIPES, ids=[row[1] for row in _TORCH_RECIPES])
def test_torch_catalog_entries(family: str, name: str, path: str) -> None:
    spec = get_model_spec(name)
    assert (spec.engine, spec.model_family, spec.yaml_file) == (TrainingEngine.TORCH, family, path)
    assert Path(get_config_path(spec)).resolve() == _MODELS / path
    cfg = yaml.safe_load((_MODELS / path).read_text())
    assert cfg["model"]["model_type"] == family
    assert isinstance(cfg["data"], dict)


class _DiscoveryFailure(AssertionError):
    pass


@pytest.mark.parametrize("program,signature", [
    (
        "from loongforge.data.embodied.transforms.collator import discover_preprocessors; discover_preprocessors()",
        "ImportError: cannot import name 'Gr00tN1d7DataCollator' from partially initialized module ",
    ),
    (
        # Resolve the unrelated GR00T cycle first, without importing the Cosmos model.
        "import loongforge.models.embodied.gr00t_n1_7; "
        "from loongforge.data.embodied.transforms.registry import get_transform_builder; "
        "get_transform_builder('cosmos3')",
        "ValueError: Unknown transform builder for model_type 'cosmos3'.",
    ),
], ids=["groot-import", "cosmos-registration"])
@pytest.mark.xfail(strict=True, raises=_DiscoveryFailure, reason="Data-only discovery depends on model import order")
def test_cold_discovery(program, signature):
    pytest.importorskip("lerobot")
    env = dict(os.environ, NO_ALBUMENTATIONS_UPDATE="1", HF_HUB_OFFLINE="1")
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=90, env=env)
    if result.returncode == 1 and result.stderr.strip().splitlines()[-1].startswith(signature):
        raise _DiscoveryFailure(signature)
    result.check_returncode()


# Explicit per-family representative and pinned missing attribute so registry order never alters expectations.
_DUMMY_CASES = (
    ("lingbot_va", "lingbot_va_robotwin", "state_dim"),
    ("lingbot_vla_v2", "lingbot_vla_v2", "state_dim"),
    ("pi05", "pi05", None),
    ("vlda", "vlda", None),
    ("Gr00tN1d6", "gr00t_n1_6", "image_size"),
    ("xvla", "xvla", "action_dim"),
    ("fastwam", "fastwam", "state_dim"),
    ("Gr00tN1d7", "gr00t_n1_7", "action_dim"),
    ("cosmos3", "cosmos3_nano", "image_size"),
    ("dreamzero", "dreamzero_lora_wan22_5b", "action_dim"),
    ("wall_oss_0_5", "wall_oss_0_5", "state_dim"),
    ("vpp2", "vpp2", "state_dim"),
    ("giga_brain07", "giga_brain07", "action_dim"),
)


def test_dummy_cases_cover_all_torch_families() -> None:
    assert {family for family, _, _ in _DUMMY_CASES} == set(MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH])


class _MissingDimension(AssertionError):
    pass


@pytest.mark.parametrize("name,missing", [
    pytest.param(name, missing, id=name, marks=pytest.mark.xfail(
        missing is not None, strict=True, raises=_MissingDimension, reason="Dummy VLA schema lacks a required dimension",
    ))
    for _, name, missing in _DUMMY_CASES
])
def test_dummy_input(name: str, missing: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.datasets.dummy_dataset import build_dummy_dataset

    trainer = build_recipe(name, tmp_path, monkeypatch)
    try:
        dataset = build_dummy_dataset(trainer.model_cfg, trainer.data_cfg, trainer.training_args)
    except AttributeError as exc:
        if exc.name and exc.name == missing:
            raise _MissingDimension(exc.name) from exc
        raise
    sample = dataset[0]
    assert sample["action"].shape == (trainer.model_cfg.action_horizon, trainer.model_cfg.action_dim)
    assert sample["state"].shape == (1, trainer.model_cfg.state_dim)

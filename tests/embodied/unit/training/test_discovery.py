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


# Pin the missing field, not just AttributeError, so a different failure stays red.
_MISSING = {
    "lingbot_va_robotwin": "state_dim", "lingbot_vla_v2": "state_dim", "gr00t_n1_6": "image_size",
    "xvla": "action_dim", "fastwam": "state_dim", "gr00t_n1_7": "action_dim", "cosmos3_nano": "image_size",
    "dreamzero_lora_wan22_5b": "action_dim", "wall_oss_0_5": "state_dim", "vpp2": "state_dim",
    "giga_brain07": "action_dim",
}


class _MissingDimension(AssertionError):
    pass


@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.xfail(
        name in _MISSING, strict=True, raises=_MissingDimension, reason="Dummy VLA schema lacks a required dimension",
    ))
    for recipes in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].values() for name in [next(iter(recipes))]
])
def test_dummy_input(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.datasets.dummy_dataset import build_dummy_dataset

    trainer = build_recipe(name, tmp_path, monkeypatch)
    try:
        dataset = build_dummy_dataset(trainer.model_cfg, trainer.data_cfg, trainer.training_args)
    except AttributeError as exc:
        if exc.name and exc.name == _MISSING.get(name):
            raise _MissingDimension(exc.name) from exc
        raise
    sample = dataset[0]
    assert sample["action"].shape == (trainer.model_cfg.action_horizon, trainer.model_cfg.action_dim)
    assert sample["state"].shape == (1, trainer.model_cfg.state_dim)

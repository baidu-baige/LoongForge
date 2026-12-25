# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Engine-independent catalog checks. Hydra composition does not instantiate models."""

from pathlib import Path

import pytest

from loongforge.models.catalog import (
    MODEL_CONFIG_REGISTRY,
    TrainingEngine,
    get_config_from_model_name,
    get_config_path,
    get_model_spec,
)

_MODELS = Path(__file__).resolve().parents[4] / "configs/models"
_RECIPES = [
    (engine, family, name, path)
    for engine, families in MODEL_CONFIG_REGISTRY.items()
    for family, recipes in families.items()
    for name, path in recipes.items()
]


@pytest.mark.parametrize("engine,family,name,path", _RECIPES, ids=[row[2] for row in _RECIPES])
def test_registered_config(
    engine: str, family: str, name: str, path: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_model_spec(name)
    assert (spec.engine, spec.model_family, spec.yaml_file) == (engine, family, path)
    assert Path(get_config_path(spec)).resolve() == _MODELS / path
    if engine == TrainingEngine.MEGATRON:
        hydra = pytest.importorskip("hydra")
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf.basecontainer import BaseContainer

        directory, stem = get_config_from_model_name(name)
        prev_hydra = GlobalHydra.instance().hydra
        GlobalHydra.instance().clear()
        monkeypatch.setattr(BaseContainer, "_resolvers", BaseContainer._resolvers.copy())
        try:
            with hydra.initialize_config_dir(config_dir=directory, version_base=None):
                cfg = hydra.compose(config_name=stem)
        finally:
            GlobalHydra.instance().hydra = prev_hydra
        assert "_target_" in cfg or "model" in cfg
    else:
        import yaml

        cfg = yaml.safe_load((_MODELS / path).read_text())
        assert cfg["model"]["model_type"] == family
        assert isinstance(cfg["data"], dict)


def test_catalog_preserves_existing_global_hydra(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("hydra")
    from hydra.core.global_hydra import GlobalHydra

    sentinel = object()
    monkeypatch.setattr(GlobalHydra.instance(), "hydra", sentinel)
    engine, family, name, path = next(row for row in _RECIPES if row[0] == TrainingEngine.MEGATRON)
    with pytest.MonkeyPatch.context() as inner:
        test_registered_config(engine, family, name, path, inner)
    assert GlobalHydra.instance().hydra is sentinel


def test_additional_yaml_files_are_parseable() -> None:
    """Include explicit overrides, components and converters without treating them as launchable recipes."""
    omega = pytest.importorskip("omegaconf")
    registered = {_MODELS / path for _, _, _, path in _RECIPES}
    for path in sorted(set(_MODELS.rglob("*.yaml")) - registered):
        assert omega.OmegaConf.is_dict(omega.OmegaConf.load(path)), path

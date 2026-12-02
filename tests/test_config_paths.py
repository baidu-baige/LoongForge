# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType

import pytest

import loongforge.config_paths as config_paths
from loongforge.config_paths import config_root, resolve_config


def test_known_model_configuration_resolves():
    root = config_root()
    qwen3 = resolve_config("configs/models/qwen3")

    assert root.name == "configs" or root.name == "_configs"
    assert qwen3.is_dir()
    assert list(qwen3.glob("*.yaml"))


@pytest.fixture
def sft_utils(monkeypatch):
    utils_path = Path(__file__).resolve().parents[1] / "loongforge/utils/utils.py"
    package = ModuleType("loongforge.utils")
    package.__path__ = [str(utils_path.parent)]
    torch = ModuleType("torch")
    torch.__version__ = "0.0.0"
    monkeypatch.setitem(sys.modules, "loongforge.utils", package)
    monkeypatch.setitem(sys.modules, "torch", torch)
    name = "loongforge.utils._dataset_config_test"
    spec = spec_from_file_location(name, utils_path)
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("packaged", [False, True])
@pytest.mark.parametrize("config_name", ["sft_dataset_config.yaml", "sft_dataset_config.yml", None])
def test_sft_default_configuration_resolves(sft_utils, tmp_path, monkeypatch, packaged, config_name):
    package_root = tmp_path / "loongforge"
    root = package_root / "_configs" if packaged else tmp_path / "configs"
    data_root = root / "data"
    data_root.mkdir(parents=True)
    monkeypatch.setattr(config_paths, "__file__", str(package_root / "config_paths.py"))
    monkeypatch.setattr(sft_utils, "__file__", str(package_root / "utils/utils.py"))
    expected = None
    if config_name is not None:
        config = data_root / config_name
        config.write_text("datasets: []\n")
        expected = str(config)

    assert sft_utils.get_default_sft_dataset_config() == expected


def test_sft_default_configuration_without_config_root(sft_utils, tmp_path, monkeypatch):
    package_root = tmp_path / "loongforge"
    monkeypatch.setattr(config_paths, "__file__", str(package_root / "config_paths.py"))
    monkeypatch.setattr(sft_utils, "__file__", str(package_root / "utils/utils.py"))

    assert sft_utils.get_default_sft_dataset_config() is None

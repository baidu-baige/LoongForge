# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""GR00T-N1.7 catalog, data routing and tower trainability constraints."""

from pathlib import Path
import sys

import pytest

from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import GrootN1d7Preprocessor
from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_transform import build_groot_n1_7_transforms
from loongforge.data.embodied.transforms import collator, registry
from loongforge.models.catalog import get_model_spec
from loongforge.models.embodied.composable.factory import Gr00tN1d7ArchConfig, Gr00tN1d7ArchModel
from loongforge.models.embodied.registry import MODEL_REGISTRY
from loongforge.training import torch_args


@pytest.mark.parametrize("option", [dict(tune_top_llm_layers=2), dict(tune_top_llm_layers=-1),
                                     dict(tune_visual=True), dict(tune_llm=True)])
def test_frozen_tower_only(option):
    with pytest.raises(ValueError, match="Frozen VLM"):
        Gr00tN1d7ArchConfig(**option)


def test_training_config(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    path = root / "configs/models/gr00t_n1_7/composable/gr00t_n1_7.yaml"
    assert get_model_spec("gr00t_n1_7").model_family == "Gr00tN1d7"
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(torch_args, setter, lambda _: None)
    monkeypatch.setattr(sys, "argv", ["train", "--model-name", "gr00t_n1_7", "--config-file", str(path),
                                      "model.geometry.action_horizon=24", "model.geometry.action_dim=64"])
    _, cfg, data = torch_args.parse_train_args()
    assert MODEL_REGISTRY[cfg.model_type] is Gr00tN1d7ArchModel
    assert collator._PREPROCESSOR_REGISTRY[cfg.model_type] is GrootN1d7Preprocessor
    assert registry.get_transform_builder(cfg.model_type) is build_groot_n1_7_transforms
    policy = GrootN1d7Preprocessor.from_config(cfg, data).policy_cfg
    assert policy.max_action_dim == 64 and policy.action_horizon == 24
    spec = cfg.build_spec()
    assert not spec.geometry.has_video and spec.stream_names == ("action",)
    assert spec.diffusion.schedule.velocity_sign == -1
    sampler = spec.diffusion.sampler_for("action")
    assert sampler.distribution.one_minus and sampler.distribution.scale == 0.999


@pytest.mark.parametrize("config", ["", "gr00t_n1_7.yaml", "composable/gr00t_n1_7.yaml"])
def test_launcher_matches_catalog(config, tmp_path):
    import os
    import subprocess

    root = Path(__file__).resolve().parents[3]
    script = root / "examples/gr00t_n1_7/finetuning/run_gr00t_n1_7_ddp_finetune.sh"
    path = str(root / "configs/models/gr00t_n1_7" / config) if config else ""
    env = dict(os.environ, CONFIG_FILE=path, PATH=f"{tmp_path}:{os.environ['PATH']}")
    for name, command in (("python", "exit 0"), ("torchrun", 'printf "%s\\n" "$@"')):
        stub = tmp_path / name
        stub.write_text(f"#!/bin/bash\n{command}\n")
        stub.chmod(0o755)
    output = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True, check=True, timeout=30)
    args = output.stdout.splitlines()
    selected = get_model_spec("gr00t_n1_7", config_file=path or None)
    composable = selected.model_family == "gr00t_n1_7_composable"
    assert ("--config-file" in args) == bool(path)
    if path:
        assert args[args.index("--config-file") + 1] == path
    assert ("--cuda-graph-impl" in args) != composable
    assert any(arg.startswith("model.model_name=") for arg in args) == composable

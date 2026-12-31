# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pi05 catalog, schema, data registration and launch-script integration."""

from dataclasses import replace
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from loongforge.data.embodied.pi05.transforms.pi05_collator import Pi05Preprocessor
from loongforge.data.embodied.pi05.transforms.pi05_transform import build_pi05_transforms
from loongforge.data.embodied.transforms import collator, registry
from loongforge.models.catalog import get_config_path, get_model_spec
from loongforge.models.embodied.composable.factory.pi05 import Pi05ArchConfig, Pi05ArchModel
from loongforge.models.embodied.registry import MODEL_REGISTRY
from loongforge.training.torch_args import _import_catalog_ref

from test_composable_pi05_parity import tiny_config

ROOT = Path(__file__).resolve().parents[3]


def test_catalog_reuses_public_name_and_legacy_default():
    legacy = get_model_spec("pi05")
    selected = get_model_spec("pi05", config_file="configs/models/pi05/composable/pi05.yaml")
    assert legacy.model_family == "pi05"
    assert selected.model_family == "pi05_composable"
    assert _import_catalog_ref(selected.model_config_cls) is Pi05ArchConfig
    yaml = OmegaConf.load(get_config_path(selected))
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Pi05ArchConfig), yaml.model))
    spec = cfg.build_spec()
    assert not spec.geometry.has_video
    assert spec.geometry.static_seq_len == 2 * 256 + 200
    assert cfg.action_horizon == 50 and cfg.max_action_dim == 32
    assert cfg.provider_kwargs() == {"action_dim": 7, "max_token_len": 200, "num_images": 2}
    assert MODEL_REGISTRY["pi05_composable"] is Pi05ArchModel
    assert spec.stream_names == ("vlm", "action")
    assert spec.token_labels is None
    assert spec.symmetric_padding
    assert spec.attention_backend == "flex"


def test_data_registrations_reuse_legacy_pipeline():
    assert collator._PREPROCESSOR_REGISTRY["pi05_composable"] is Pi05Preprocessor
    assert registry._TRANSFORM_BUILDER_REGISTRY["pi05_composable"] is build_pi05_transforms


@pytest.mark.parametrize("overrides,match", [
    ({"action_dim": 8}, "action_dim"),
    ({"num_images": 0}, "num_images"),
    ({"geometry": {"static_seq_len": 3, "action_dim": 7, "action_horizon": 4}}, "prefix"),
    ({"streams": {"action": {"num_layers": 3}}}, "equal layer"),
    ({"streams": {"vlm": {"vision_patch_size": 3}}}, "multiple"),
    ({"streams": {"vlm": {"typo": 3}}}, "does not consume"),
])
def test_invalid_model_declarations_fail_before_allocation(overrides, match):
    cfg = tiny_config()
    updates = {}
    for key, value in overrides.items():
        if key == "streams":
            streams = {name: dict(values) for name, values in cfg.streams.items()}
            for name, values in value.items():
                streams.setdefault(name, {}).update(values)
            updates[key] = streams
        else:
            updates[key] = value
    with pytest.raises(ValueError, match=match):
        replace(cfg, **updates).build_spec()


def test_finetuning_scripts_offer_config_override():
    for script in (ROOT / "examples/pi05/finetuning").glob("*.sh"):
        text = script.read_text()
        assert 'MODEL_CONFIG_ARGS+=(--config-file "$CONFIG_FILE")' in text, script
        if "--activation-checkpoint-module-patterns" in text:
            assert 'core.blocks.vlm.vision_tower.vision_model.encoder.layers.*' in text
        if script.name == "run_pi05_fsdp_finetune.sh":
            assert '"${LEGACY_MODEL_ARGS[@]}"' in text



def test_parser_resolves_composable_recipe_and_checks_static_sizes(monkeypatch):
    import sys

    from loongforge.training import torch_args

    args = [
        "train", "--model-name", "pi05", "--config-file",
        str(ROOT / "configs/models/pi05/composable/pi05.yaml"),
        "model.geometry.action_horizon=30", "model.num_images=3", "data.num_images=3",
    ]
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(torch_args, setter, lambda _: None)
    monkeypatch.setattr(sys, "argv", args)
    _, cfg, _ = torch_args.parse_train_args()
    assert cfg.action_horizon == 30
    assert cfg.build_spec().geometry.static_seq_len == 3 * 256 + 200
    monkeypatch.setattr(sys, "argv", args + ["data.max_token_len=3"])
    with pytest.raises(ValueError, match="max_token_len"):
        torch_args.parse_train_args()



@pytest.mark.parametrize("composable", [False, True])
@pytest.mark.parametrize("name", [
    "run_pi05_ddp_finetune.sh", "run_pi05_ddp_zero1_finetune.sh", "run_pi05_fsdp_finetune.sh",
    "run_pi05_libero_ddp_finetune.sh", "run_pi05_robotwin_ddp_finetune.sh",
])
def test_launch_arguments_merge_with_selected_schema(tmp_path, name, composable):
    """Execute only shell argument assembly, replacing torchrun with a recorder."""
    import json
    import os
    import subprocess

    from loongforge.models.embodied.pi05.model_configuration_pi05 import Pi05ModelConfig

    recorder = tmp_path / "torchrun"
    recorder.write_text(
        "#!/usr/bin/env python3\nimport json,sys\nprint('RECORDED_ARGS=' + json.dumps(sys.argv[1:]))\n"
    )
    recorder.chmod(0o755)
    config = str(ROOT / "configs/models/pi05/composable/pi05.yaml") if composable else ""
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
           "LOONGFORGE_PATH": str(ROOT), "CONFIG_FILE": config}
    result = subprocess.run(
        ["bash", str(ROOT / "examples/pi05/finetuning" / name)], env=env, text=True,
        capture_output=True, check=True, timeout=30,
    )
    line = next(line for line in result.stdout.splitlines() if line.startswith("RECORDED_ARGS="))
    args = json.loads(line.removeprefix("RECORDED_ARGS="))
    assert ("--config-file" in args) == composable
    schema = Pi05ArchConfig if composable else Pi05ModelConfig
    overrides = [arg for arg in args if "=" in arg and arg.startswith("model.")]
    model_overrides = OmegaConf.from_dotlist(overrides).get("model", {})
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(schema), model_overrides))
    if composable and "robotwin" in name:
        assert cfg.action_horizon == 30 and cfg.num_images == 3 and cfg.action_dim == 14
    if composable and "libero" in name:
        assert cfg.action_horizon == 10

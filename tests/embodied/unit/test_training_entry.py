# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training entry dispatch tests."""

import re
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from loongforge import train
from loongforge.models import catalog
from loongforge.training import trainer_builder


class TrainingEntryTests(unittest.TestCase):
    def test_model_name_selects_engine_and_forwards_original_arguments(self):
        cases = (
            (["--model-name", "GR00T-N1-6"], "torch"),
            (["--model-name", "pi05", "--config-file", "custom.yaml"], "torch"),
            (["--model-name", "qwen3-8b"], "megatron"),
            (["--config-file", "model.yaml"], "megatron"),
            ([], "megatron"),
            (["--help", "--model-name", "pi05"], "megatron"),
            (["--model-name", "pi05", "-h", "--model-name", "qwen3-8b"], "torch"),
            (["--model-name"], "megatron"),
            (["--model-n", "pi05"], "megatron"),
            (["--model-name", "qwen3-8b", "--model-name", "pi05"], "torch"),
            (["--model-name", "pi05", "--", "--model-name", "qwen3-8b"], "torch"),
        )
        for flags, engine in cases:
            with self.subTest(flags=flags):
                def build(selected_engine: str) -> Mock:
                    self.assertEqual(selected_engine, engine)
                    self.assertEqual(sys.argv, ["train.py", *flags])
                    return trainer

                trainer = Mock()
                with patch.object(sys, "argv", ["train.py", *flags]), patch.object(train, "build_model_trainer", build):
                    train.main()
                trainer.train.assert_called_once_with()

    def test_unknown_model_stops_before_trainer_construction(self):
        with (
            patch.object(sys, "argv", ["train.py", "--model-name", "unknown"]),
            patch.object(train, "build_model_trainer") as build,
            self.assertRaisesRegex(KeyError, "Unknown model_name"),
        ):
            train.main()
        build.assert_not_called()

    def _parse_torch_args(self, argv):
        pytest.importorskip("torch")
        from loongforge.training.torch_args import build_arg_parser

        return build_arg_parser().parse_args(argv)

    def test_torch_parser_accepts_an_explicit_phase(self):
        self.assertEqual(
            self._parse_torch_args(["--training-phase", "pretrain"]).training_phase,
            "pretrain",
        )

    def test_torch_parser_rejects_unknown_phase_and_abbreviations(self):
        for argv in (["--training-phase", "rl"], ["--model-n", "pi05"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self._parse_torch_args(argv)


@pytest.fixture
def torch_training_config(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from loongforge.engines.torch.utils import global_vars

    monkeypatch.setattr(global_vars, "_EMBODIED_TRAINING_ARGS", None)
    monkeypatch.setattr(global_vars, "_EMBODIED_MODEL_CONFIG", None)
    monkeypatch.setattr(global_vars, "_EMBODIED_DATA_CONFIG", None)


@pytest.mark.parametrize(("family", "model_class", "data_class", "data_field"), [
    ("xvla", "XvlaModelConfig", "XvlaDataConfig", "num_image_views"),
    ("cosmos3", "Cosmos3ModelConfig", "Cosmos3DroidConfig", "action_chunk_length"),
])
@pytest.mark.usefixtures("torch_training_config")
def test_torch_variant_requires_only_a_catalog_yaml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, family: str, model_class: str, data_class: str, data_field: str,
) -> None:
    """New variants use their family schemas even when the YAML is in a subdirectory."""
    if family == "cosmos3":
        pytest.importorskip("lerobot")
    from loongforge.training.torch_args import parse_train_args

    filename = tmp_path / family / "variants" / "small.yaml"
    filename.parent.mkdir(parents=True)
    filename.write_text(f"model:\n  model_type: {family}\ndata:\n  {data_field}: 2\n", encoding="utf-8")
    monkeypatch.setattr(catalog, "_CONFIGS_DIR", tmp_path)
    variants = catalog.MODEL_CONFIG_REGISTRY[catalog.TrainingEngine.TORCH][family]
    monkeypatch.setitem(variants, "small_variant", filename.relative_to(tmp_path).as_posix())
    monkeypatch.setattr(sys, "argv", ["train.py", "--model-name", "small_variant", "--no-save-training-state"])

    _, model, data = parse_train_args()
    assert (type(model).__name__, type(data).__name__) == (model_class, data_class)
    assert model.model_type == family
    assert getattr(data, data_field) == 2


@pytest.mark.parametrize(("model_name", "config_file", "family"), [
    ("fastwam", None, "fastwam"),
    ("fastwam", "my/fastwam.yaml", "fastwam"),
    ("fastwam", "configs/models/fastwam/composable/fastwam.yaml", "fastwam_composable"),
    ("fastwam", "/elsewhere/composable/mine.yaml", "fastwam_composable"),
    ("fastwam", "my/composable_old/fastwam.yaml", "fastwam"),
    ("fastwam", "my/composable.yaml", "fastwam"),
    ("vpp2", None, "vpp2"),
    ("vpp2", "configs/models/vpp2/composable/vpp2.yaml", "vpp2_composable"),
    ("lingbot_va_libero", None, "lingbot_va"),
    ("lingbot_va_libero", "configs/models/lingbot_va/composable/lingbot_va_libero.yaml", "lingbot_va_composable"),
    ("lingbot_va_robotwin", None, "lingbot_va"),
    ("lingbot_va_robotwin", "configs/models/lingbot_va/composable/lingbot_va_robotwin.yaml", "lingbot_va_composable"),
    ("internw0_delta", None, "internw0_delta"),
    ("internw0_delta", "my/internw0_delta.yaml", "internw0_delta"),
    ("pi05", "/elsewhere/composable/pi05.yaml", "pi05"),
])
def test_composable_directory_selects_between_bindings_of_one_name(
    model_name: str, config_file: str | None, family: str,
) -> None:
    """A name with two bindings is resolved by a ``composable`` directory in the path."""
    assert catalog.get_model_spec(model_name, config_file).model_family == family


@pytest.mark.parametrize(("model_name", "composable", "model_class", "model_type"), [
    ("fastwam", False, "FastWAMModelConfig", "fastwam"),
    ("fastwam", True, "FastwamConfig", "fastwam_composable"),
    ("lingbot_va_libero", False, "LingBotVAModelConfig", "lingbot_va"),
    ("lingbot_va_libero", True, "LingBotVAConfig", "lingbot_va_composable"),
])
@pytest.mark.usefixtures("torch_training_config")
def test_torch_parser_keeps_legacy_and_composable_behind_one_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    model_name: str, composable: bool, model_class: str, model_type: str,
) -> None:
    """The legacy default stays, and a composable recipe copied elsewhere still selects composable."""
    from loongforge.training.torch_args import parse_train_args

    argv = ["train.py", "--model-name", model_name, "--no-save-training-state"]
    if composable:
        recipe = catalog.get_config_path(catalog.get_model_spec(model_name, "composable/recipe.yaml"))
        copy = tmp_path / "composable" / "recipe.yaml"
        copy.parent.mkdir()
        copy.write_text(Path(recipe).read_text(encoding="utf-8"), encoding="utf-8")
        argv += ["--config-file", str(copy)]
    monkeypatch.setattr(sys, "argv", argv)

    _, model, _ = parse_train_args()
    assert (type(model).__name__, model.model_type) == (model_class, model_type)


@pytest.mark.parametrize(("model_name", "options", "optimizer", "enabled"), [
    ("pi05", (), "AdamW", False),
    ("pi05", (), "muon", False),
    ("pi05", ("--use-tensor-wise-optimizer",), "AdamW", True),
    ("lingbot_vla_v2", (), "muon", True),
    (
        "gr00t_n1_6",
        ("--use-tensor-wise-optimizer", "--cuda-graph-scope", "per_microbatch"),
        "AdamW",
        True,
    ),
])
@pytest.mark.usefixtures("torch_training_config")
def test_torch_parser_resolves_tensor_wise_options(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    options: tuple[str, ...],
    optimizer: str,
    enabled: bool,
) -> None:
    from loongforge.engines.torch.utils.global_vars import get_training_args
    from loongforge.training.torch_args import parse_train_args

    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", model_name, "--distributed-strategy", "ddp",
        "--optimizer", optimizer, "--no-save-training-state", *options,
    ])
    training_args, _, _ = parse_train_args()
    assert training_args.use_tensor_wise_optimizer is enabled
    assert training_args.training_phase == "sft"
    assert training_args.distributed_strategy == "ddp"
    assert training_args.optimizer == optimizer
    assert get_training_args() is training_args
    with pytest.raises(FrozenInstanceError):
        training_args.use_tensor_wise_optimizer = not enabled


@pytest.mark.usefixtures("torch_training_config")
def test_torch_family_validation_uses_final_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from loongforge.training.torch_args import parse_train_args

    config = tmp_path / "model.yaml"
    config.write_text("model:\n  model_type: lingbot_vla_v2\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", "pi05", "--config-file", str(config),
        "--distributed-strategy", "ddp", "--no-save-training-state", "model.model_type=pi05",
    ])
    training_args, model_config, _ = parse_train_args()
    assert model_config.model_type == "pi05"
    assert not training_args.use_tensor_wise_optimizer


@pytest.mark.parametrize(("yaml_family", "overrides"), [
    ("lingbot_vla_v2", ()),
    ("pi05", ("model.model_type=lingbot_vla_v2",)),
])
def test_torch_rejects_mismatched_model_family(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, yaml_family: str, overrides: tuple[str, ...],
) -> None:
    """A Pi05 config cannot be used to construct a LingBot model."""
    from loongforge.training.torch_args import parse_train_args

    config = tmp_path / "model.yaml"
    config.write_text(f"model:\n  model_type: {yaml_family}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["train.py", "--model-name", "pi05", "--config-file", str(config), *overrides])
    with pytest.raises(ValueError, match="--model-name 'pi05'.*model.model_type is 'lingbot_vla_v2'"):
        parse_train_args()


@pytest.mark.parametrize(("model_name", "options", "trainer_name"), [
    ("pi05", (), "FinetuneTrainer"),
    ("pi05", ("--use-tensor-wise-optimizer",), "FinetuneTrainer"),
    ("lingbot_vla_v2", (), "LingbotVlaV2Trainer"),
    ("gr00t_n1_6", ("--use-tensor-wise-optimizer",), "GrootN1d6Trainer"),
])
@pytest.mark.usefixtures("torch_training_config")
def test_torch_builder_keeps_family_trainer_with_tensor_wise(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    options: tuple[str, ...],
    trainer_name: str,
) -> None:
    pytest.importorskip("tensorboard")
    pytest.importorskip("lerobot")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", model_name, "--distributed-strategy", "ddp",
        "--no-save-training-state", *options,
    ])
    trainer = trainer_builder.build_model_trainer("torch")
    assert type(trainer).__name__ == trainer_name


@pytest.mark.parametrize("strategy_options", [
    (),
    ("--distributed-strategy", "deepspeed"),
])
@pytest.mark.usefixtures("torch_training_config")
def test_torch_builder_requires_ddp_for_tensor_wise(
    monkeypatch: pytest.MonkeyPatch,
    strategy_options: tuple[str, ...],
) -> None:
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", "pi05", "--use-tensor-wise-optimizer", *strategy_options,
    ])
    with pytest.raises(ValueError, match="--use-tensor-wise-optimizer requires --distributed-strategy=ddp"):
        trainer_builder.build_model_trainer("torch")


@pytest.mark.parametrize(("model_name", "options", "message"), [
    ("lingbot_vla_v2", ("--no-use-tensor-wise-optimizer",), "Remove --no-use-tensor-wise-optimizer"),
    (
        "pi05", ("--use-tensor-wise-optimizer", "--zero-optimizer"),
        "--use-tensor-wise-optimizer is incompatible with --zero-optimizer",
    ),
    (
        "gr00t_n1_6",
        ("--use-tensor-wise-optimizer", "--cuda-graph-impl", "local", "--cuda-graph-scope", "per_microbatch"),
        "--cuda-graph-scope=per_microbatch on GR00T N1.6",
    ),
    ("gr00t_n1_7", ("--use-tensor-wise-optimizer",), "GR00T N1.7 builds its own optimizer"),
    ("lingbot_va_libero", ("--use-tensor-wise-optimizer",), "LingBot-VA requires nested FSDP"),
    ("vlda", ("--use-tensor-wise-optimizer",), "VLDA uses its own checkpoint protocol"),
])
@pytest.mark.usefixtures("torch_training_config")
def test_torch_builder_rejects_tensor_wise_conflicts_during_parsing(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    options: tuple[str, ...],
    message: str,
) -> None:
    if model_name == "gr00t_n1_7":
        pytest.importorskip("lerobot")
    from loongforge.training import torch_args

    set_training_args = Mock()
    monkeypatch.setattr(torch_args, "set_training_args", set_training_args)
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", model_name, "--distributed-strategy", "ddp",
        "--no-save-training-state", *options,
    ])
    with pytest.raises(ValueError, match=re.escape(message)):
        trainer_builder.build_model_trainer("torch")
    set_training_args.assert_not_called()


def test_torch_builder_treats_old_trainer_option_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(sys, "argv", ["train.py", "--model-name", "pi05", "--trainer-type", "TensorWiseTrainer"])
    with pytest.raises(SystemExit) as error:
        trainer_builder.build_model_trainer("torch")
    assert error.value.code == 2
    assert "unrecognized arguments: --trainer-type" in capsys.readouterr().err


def test_builder_uses_the_registered_phase_of_the_selected_engine(monkeypatch):
    recipe = Mock()
    args = SimpleNamespace(model_name="qwen3-8b", model_family="qwen3", training_phase="pretrain")
    monkeypatch.setattr(
        trainer_builder,
        "TRAINERS_BY_ENGINE",
        {"megatron": {"qwen3": {"pretrain": recipe}}, "torch": {}},
    )
    monkeypatch.setitem(
        trainer_builder.ENGINES,
        "megatron",
        lambda: ("qwen3", "pretrain", (args,)),
    )
    trainer_builder.build_model_trainer("megatron")
    recipe.assert_called_once_with(args)


@pytest.mark.parametrize(("family", "phase", "message"), [
    ("unregistered", "pretrain", "Not found trainer for family: unregistered"),
    ("phase_demo", "pretrain", "Loongforge not support pretrain phase for family phase_demo"),
])
def test_unregistered_family_or_phase_is_rejected(monkeypatch, family, phase, message):
    monkeypatch.setitem(trainer_builder.TRAINERS_BY_ENGINE, "torch", {"phase_demo": {"sft": Mock()}})
    monkeypatch.setitem(trainer_builder.ENGINES, "torch", lambda: (family, phase, ()))
    with pytest.raises(ValueError, match=message):
        trainer_builder.build_model_trainer("torch")


@pytest.mark.parametrize(("engine", "family"), [
    ("torch", []),
    ("megatron", ["pi05", " "]),
])
def test_registration_requires_non_empty_families(engine: str, family: str | list[str]) -> None:
    with pytest.raises(ValueError, match="model_family must contain one or more non-empty families"):
        trainer_builder.register_model_trainer(family, "sft", engine=engine)


def test_recipe_registry_keeps_family_case_and_override_rules(monkeypatch):
    registry = {}
    monkeypatch.setitem(trainer_builder.TRAINERS_BY_ENGINE, "megatron", registry)
    original = Mock(__name__="original")
    replacement = Mock(__name__="replacement")
    sft = Mock(__name__="sft")
    register = trainer_builder.register_model_trainer
    assert register(["LLAMA", "qwen3"], "pretrain", engine="megatron")(original) is original
    assert registry == {
        "llama": {"pretrain": original},
        "qwen3": {"pretrain": original},
    }
    register("llama", "pretrain", engine="megatron")(replacement)
    assert registry["llama"]["pretrain"] is original
    register("llama", "pretrain", override=True, engine="megatron")(replacement)
    assert registry["llama"]["pretrain"] is replacement
    assert register("LLAMA", "sft", training_func=sft, engine="megatron") is None
    assert registry["llama"]["sft"] is sft


if __name__ == "__main__":
    unittest.main()

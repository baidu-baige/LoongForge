# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training entry dispatch tests."""

import argparse
import io
import re
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from loongforge import train
from loongforge.training import trainer_builder


@pytest.mark.parametrize(("argv", "engine"), [
    (["train.py", "--model-name", "GR00T-N1-6"], "torch"),
    (["train.py", "--model-name", "pi05", "--config-file", "custom.yaml"], "torch"),
    (["train.py", "--model-name", "qwen3-8b"], "megatron"),
    (["train.py", "--config-file", "model.yaml"], "megatron"),
    (["train.py"], "megatron"),
    (["train.py", "--help"], "megatron"),
    (["train.py", "--model-name", "unknown"], None),
])
def test_model_name_selects_the_default_engine(argv, engine):
    trainer = Mock()
    with (
        patch.object(sys, "argv", argv),
        patch.object(train, "build_model_trainer", return_value=trainer) as build,
    ):
        if engine is None:
            with pytest.raises(KeyError, match="Unknown model_name"):
                train.main()
            build.assert_not_called()
            return
        train.main()
    build.assert_called_once_with(engine)
    trainer.train.assert_called_once_with()


def _builder_that_parses(parsed, engines):
    """Emulate an engine parser: record the engine, then parse the argv."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model-name")

    def build(engine):
        engines.append(engine)
        parsed.append(parser.parse_known_args())
        return Mock()

    return build


class TrainingEntryTests(unittest.TestCase):
    def test_help_and_missing_values_reach_the_engine_parser(self):
        cases = (
            (["--help", "--model-name"], "megatron", 0),
            (["--help", "--model-name", "pi05"], "megatron", 0),
            (["--model-name", "pi05", "--help", "--model-name"], "torch", 0),
            (["--model-name", "pi05", "--help", "--model-name", "qwen3-8b"], "torch", 0),
            (["--model-name", "qwen3-8b", "-h", "--model-name", "pi05"], "megatron", 0),
            (["--model-n", "pi05", "--help", "--model-name"], "megatron", 0),
            (["--model-name"], "megatron", 2),
        )
        for argv, engine, exit_code in cases:
            with self.subTest(argv=argv):
                engines, parsed = [], []
                with (
                    patch.object(sys, "argv", ["train.py", *argv]),
                    patch.object(
                        train,
                        "build_model_trainer",
                        side_effect=_builder_that_parses(parsed, engines),
                    ),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as result,
                ):
                    train.main()
                self.assertEqual(result.exception.code, exit_code)
                self.assertEqual(engines, [engine])

    def test_exact_model_name_controls_routing(self):
        cases = (
            (["--model-n", "pi05"], "megatron", None, ["--model-n", "pi05"]),
            (["--model=pi05"], "megatron", None, ["--model=pi05"]),
            (["--model-n", "qwen3-8b"], "megatron", None, ["--model-n", "qwen3-8b"]),
            (["--model-name", "qwen3-8b", "--model-n", "pi05"],
             "megatron", "qwen3-8b", ["--model-n", "pi05"]),
            (["--model-name", "pi05", "--model-n", "qwen3-8b"],
             "torch", "pi05", ["--model-n", "qwen3-8b"]),
            (["--model-name", "pi05", "--model-name", "qwen3-8b"],
             "megatron", "qwen3-8b", []),
            (["--model-name", "qwen3-8b", "--model-name", "pi05"],
             "torch", "pi05", []),
            (["--model-name", "pi05", "--", "--model-name", "qwen3-8b"],
             "torch", "pi05", ["--", "--model-name", "qwen3-8b"]),
        )
        for argv, engine, model_name, unknown in cases:
            with self.subTest(argv=argv):
                engines, parsed = [], []
                with (
                    patch.object(sys, "argv", ["train.py", *argv]),
                    patch.object(
                        train,
                        "build_model_trainer",
                        side_effect=_builder_that_parses(parsed, engines),
                    ),
                ):
                    self.assertIsNone(train.main())
                    self.assertEqual(sys.argv, ["train.py", *argv])
                self.assertEqual(engines, [engine])
                self.assertEqual(parsed[0][0].model_name, model_name)
                self.assertEqual(parsed[0][1], unknown)

    def _parse_torch_args(self, argv):
        pytest.importorskip("torch")
        from loongforge.training.torch_args import build_arg_parser

        return build_arg_parser().parse_args(argv)

    def test_torch_parser_defaults_to_sft_phase(self):
        pytest.importorskip("torch")
        from dataclasses import fields

        from loongforge.training.torch_args import TrainingArgs

        phases = {f.name: f for f in fields(TrainingArgs)}
        self.assertEqual(phases["training_phase"].default, "sft")
        # CLI defaults are SUPPRESS, so an unset phase falls back to the dataclass default.
        self.assertFalse(hasattr(self._parse_torch_args([]), "training_phase"))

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


@pytest.mark.parametrize(("model_name", "options", "optimizer", "enabled"), [
    ("pi05", (), "AdamW", False),
    ("pi05", (), "muon", False),
    ("pi05", ("--no-use-tensor-wise-optimizer",), "AdamW", False),
    ("pi05", ("--use-tensor-wise-optimizer",), "AdamW", True),
    ("fastwam", ("--use-tensor-wise-optimizer",), "AdamW", True),
    ("lingbot_vla_v2", (), "muon", True),
    ("lingbot_vla_v2", ("--use-tensor-wise-optimizer",), "muon", True),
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
    if model_name == "fastwam":
        pytest.importorskip("lerobot")
    from loongforge.engines.torch.utils.global_vars import get_training_args
    from loongforge.training.torch_args import parse_train_args

    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", model_name, "--distributed-strategy", "ddp",
        "--optimizer", optimizer, "--no-save-training-state", *options,
    ])
    training_args, _, _ = parse_train_args()
    assert training_args.use_tensor_wise_optimizer is enabled
    assert training_args.distributed_strategy == "ddp"
    assert training_args.optimizer == optimizer
    assert get_training_args() is training_args
    with pytest.raises(FrozenInstanceError):
        training_args.use_tensor_wise_optimizer = not enabled


@pytest.mark.parametrize(("override", "model_type", "enabled"), [
    ((), "lingbot_vla_v2", True),
    (("model.model_type=pi05",), "pi05", False),
])
@pytest.mark.usefixtures("torch_training_config")
def test_tensor_wise_default_uses_resolved_model_type(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    override: tuple[str, ...],
    model_type: str,
    enabled: bool,
) -> None:
    from loongforge.training.torch_args import parse_train_args

    config = tmp_path / "model.yaml"
    config.write_text("model:\n  model_type: lingbot_vla_v2\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", "pi05", "--config-file", str(config),
        "--distributed-strategy", "ddp", "--no-save-training-state", *override,
    ])
    training_args, model_config, _ = parse_train_args()
    assert model_config.model_type == model_type
    assert training_args.use_tensor_wise_optimizer is enabled


@pytest.mark.parametrize(("model_name", "options", "trainer_name"), [
    ("pi05", (), "FinetuneTrainer"),
    ("pi05", ("--use-tensor-wise-optimizer",), "FinetuneTrainer"),
    ("fastwam", ("--use-tensor-wise-optimizer",), "FinetuneTrainer"),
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
    ("--distributed-strategy", "fsdp"),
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


@pytest.mark.parametrize("option", ["--trainer-type", "--trainer_type"])
def test_torch_builder_treats_old_trainer_option_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(sys, "argv", ["train.py", "--model-name", "pi05", option, "TensorWiseTrainer"])
    with pytest.raises(SystemExit) as error:
        trainer_builder.build_model_trainer("torch")
    assert error.value.code == 2
    assert f"unrecognized arguments: {option}" in capsys.readouterr().err


@pytest.fixture
def torch_engine(monkeypatch):
    """An engine adapter that returns a fixed lookup key."""
    key = {}

    def adapter():
        return key["family"], key["phase"], key["configs"]

    monkeypatch.setitem(trainer_builder.ENGINES, "torch", adapter)
    monkeypatch.setitem(trainer_builder.TRAINERS_BY_ENGINE, "torch", {})
    return key


def register(family, phase, name, recipe=None):
    def _register(fn):
        return trainer_builder.register_model_trainer(
            family, phase, fn, engine="torch"
        )

    fn = recipe or Mock(name=name)
    fn.__name__ = name
    _register(fn)
    return fn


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
def test_unregistered_family_or_phase_is_rejected(torch_engine, family, phase, message):
    register("phase_demo", "sft", "phase_recipe")
    torch_engine.update(family=family, phase=phase, configs=())
    with pytest.raises(ValueError, match=message):
        trainer_builder.build_model_trainer("torch")


@pytest.mark.parametrize("family", [[], "", ["pi05", " "]])
@pytest.mark.parametrize("engine", ["megatron", "torch"])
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

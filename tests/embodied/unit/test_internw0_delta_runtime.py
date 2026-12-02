# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Trainer-owned VLM lifecycle and real community encoder dispatch."""

from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf

from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    build_internw0_transforms,
)
from loongforge.embodied.data.datasets.transforms.registry import TransformBuilderContext
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig, InternW0VlmEncoderConfig
from loongforge.embodied.model.arch.factory.internw0_delta.modeling import InternW0DeltaArchModel
from loongforge.embodied.model.arch.factory.internw0_delta import runtime as runtime_module
from loongforge.embodied.train import parser as train_parser
from loongforge.embodied.train.training_args import TrainingArgs
from loongforge.embodied.train.trainers.base_trainer import BaseTrainer
from loongforge.embodied.train.trainers.supervised.finetune_trainer import FinetuneTrainer

from test_arch_internw0_delta_training import _tiny_spec
from test_internw0_delta_vlm import _Encoder, _collate, _hit, _miss


@pytest.fixture(autouse=True)
def _threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def loader(monkeypatch):
    calls = []

    def build(config, *, device, dtype):
        # Simulate random initialization while loading pretrained weights.
        torch.rand(13)
        encoder = _Encoder().to(device=device, dtype=dtype)
        encoder.context_dim = 4
        calls.append((config, device, dtype, encoder))
        return encoder

    monkeypatch.setattr(runtime_module, "build_frozen_vlm", build)
    return calls


def _model():
    cfg = InternW0DeltaConfig(
        dtype="float32", action_vlm_context_width=4, action_vlm_encoder={"model_path": "/fake/runtime-only-model"}
    )
    model = InternW0DeltaArchModel(
        cfg,
        InternW0DeltaArchModel.build_core(_tiny_spec(action_vlm_context_width=4)),
        vae=nn.Identity(),
        image_encoder=None,
    )
    return model


def _trainer(model):
    trainer = FinetuneTrainer.__new__(FinetuneTrainer)
    trainer.model = model
    trainer.model_cfg = model.config
    trainer.data_cfg = InternW0DataConfig(require_text_embedding_cache=False)
    trainer.training_args = TrainingArgs()
    trainer.ctx = SimpleNamespace(device=torch.device("cpu"), is_main=False)
    trainer.completed_steps = 7
    trainer.optimizer = None
    return trainer


def test_real_frozen_training_args_stay_unchanged_and_model_never_holds_encoder(loader):
    model = _model()
    trainer = _trainer(model)
    original_args = asdict(trainer.training_args)
    parameter_names = set(dict(model.named_parameters()))
    trainer._on_after_data_iterators_initialized()
    owner = trainer._model_train_runtime
    assert owner.encoder is None and not loader
    # Hit-only batches do not load an encoder, even with an online model path.
    trainer._on_after_train_batch_fetch(_collate([_hit(0)]), micro_step=0)
    assert not loader
    batch = _collate([_hit(0), _miss(1, views=2)])
    rng = torch.random.get_rng_state().clone()
    trainer._on_after_train_batch_fetch(batch, micro_step=1)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(loader) == 1
    encoder = owner.encoder
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    assert set(dict(model.named_parameters())) == parameter_names
    assert not any(module is encoder for module in model.modules())
    assert batch.vlm_miss_indices is None and batch.vlm_context_cache.shape == (2, 3, 4)
    assert asdict(trainer.training_args) == original_args
    assert not hasattr(trainer.training_args, "internw0_vlm_encoder")
    trainer._on_after_data_iterators_initialized()
    assert trainer._model_train_runtime is owner
    trainer._on_after_train_batch_fetch(_collate([_miss(2)]), micro_step=2)
    assert len(loader) == 1
    trainer._close_model_train_runtime()
    assert owner.closed and owner.encoder is None
    trainer._close_model_train_runtime()


def test_runtime_is_closed_on_training_error(monkeypatch, loader):
    trainer = _trainer(_model())
    owners = []

    def setup(instance):
        instance._on_after_data_iterators_initialized()
        owners.append(instance._model_train_runtime)
        instance._on_after_train_batch_fetch(_collate([_miss(1)]), micro_step=0)

    def fail(instance):
        raise RuntimeError("training failed")

    monkeypatch.setattr(BaseTrainer, "_setup", setup)
    monkeypatch.setattr(BaseTrainer, "_training_loop", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        trainer.train()
    assert owners[0].closed and owners[0].encoder is None
    assert trainer._model_train_runtime is None


def test_runtime_closes_before_generic_finalizer(monkeypatch, loader):
    trainer = _trainer(_model())
    trainer._on_after_data_iterators_initialized()
    owner = trainer._model_train_runtime
    monkeypatch.setattr(BaseTrainer, "_finalize", lambda instance: owner.closed)
    assert trainer._finalize() is True


def test_other_model_hooks_keep_original_training_args():
    seen = []

    class OtherModel(nn.Module):
        def on_after_train_batch_fetch(self, *, args, completed_steps, micro_step, batch):
            seen.append((args, completed_steps, micro_step, batch))

    trainer = _trainer(_model())
    trainer.model = OtherModel()
    trainer._on_after_data_iterators_initialized()
    assert trainer._model_train_runtime is None
    trainer._on_after_train_batch_fetch("batch", micro_step=2)
    assert seen == [(trainer.training_args, 7, 2, "batch")]


def test_internw0_binds_loss_group_and_pool_schema_without_online_vlm():
    model = _model()
    model.config = replace(model.config, action_vlm_encoder=None)
    trainer = _trainer(model)
    group = object()
    trainer.ctx.data_parallel_group = group
    trainer.data_cfg = InternW0DataConfig(action_loss_pool_families=("family_b", "family_a"))
    trainer._on_after_data_iterators_initialized()
    assert model.core.loss_process_group is group
    assert model.core.action_loss_pool_count == 2
    assert trainer._model_train_runtime is None


def test_online_config_dotlist_and_worker_builder_do_not_load_runtime(loader):
    config = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(InternW0DeltaConfig),
            OmegaConf.from_dotlist(["action_vlm_context_width=4", "action_vlm_encoder.model_path=/fake/model"]),
        )
    )
    assert isinstance(config.action_vlm_encoder, InternW0VlmEncoderConfig)
    (transform,) = build_internw0_transforms(
        TransformBuilderContext(
            config, InternW0DataConfig(require_text_embedding_cache=False), TrainingArgs(), None, {}
        )
    )
    assert transform._defer_vlm_online_encoding and transform._vlm_online_encoder is None
    assert not loader
    with pytest.raises(ValueError, match="action_vlm_context_width"):
        InternW0DeltaConfig(action_vlm_encoder={"model_path": "/model"})


def _parse_libero_recipe(monkeypatch, *overrides):
    recipe = Path(__file__).resolve().parents[3] / "configs/models/embodied/arch/internw0_delta.yaml"
    argv = [
        "train",
        "--model-name",
        "internw0_delta",
        "--config-file",
        str(recipe),
        "data.native_posttrain_recipe=libero",
        *overrides,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(train_parser, setter, lambda _: None)
    return train_parser.parse_train_args()


@pytest.fixture
def verified_encoder_source(tmp_path, monkeypatch):
    root = tmp_path / "community"
    path = root / "src/wam/model/modules/understanding/qwen_vl_encoder.py"
    path.parent.mkdir(parents=True)
    body = b"raise AssertionError('CLI preflight must not import this encoder')\n"
    path.write_bytes(body)
    monkeypatch.setattr(runtime_module, "QWEN_SOURCE_SHA256", hashlib.sha256(body).hexdigest())
    return root, path


@pytest.mark.parametrize(
    ("overrides", "should_raise"),
    [
        pytest.param((), True, id="absent-encoder"),
        pytest.param(("model.action_vlm_encoder.precompute_metadata=false",), True, id="missing-path"),
        pytest.param(("model.action_vlm_encoder.model_path='   '",), True, id="blank-path"),
        pytest.param(("model.action_vlm_encoder.model_path=org/model",), False, id="online"),
        pytest.param(
            ("data.libero_augmentation=false", "data.vlm_cache_dir=/cache", "data.defer_vlm_online_encoding=false"),
            False,
            id="cache-only",
        ),
        pytest.param(("model.action_vlm_context_width=null",), False, id="t5-only"),
    ],
)
def test_libero_recipe_validates_online_vlm_path_at_cli_parse(
    monkeypatch,
    overrides,
    should_raise,
    verified_encoder_source,
):
    root, _ = verified_encoder_source
    monkeypatch.setenv("INTERNW0_DELTA_SOURCE_ROOT", str(root))
    if should_raise:
        with pytest.raises(ValueError, match=r"LIBERO augmentation requires model\.action_vlm_encoder\.model_path"):
            _parse_libero_recipe(monkeypatch, *overrides)
    else:
        _parse_libero_recipe(monkeypatch, *overrides)


@pytest.mark.parametrize(
    ("source", "error", "message"),
    [
        ("missing", ValueError, "source_root or INTERNW0_DELTA_SOURCE_ROOT"),
        ("missing-file", FileNotFoundError, "Qwen encoder was not found"),
        ("wrong-digest", ValueError, "must match fixed community"),
    ],
)
def test_cli_rejects_invalid_online_vlm_source(monkeypatch, verified_encoder_source, source, error, message):
    root, path = verified_encoder_source
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
    overrides = ["model.action_vlm_encoder.model_path=org/model"]
    if source == "missing-file":
        empty = root / "empty"
        empty.mkdir()
        overrides.append(f"model.action_vlm_encoder.source_root={empty}")
    if source == "wrong-digest":
        path.write_text("class QwenVLUnderstandingEncoder: pass\n")
        overrides.append(f"model.action_vlm_encoder.source_root={root}")
    with pytest.raises(error, match=message):
        _parse_libero_recipe(monkeypatch, *overrides)


@pytest.mark.parametrize("explicit", [True, False], ids=["checkout-root", "src-env"])
def test_cli_verifies_online_vlm_source_without_loading_encoder(monkeypatch, verified_encoder_source, explicit):
    root, _ = verified_encoder_source
    overrides = ["model.action_vlm_encoder.model_path=org/model"]
    if explicit:
        monkeypatch.setenv("INTERNW0_DELTA_SOURCE_ROOT", str(root / "unused"))
        overrides.append(f"model.action_vlm_encoder.source_root={root}")
    else:
        monkeypatch.setenv("INTERNW0_DELTA_SOURCE_ROOT", str(root / "src"))
    _parse_libero_recipe(monkeypatch, *overrides)


def test_required_vlm_cache_does_not_need_community_source(monkeypatch):
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
    _parse_libero_recipe(
        monkeypatch,
        "data.libero_augmentation=false",
        "data.require_vlm_cache=true",
        "data.vlm_cache_dir=/cache",
        "model.action_vlm_encoder.model_path=org/model",
    )


def test_loader_refuses_changed_community_source(tmp_path):
    file = tmp_path / "wam/model/modules/understanding/qwen_vl_encoder.py"
    file.parent.mkdir(parents=True)
    file.write_text("class QwenVLUnderstandingEncoder: pass\n")
    with pytest.raises(ValueError, match="fixed community"):
        runtime_module.load_community_qwen_class(str(tmp_path))


def test_pinned_community_encoder_class_loads_without_wam_imports(monkeypatch):
    root = Path("/tmp/internw0_delta_prereq_20261130/src")
    if not root.is_dir():
        pytest.skip("fixed community source is not available")
    cls = runtime_module.load_community_qwen_class(str(root))
    module_name = cls.__module__
    assert module_name.startswith("_loongforge_internw0_qwen_")
    assert cls.__name__ == "QwenVLUnderstandingEncoder"


def test_rank_runtime_matches_real_community_qwen_dispatch_with_tiny_hf_backend(monkeypatch):
    import transformers
    from loongforge.embodied.model.arch.factory.internw0_delta.runtime import InternW0TrainRuntime

    root = Path("/tmp/internw0_delta_prereq_20261130/src")
    if not root.is_dir():
        pytest.skip("fixed community source is not available")
    processors = []

    class Processor:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return "".join("<image>" if item["type"] == "image" else item["text"] for item in messages[0]["content"])

        def __call__(self, *, text, images, **kwargs):
            self.texts = text
            self.images = [value.clone() for value in images]
            values = []
            index = 0
            for prompt in text:
                count = prompt.count("<image>")
                pixels = torch.stack(images[index : index + count]).mean()
                values.append([len(prompt), sum(map(ord, prompt)) % 997, int(pixels * 255)])
                index += count
            assert index == len(images)
            ids = torch.tensor(values)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.arange(1, 5, dtype=torch.float32))

        def forward(self, input_ids, attention_mask, **kwargs):
            return SimpleNamespace(last_hidden_state=input_ids[..., None].float() * self.scale)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()
            self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=4), use_cache=True)

    def processor_factory(*args, **kwargs):
        value = Processor()
        processors.append(value)
        return value

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", processor_factory)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **kw: Model())
    config = InternW0VlmEncoderConfig(model_path="/fake/hf-weights", source_root=str(root), precompute_metadata=False)
    owner = InternW0TrainRuntime(config, width=4, device=torch.device("cpu"), dtype=torch.float32)
    raw = _miss(1, views=2)
    raw["vlm_current_images"] = torch.stack((torch.full((3, 8, 12), 51.0), torch.full((3, 8, 12), 153.0)))
    raw["vlm_current_view_valid_mask"] = torch.ones(2, dtype=torch.bool)
    raw["vlm_current_view_names"] = "image|wrist_image"
    raw["vlm_prompt"] = "A video recorded from a robot's point of view executing the following instruction: pick object"
    batch = _collate([_hit(0), raw])
    rng = torch.random.get_rng_state().clone()
    owner.on_after_train_batch_fetch(batch=batch, completed_steps=0, micro_step=0)
    assert torch.equal(rng, torch.random.get_rng_state())
    cls = runtime_module.load_community_qwen_class(str(root))
    oracle = cls(vlm_model_path=config.model_path, device="cpu", dtype=torch.float32, precompute_metadata=False)
    expected = oracle(
        frames=raw["vlm_current_images"][None, None].clone(),
        prompts=[raw["vlm_prompt"]],
        view_valid_mask=torch.ones(1, 1, 2, dtype=torch.bool),
        view_names=["image|wrist_image"],
    )
    torch.testing.assert_close(batch.vlm_context_cache[1], expected["vlm_context"][0], rtol=0, atol=0)
    assert torch.equal(batch.vlm_mask_cache[1], expected["vlm_mask"][0])
    assert "Task: pick object" in processors[0].texts[0]
    assert "main camera, wrist camera" in processors[0].texts[0]
    torch.testing.assert_close(processors[0].images[0], torch.full((3, 8, 12), 0.2), rtol=0, atol=0)
    assert not owner.encoder.training and all(not p.requires_grad for p in owner.encoder.parameters())
    owner.close()

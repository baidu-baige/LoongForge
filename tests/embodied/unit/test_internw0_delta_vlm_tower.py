# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen VLM tower lifecycle and real community encoder dispatch."""

from dataclasses import asdict
import os
import runpy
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
from loongforge.embodied.model.arch.factory.internw0_delta import modeling as model_module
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

    def build(*, config, device, dtype):
        # Simulate random initialization while loading pretrained weights.
        torch.rand(13)
        encoder = _Encoder().to(device=device, dtype=dtype).requires_grad_(False).eval()
        encoder.context_dim = 4
        calls.append((config, device, dtype, encoder))
        return encoder

    monkeypatch.setattr(model_module, "RynnBrainEncoder", build)
    return calls


def _model(cfg=None):
    if cfg is None:
        cfg = InternW0DeltaConfig(
            dtype="float32", action_vlm_context_width=4,
            action_vlm_encoder={"model_path": "/fake/online-vlm"},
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


def _encode_batch(model, batch):
    sample = batch.to_sample()
    geometry = model.spec.geometry
    frames, height, width = geometry.latent_grid
    batch_size = sample["vlm_context_cache"].shape[0]
    memory = torch.zeros(batch_size, geometry.latent_channels, 1, height, width)
    sample.update(
        video_latents=torch.zeros(batch_size, geometry.latent_channels, frames - 2, height, width),
        memory_video_anchor_latents=memory,
        memory_video_recent_latents=memory,
        action=torch.zeros(batch_size, geometry.action_horizon, geometry.action_dim),
        context=torch.zeros(batch_size, 3, model.spec.condition("text").width),
        proprio=torch.zeros(batch_size, model.spec.condition("proprio").source_width),
    )
    return model.encode_batch(sample)


def test_model_owns_lazy_frozen_tower_outside_checkpoint(loader):
    model = _model()
    trainer = _trainer(model)
    original_args = asdict(trainer.training_args)
    parameter_names = set(dict(model.named_parameters()))
    checkpoint_names = set(model.state_dict())
    trainer._on_after_data_iterators_initialized()
    _encode_batch(model, _collate([_hit(0)]))
    assert model._vlm_cache is None and not loader

    rng = torch.random.get_rng_state().clone()
    encoded = _encode_batch(model, _collate([_hit(0), _miss(1, views=2)]))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(loader) == 1
    encoder = model._vlm_cache[-1]
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    assert set(dict(model.named_parameters())) == parameter_names
    assert set(model.state_dict()) == checkpoint_names
    assert not any(module is encoder for module in model.modules())
    assert encoded["vlm_context_cache"].shape == (2, 3, 4)
    assert asdict(trainer.training_args) == original_args

    _encode_batch(model, _collate([_miss(2)]))
    assert len(loader) == 1
    trainer._close_training_towers()
    assert model._vlm_cache is None


def test_tower_is_closed_on_training_error(monkeypatch, loader):
    model = _model()
    trainer = _trainer(model)

    def setup(instance):
        _encode_batch(instance.model, _collate([_miss(1)]))
        assert instance.model._vlm_cache is not None

    def fail(instance):
        raise RuntimeError("training failed")

    monkeypatch.setattr(BaseTrainer, "_setup", setup)
    monkeypatch.setattr(BaseTrainer, "_training_loop", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        trainer.train()
    assert model._vlm_cache is None


@pytest.mark.parametrize("cached", (False, True))
def test_vlm_width_mismatch_releases_the_loaded_tower(loader, cached):
    model = _model()
    if cached:
        model._get_vlm_encoder(width=4, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="hidden width 4 does not match action width 5"):
        model._get_vlm_encoder(width=5, device=torch.device("cpu"))
    assert model._vlm_cache is None
    assert model._get_vlm_encoder(width=4, device=torch.device("cpu")) is not None
    assert len(loader) == 2


def test_model_reuses_vlm_and_reloads_after_precision_change(loader):
    model = _model()
    device = torch.device("cpu")
    rng = torch.random.get_rng_state().clone()
    first = model._get_vlm_encoder(width=4, device=device)
    assert model._get_vlm_encoder(width=4, device=device) is first
    model._dtype = torch.bfloat16
    second = model._get_vlm_encoder(width=4, device=device)
    assert second is not first and second.weight.dtype == torch.bfloat16
    assert len(loader) == 2 and torch.equal(rng, torch.random.get_rng_state())
    model.close_training_towers()
    model.close_training_towers()
    assert model._vlm_cache is None
    assert model._get_vlm_encoder(width=4, device=device) is not second
    assert len(loader) == 3


def test_failed_vlm_reload_releases_old_cache_and_preserves_rng(monkeypatch):
    def factory(*, config, device, dtype):
        torch.rand(7)
        if dtype == torch.bfloat16:
            raise RuntimeError("failed to load weights")
        encoder = _Encoder().to(device=device, dtype=dtype)
        encoder.context_dim = 4
        return encoder

    monkeypatch.setattr(model_module, "RynnBrainEncoder", factory)
    model = _model()
    model._get_vlm_encoder(width=4, device=torch.device("cpu"))
    model._dtype = torch.bfloat16
    rng = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="failed to load weights"):
        model._get_vlm_encoder(width=4, device=torch.device("cpu"))
    assert model._vlm_cache is None and torch.equal(rng, torch.random.get_rng_state())
    model._dtype = torch.float32
    assert model._get_vlm_encoder(width=4, device=torch.device("cpu")) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RNG requires a GPU")
def test_model_vlm_device_change_preserves_cpu_and_cuda_rng(monkeypatch):
    def factory(*, config, device, dtype):
        torch.rand(7)
        torch.rand(7, device=device)
        encoder = _Encoder().to(device=device, dtype=dtype)
        encoder.context_dim = 4
        return encoder

    monkeypatch.setattr(model_module, "RynnBrainEncoder", factory)
    model = _model()
    cpu = model._get_vlm_encoder(width=4, device=torch.device("cpu"))
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone()
    gpu = model._get_vlm_encoder(width=4, device=device)
    assert gpu is not cpu and gpu.weight.device == device
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
    assert model._get_vlm_encoder(width=4, device=torch.device("cuda")) is gpu


def test_tower_closes_before_generic_finalizer(monkeypatch, loader):
    model = _model()
    trainer = _trainer(model)
    _encode_batch(model, _collate([_miss(1)]))
    assert model._vlm_cache is not None
    monkeypatch.setattr(BaseTrainer, "_finalize", lambda instance: instance.model._vlm_cache is None)
    assert trainer._finalize() is True


def test_training_closes_tower_once_before_finalization_on_each_run(monkeypatch):
    trainer = _trainer(_model())
    events = []
    monkeypatch.setattr(trainer.model, "close_training_towers", lambda: events.append("close"))
    monkeypatch.setattr(BaseTrainer, "_setup", lambda instance: None)
    monkeypatch.setattr(BaseTrainer, "_training_loop", lambda instance: None)
    monkeypatch.setattr(BaseTrainer, "_finalize", lambda instance: events.append("finalize"))
    trainer.train()
    trainer.train()
    assert events == ["close", "finalize", "close", "finalize"]


def test_other_model_hooks_keep_original_training_args():
    seen = []

    class OtherModel(nn.Module):
        def on_after_data_iterators_initialized(self, *, args, completed_steps, optimizer, ctx):
            seen.append((args, completed_steps, optimizer, ctx))

        def on_after_train_batch_fetch(self, *, args, completed_steps, micro_step, batch):
            seen.append((args, completed_steps, micro_step, batch))

    trainer = _trainer(_model())
    trainer.model = OtherModel()
    trainer._on_after_data_iterators_initialized()
    trainer._on_after_train_batch_fetch("batch", micro_step=2)
    assert seen == [(trainer.training_args, 7, None, trainer.ctx), (trainer.training_args, 7, 2, "batch")]


@pytest.mark.parametrize("custom_group", (False, True))
def test_internw0_respects_core_loss_group_and_pool_schema_without_online_vlm(custom_group):
    model = _model(InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4))
    trainer = _trainer(model)
    group = object() if custom_group else None
    model.core.loss_process_group = group
    trainer.data_cfg = InternW0DataConfig(action_loss_pool_families=("family_b", "family_a"))
    trainer._on_after_data_iterators_initialized()
    assert model.core.loss_process_group is group
    assert model.core.action_loss_pool_count == 2
    assert model._vlm_factory is None and model._vlm_cache is None


def test_online_config_dotlist_and_worker_builder_do_not_load_tower(loader):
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
):
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
    if should_raise:
        with pytest.raises(ValueError, match=r"LIBERO augmentation requires model\.action_vlm_encoder\.model_path"):
            _parse_libero_recipe(monkeypatch, *overrides)
    else:
        _parse_libero_recipe(monkeypatch, *overrides)


def test_cli_rejects_missing_local_vlm_weights(monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match="VLM weights directory does not exist"):
        _parse_libero_recipe(monkeypatch, f"model.action_vlm_encoder.model_path={tmp_path / 'missing'}")


def test_libero_cli_requires_a_vlm_source_without_augmentation(monkeypatch):
    with pytest.raises(ValueError, match="LIBERO requires .*model_path or data.vlm_cache_dir"):
        _parse_libero_recipe(monkeypatch, "data.libero_augmentation=false")


@pytest.mark.parametrize("cache_field", ("vae_cache_dir", "vlm_cache_dir"))
def test_libero_cli_rejects_cache_with_augmentation(monkeypatch, cache_field):
    with pytest.raises(ValueError, match="LIBERO augmentation requires online visual features"):
        _parse_libero_recipe(
            monkeypatch,
            "model.action_vlm_encoder.model_path=org/model",
            f"data.{cache_field}=/cache",
        )


def test_cli_accepts_local_vlm_weights_without_community_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
    _parse_libero_recipe(monkeypatch, f"model.action_vlm_encoder.model_path={tmp_path}")


def test_required_vlm_cache_does_not_need_community_source(monkeypatch):
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
    _parse_libero_recipe(
        monkeypatch,
        "data.libero_augmentation=false",
        "data.require_vlm_cache=true",
        "data.vlm_cache_dir=/cache",
        "model.action_vlm_encoder.model_path=org/model",
    )


@pytest.mark.parametrize(("view_validity", "view_names", "view_labels", "first_pixel"), [
    ([True, True], "image|wrist_image", "main camera, wrist camera", 0.2),
    ([False, True], "wrist_image", "wrist camera", 0.6),
])
def test_online_tower_matches_real_community_qwen_dispatch_with_tiny_hf_backend(
    monkeypatch, view_validity, view_names, view_labels, first_pixel,
):
    import transformers

    root = Path(os.environ.get("INTERNW0_DELTA_SOURCE_ROOT", "/tmp/internw0_delta_prereq_20261130/src"))
    source = root / "wam/model/modules/understanding/qwen_vl_encoder.py"
    if not source.is_file():
        source = root / "src/wam/model/modules/understanding/qwen_vl_encoder.py"
    if not source.is_file():
        pytest.skip("fixed community encoder unavailable for source comparison")
    oracle_cls = runpy.run_path(str(source))["QwenVLUnderstandingEncoder"]
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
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
    config = InternW0VlmEncoderConfig(model_path="/fake/hf-weights", precompute_metadata=False)
    model = _model(InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4, action_vlm_encoder=config))
    raw = _miss(1, views=2)
    raw["vlm_current_images"] = torch.stack((torch.full((3, 8, 12), 51.0), torch.full((3, 8, 12), 153.0)))
    raw["vlm_current_view_valid_mask"] = torch.tensor(view_validity, dtype=torch.bool)
    raw["vlm_current_view_names"] = "image|wrist_image"
    raw["vlm_prompt"] = "A video recorded from a robot's point of view executing the following instruction: pick object"
    batch = _collate([_hit(0), raw])
    rng = torch.random.get_rng_state().clone()
    encoded = _encode_batch(model, batch)
    assert torch.equal(rng, torch.random.get_rng_state())
    oracle = oracle_cls(vlm_model_path=config.model_path, device="cpu", dtype=torch.float32,
                        precompute_metadata=False)
    expected = oracle(
        frames=raw["vlm_current_images"][None, None].clone(),
        prompts=[raw["vlm_prompt"]],
        view_valid_mask=torch.tensor(view_validity, dtype=torch.bool).reshape(1, 1, 2),
        view_names=[view_names],
    )
    torch.testing.assert_close(encoded["vlm_context_cache"][1], expected["vlm_context"][0], rtol=0, atol=0)
    assert torch.equal(encoded["vlm_mask_cache"][1], expected["vlm_mask"][0])
    assert "Task: pick object" in processors[0].texts[0]
    assert view_labels in processors[0].texts[0]
    torch.testing.assert_close(processors[0].images[0], torch.full((3, 8, 12), first_pixel), rtol=0, atol=0)
    encoder = model._vlm_cache[-1]
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    model.close_training_towers()

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native VLM batching, cache replay, worker isolation and frozen tower lifecycle."""

from __future__ import annotations

import os
import pickle
import runpy
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
    InternW0DeltaPreprocessor,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    InternW0KeyMappingTransform,
    build_internw0_transforms,
)
from loongforge.embodied.data.datasets.transforms.registry import TransformBuilderContext
from loongforge.embodied.model.arch.factory.internw0_delta import spec as internw0_delta_spec_module
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.embodied.model.arch.factory.internw0_delta.modeling import InternW0DeltaArchModel
from loongforge.embodied.model.arch.factory.internw0_delta.preprocess import (
    _validate_vlm_width,
    materialize_vlm_batch,
)
from loongforge.embodied.model.arch.streams.blocks import (
    QwenVLEncoderConfig,
    qwen_vl_encoder as qwen_vl_encoder_module,
)

from tests.embodied.unit.internw0_delta_fixtures import _tiny_spec


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4))
        self.calls = []

    def __getstate__(self):
        raise AssertionError("The runtime encoder must not be sent to workers")

    def forward(self, *, frames, prompts, view_valid_mask, view_names=None):
        assert not self.training and not torch.is_grad_enabled()
        self.calls.append((frames.detach().cpu().clone(), list(prompts), view_valid_mask.cpu().clone()))
        ids = [int(prompt.rsplit(" ", 1)[-1]) for prompt in prompts]
        lengths = [2 + index % 4 for index in ids]
        context = self.weight.expand(len(ids), max(lengths), 4).clone()
        mask = torch.zeros(len(ids), max(lengths), dtype=torch.bool, device=context.device)
        for row, (index, length) in enumerate(zip(ids, lengths, strict=True)):
            context[row] *= index + 1
            mask[row, : length - 1] = True
        return context, mask


def _hit(index, length=3, *, hit=True):
    return dict(
        vlm_context_cache=torch.full((length, 4), float(index + 1)),
        vlm_mask_cache=torch.arange(length) < length - 1,
        vlm_cache_hit_mask=torch.tensor(hit),
    )


def _miss(index, *, views=1, shape=(8, 12)):
    return dict(
        vlm_current_images=torch.full((views, 3, *shape), float(index + 10)),
        vlm_current_view_valid_mask=torch.tensor([True] + [False] * (views - 1)),
        vlm_prompt=str(index),
        vlm_cache_hit_mask=torch.tensor(False),
    )


def _collate(examples):
    return InternW0DeltaPreprocessor(SimpleNamespace(action_vlm_context_width=4), None)(examples)


def _materialize(batch, encoder):
    materialize_vlm_batch(batch, encoder=encoder, width=4, device=torch.device("cpu"), dtype=torch.float32)


def test_all_hits_and_materialized_false_hits_do_not_call_encoder():
    batch = _collate([_hit(0, 2), _hit(1, 5, hit=False)]).to_sample()
    expected = batch["vlm_context_cache"].clone()
    assert expected.shape == (2, 5, 4) and batch["vlm_mask_cache"].shape == (2, 5)
    assert batch["vlm_cache_hit_mask"].shape == (2,)
    assert not expected[~batch["vlm_mask_cache"]].count_nonzero()
    encoder = _Encoder()
    _materialize(batch, encoder)
    assert not encoder.calls
    assert batch["vlm_cache_hit_mask"].tolist() == [True, False]
    torch.testing.assert_close(batch["vlm_context_cache"], expected)


@pytest.mark.parametrize("all_miss", [False, True])
def test_full_batch_scatter_ragged_context_and_release_raw_inputs(all_miss):
    examples = [_miss(0), _miss(1, views=2), _miss(2, shape=(6, 8)), _miss(3)]
    if not all_miss:
        examples[0], examples[2] = _hit(0, 6), _hit(2, 1, hit=False)
    batch = _collate(examples)
    assert batch.vlm_miss_indices.tolist() == ([0, 1, 2, 3] if all_miss else [1, 3])
    if all_miss:
        assert batch.vlm_context_cache.shape == (4, 0, 4)
    sample = batch.to_sample()
    encoder = _Encoder()
    _materialize(sample, encoder)
    context, mask = sample["vlm_context_cache"], sample["vlm_mask_cache"]
    assert context.shape == (4, 5 if all_miss else 6, 4)
    expected_lengths = [1, 2, 3, 4] if all_miss else [5, 2, 0, 4]
    for index, length in enumerate(expected_lengths):
        assert mask[index].sum().item() == length
        torch.testing.assert_close(context[index, :length], torch.full((length, 4), float(index + 1)))
    assert torch.count_nonzero(context[~mask]) == 0
    assert not context.requires_grad and encoder.weight.grad is None
    assert not any(key.startswith("vlm_miss_") for key in sample)
    assert len(encoder.calls) == (2 if all_miss else 1)
    first_frames, prompts, valid = encoder.calls[0]
    assert prompts == (["0", "1", "3"] if all_miss else ["1", "3"])
    assert first_frames.shape[1:3] == (1, 2)
    # A padded second view stays zero and cannot become valid.
    assert not valid[-1, 0, 1] and first_frames[-1, 0, 1].count_nonzero() == 0
    assert sample["vlm_cache_hit_mask"].tolist() == ([False] * 4 if all_miss else [True, False, False, False])
    _materialize(sample, encoder)
    assert len(encoder.calls) == (2 if all_miss else 1)


def test_missing_runtime_encoder_keeps_misses_for_diagnosis():
    batch = _collate([_miss(1)]).to_sample()
    with pytest.raises(RuntimeError, match=r"model\.action_vlm_encoder\.model_path"):
        _materialize(batch, None)
    assert batch["vlm_miss_indices"].tolist() == [0]


@pytest.mark.parametrize("invalid", ("context_width", "mask_shape", "mask_dtype"))
def test_invalid_encoder_output_does_not_commit_partially_encoded_groups(invalid):
    batch = _collate([_miss(0), _miss(1, shape=(6, 8))]).to_sample()
    before_context, before_mask = batch["vlm_context_cache"], batch["vlm_mask_cache"]

    class InvalidEncoder(_Encoder):
        def forward(self, **kwargs):
            context, mask = super().forward(**kwargs)
            if kwargs["frames"].shape[-2:] == (6, 8):
                if invalid == "context_width":
                    context = context[..., :3]
                elif invalid == "mask_shape":
                    mask = mask[:, :-1]
                else:
                    mask = mask.long()
            return context, mask

    encoder = InvalidEncoder()
    with pytest.raises((TypeError, ValueError), match="Online VLM"):
        _materialize(batch, encoder)
    assert len(encoder.calls) == 2
    assert batch["vlm_context_cache"] is before_context and batch["vlm_mask_cache"] is before_mask
    assert batch["vlm_miss_indices"].tolist() == [0, 1]


@pytest.mark.parametrize("invalid", ("duplicate", "outside", "dtype"))
def test_invalid_miss_indices_fail_before_encoding(invalid):
    batch = _collate([_miss(0), _miss(1)]).to_sample()
    batch["vlm_miss_indices"] = {
        "duplicate": torch.tensor([0, 0]),
        "outside": torch.tensor([-1, 1]),
        "dtype": torch.tensor([0.0, 1.0]),
    }[invalid]
    encoder = _Encoder()
    with pytest.raises(ValueError, match="indices"):
        _materialize(batch, encoder)
    assert not encoder.calls


@pytest.mark.parametrize("invalid", ["context_only", "missing_row", "view_mask", "false_hit"])
def test_collator_rejects_incomplete_vlm_rows(invalid):
    examples = [_hit(0), _miss(1)]
    if invalid == "context_only":
        examples[0].pop("vlm_mask_cache")
    elif invalid == "missing_row":
        examples[1] = {}
    elif invalid == "view_mask":
        examples[1]["vlm_current_view_valid_mask"] = torch.ones(2, dtype=torch.bool)
    else:
        examples[1]["vlm_cache_hit_mask"] = True
    with pytest.raises(ValueError):
        _collate(examples)


def test_batch_to_preserves_raw_cpu_inputs():
    batch = _collate([_miss(1)])
    batch.to(torch.device("meta"))
    assert batch.vlm_context_cache.device.type == "meta"
    assert batch.vlm_miss_indices.device.type == "cpu"
    assert batch.vlm_miss_images[0].device.type == "cpu"
    assert batch.vlm_miss_view_valid_mask[0].device.type == "cpu"


class _WorkerDataset(Dataset):
    def __init__(self, transform):
        self.transform = transform

    def __len__(self):
        return 3

    def __getitem__(self, index):
        assert not torch.cuda.is_initialized()
        sample = dict(
            task=f"pick up object {index}",
            action=torch.zeros(32, 80),
            observation_dummy=None,
            vlm_current_images=torch.full((index + 1, 3, 8, 12), 0.5),
            vlm_current_view_is_pad=torch.zeros(index + 1, dtype=torch.bool),
        )
        sample["observation.state"] = torch.zeros(80)
        if index == 1:
            sample.update(_hit(index, 4))
        return self.transform(sample)


def test_spawn_workers_never_hold_runtime_encoder_and_emit_compact_misses():
    encoder = _Encoder()
    cfg = InternW0DataConfig(require_text_embedding_cache=False, require_vlm_cache=False, use_image_transform=False,
                            defer_vlm_online_encoding=True)
    assert "vlm_online_encoder" not in {field.name for field in fields(cfg)}
    model_cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4)
    args = SimpleNamespace()
    (transform,) = build_internw0_transforms(TransformBuilderContext(model_cfg, cfg, args, None, {}))
    assert transform._vlm_online_encoder is None
    dataset = _WorkerDataset(transform)
    preprocessor = InternW0DeltaPreprocessor.from_config(model_cfg, cfg, training_args=args, dataset=dataset)
    pickle.dumps((dataset, preprocessor))
    batch = next(
        iter(
            DataLoader(
                dataset,
                batch_size=3,
                collate_fn=preprocessor,
                num_workers=1,
                multiprocessing_context="spawn",
                timeout=60,
            )
        )
    )
    assert batch.vlm_miss_indices.tolist() == [0, 2]
    assert len(batch.vlm_miss_images) == 2
    assert torch.all(batch.vlm_miss_images[0] == 127.5)
    sample = batch.to_sample()
    _materialize(sample, encoder)
    assert sample["vlm_context_cache"].shape == (3, 4, 4)
    assert len(encoder.calls) == 1
    assert sample["vlm_cache_hit_mask"].tolist() == [False, True, False]


@pytest.fixture
def loader(monkeypatch):
    calls = []

    def build(*, spec=None, config, device, dtype):
        del spec
        # Simulate random initialization while loading pretrained weights.
        torch.rand(13)
        encoder = _Encoder().to(device=device, dtype=dtype).requires_grad_(False).eval()
        encoder.context_dim = 4
        calls.append((config, device, dtype, encoder))
        return encoder

    monkeypatch.setattr(qwen_vl_encoder_module, "QwenVLEncoder", build)
    monkeypatch.setattr(internw0_delta_spec_module, "QwenVLEncoder", build)
    return calls


def _model(cfg=None):
    if cfg is None:
        cfg = InternW0DeltaConfig(
            dtype="float32", action_vlm_context_width=4,
            action_vlm_encoder={"model_path": "/fake/online-vlm"},
        )
    model = InternW0DeltaArchModel(
        cfg,
        InternW0DeltaArchModel.build_core(_tiny_spec(action_vlm_context_width=4), config=cfg),
        vae=nn.Identity(),
        image_encoder=None,
    )
    return model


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
    parameter_names = set(dict(model.named_parameters()))
    checkpoint_names = set(model.state_dict())
    _encode_batch(model, _collate([_hit(0)]))
    assert model._lazy_towers["vlm"].cached is None and not loader

    rng = torch.random.get_rng_state().clone()
    encoded = _encode_batch(model, _collate([_hit(0), _miss(1, views=2)]))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert len(loader) == 1
    encoder = model._lazy_towers["vlm"].cached[-1]
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    assert set(dict(model.named_parameters())) == parameter_names
    assert set(model.state_dict()) == checkpoint_names
    assert not any(module is encoder for module in model.modules())
    assert encoded["vlm_context_cache"].shape == (2, 3, 4)

    _encode_batch(model, _collate([_miss(2)]))
    assert len(loader) == 1
    model.close_training_towers()
    assert model._lazy_towers["vlm"].cached is None


@pytest.mark.parametrize("cached", (False, True))
def test_vlm_width_mismatch_releases_the_loaded_tower(loader, cached):
    model = _model()
    vlm = model._lazy_towers["vlm"]
    if cached:
        model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(4))
    with pytest.raises(ValueError, match="hidden width 4 does not match action width 5"):
        model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(5))
    assert vlm.cached is None
    assert model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(4)) is not None
    assert len(loader) == 2
    with pytest.raises(KeyError, match="no lazy tower 'unknown'"):
        model.get_lazy_tower("unknown", device=torch.device("cpu"))


def test_model_reuses_vlm_and_reloads_after_precision_change(loader):
    model = _model()
    vlm = model._lazy_towers["vlm"]
    device = torch.device("cpu")
    rng = torch.random.get_rng_state().clone()
    first = model.get_lazy_tower("vlm", device=device, validator=_validate_vlm_width(4))
    assert model.get_lazy_tower("vlm", device=device, validator=_validate_vlm_width(4)) is first
    model._dtype = torch.bfloat16
    second = model.get_lazy_tower("vlm", device=device, validator=_validate_vlm_width(4))
    assert second is not first and second.weight.dtype == torch.bfloat16
    assert len(loader) == 2 and torch.equal(rng, torch.random.get_rng_state())
    model.close_training_towers()
    model.close_training_towers()
    assert vlm.cached is None
    assert model.get_lazy_tower("vlm", device=device, validator=_validate_vlm_width(4)) is not second
    assert len(loader) == 3


def test_failed_vlm_reload_releases_old_cache_and_preserves_rng(monkeypatch):
    def factory(*, spec=None, config, device, dtype):
        del spec
        torch.rand(7)
        if dtype == torch.bfloat16:
            raise RuntimeError("failed to load weights")
        encoder = _Encoder().to(device=device, dtype=dtype)
        encoder.context_dim = 4
        return encoder

    monkeypatch.setattr(qwen_vl_encoder_module, "QwenVLEncoder", factory)
    monkeypatch.setattr(internw0_delta_spec_module, "QwenVLEncoder", factory)
    model = _model()
    vlm = model._lazy_towers["vlm"]
    model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(4))
    model._dtype = torch.bfloat16
    rng = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="failed to load weights"):
        model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(4))
    assert vlm.cached is None and torch.equal(rng, torch.random.get_rng_state())
    model._dtype = torch.float32
    assert model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(4)) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RNG requires a GPU")
def test_model_vlm_device_change_preserves_cpu_and_cuda_rng(monkeypatch):
    def factory(*, spec=None, config, device, dtype):
        del spec
        torch.rand(7)
        torch.rand(7, device=device)
        encoder = _Encoder().to(device=device, dtype=dtype)
        encoder.context_dim = 4
        return encoder

    monkeypatch.setattr(qwen_vl_encoder_module, "QwenVLEncoder", factory)
    monkeypatch.setattr(internw0_delta_spec_module, "QwenVLEncoder", factory)
    model = _model()
    cpu = model.get_lazy_tower("vlm", device=torch.device("cpu"), validator=_validate_vlm_width(4))
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone()
    gpu = model.get_lazy_tower("vlm", device=device, validator=_validate_vlm_width(4))
    assert gpu is not cpu and gpu.weight.device == device
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
    assert model.get_lazy_tower("vlm", device=torch.device("cuda"), validator=_validate_vlm_width(4)) is gpu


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
    config = QwenVLEncoderConfig(model_path="/fake/hf-weights", precompute_metadata=False)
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
    encoder = model._lazy_towers["vlm"].cached[-1]
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    model.close_training_towers()


class _FakeVlmEncoder:
    def __init__(self) -> None:
        self.frames = None
        self.prompts = None
        self.view_names = None

    def __call__(self, *, frames, prompts, view_valid_mask, view_names=None):
        self.frames = frames
        self.prompts = prompts
        self.view_names = view_names
        assert tuple(view_valid_mask.shape[:2]) == (1, 1)
        return {
            "vlm_context": torch.ones(1, 2, 2048),
            "vlm_mask": torch.tensor([[True, False]]),
        }


@pytest.mark.parametrize("views", (1, 2))
def test_direct_online_transform_encodes_current_views_prompt_and_padding(views):
    encoder = _FakeVlmEncoder()
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=2048),
        InternW0DataConfig(use_image_transform=False, require_text_embedding_cache=False, require_vlm_cache=False),
        vlm_online_encoder=encoder)
    sample = {"index": torch.tensor(0), "task": "pick up the object", "observation.state": torch.zeros(80),
              "action": torch.zeros(32, 80), "action_is_pad": torch.zeros(32, dtype=torch.bool)}
    height = 192 if views == 2 else 384
    if views == 2:
        sample.update({"observation.images.image": torch.zeros(11, 3, height, 256),
                       "observation.images.wrist_image": torch.ones(11, 3, height, 256)})
    else:
        sample["observation.images.camera"] = torch.zeros(11, 3, height, 256)
    actual = transform(sample)
    assert encoder.frames.shape == (1, 1, views, 3, height, 256)
    assert not encoder.frames[0, 0, 0].count_nonzero()
    if views == 2:
        assert torch.all(encoder.frames[0, 0, 1] == 255)
    assert encoder.prompts == [actual["prompt"]]
    assert actual["vlm_context_cache"].shape == (2, 2048) and actual["vlm_mask_cache"].shape == (2,)
    assert not actual["vlm_cache_hit_mask"] and not actual["vlm_context_cache"][1].count_nonzero()

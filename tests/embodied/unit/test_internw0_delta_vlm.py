# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VLM cache replay and rank-local materialization across spawn workers."""

from __future__ import annotations

import pickle
from dataclasses import fields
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
    build_internw0_transforms,
)
from loongforge.embodied.data.datasets.transforms.registry import TransformBuilderContext
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.embodied.model.arch.factory.internw0_delta.vlm import materialize_vlm_batch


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
    with pytest.raises((TypeError, ValueError), match="InternW0 online VLM"):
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
    with pytest.raises(ValueError, match="InternW0 .*indices"):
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

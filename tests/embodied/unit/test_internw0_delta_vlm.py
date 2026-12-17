# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native VLM batching, cache replay, worker isolation and frozen tower lifecycle."""

from __future__ import annotations

import os
import pickle
import runpy
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    _materialize_vlm_batch,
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
        assert view_valid_mask.device.type == "cpu"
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
    if encoder is not None:
        encoder.eval()
    condition = _tiny_spec(action_vlm_context_width=4).condition("vlm")
    _materialize_vlm_batch(batch, encoder=encoder, condition=condition, device=torch.device("cpu"), dtype=torch.float32)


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
def metadata_encoder(monkeypatch):
    """Exercise device and metadata handling without fetching model weights."""
    import transformers

    backbone = nn.Linear(2, 2)
    backbone.visual = SimpleNamespace(config=SimpleNamespace(spatial_merge_size=2), num_grid_per_side=8)
    model = nn.Module()
    model.model = backbone
    model.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=2))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *args, **kwargs: model)
    helpers = (
        lambda grid, **kwargs: (grid, grid.float()),
        lambda grid: torch.tensor([0, 4], dtype=torch.int32),
        lambda grid, **kwargs: grid,
    )
    monkeypatch.setattr(qwen_vl_encoder_module, "_vision_metadata_helpers", lambda: helpers)
    return qwen_vl_encoder_module.QwenVLEncoder(
        config=QwenVLEncoderConfig(model_path="/fake/vlm", precompute_metadata=True),
        device=torch.device("cpu"), dtype=torch.float32,
    )


@pytest.mark.parametrize("has_offsets", [True, False])
def test_vlm_device_change_clears_cached_metadata_and_optional_offsets(metadata_encoder, has_offsets):
    encoder = metadata_encoder
    backbone = encoder.model.model
    offsets = torch.ones(1)
    if has_offsets:
        backbone.rope_deltas = offsets
    grid = torch.tensor([[1, 2, 2]])
    before = encoder._vision_metadata(grid)
    encoder.to(dtype=torch.bfloat16)
    assert encoder.dtype == torch.bfloat16
    assert encoder._vision_metadata(grid) is before
    if has_offsets:
        assert backbone.rope_deltas is offsets

    encoder.to(device="meta")
    assert not encoder._vision_cache
    if has_offsets:
        assert backbone.rope_deltas is None
    else:
        assert not hasattr(backbone, "rope_deltas")


@pytest.mark.parametrize("backend,device", [
    ({}, "cpu"),
    ({"_attn_implementation": None}, "cpu"),
    ({"_attn_implementation": "sdpa"}, "cpu"),
    ({"_attn_implementation": "flash_attention_2"}, "meta"),
])
def test_vlm_metadata_places_cu_seqlens_for_backend(metadata_encoder, backend, device):
    encoder = metadata_encoder.to(device="meta")
    encoder.model.model.visual.config = SimpleNamespace(spatial_merge_size=2, **backend)
    metadata = encoder._vision_metadata(torch.tensor([[1, 2, 2]]))
    assert metadata["image_cu_seqlens"].device.type == device
    assert metadata["image_position_ids"].device.type == "meta"


@pytest.fixture
def loader(monkeypatch):
    calls = []

    def build(*, spec=None, config, device, dtype):
        del spec
        # Simulate random initialization while loading pretrained weights.
        torch.rand(13)
        encoder = _Encoder().to(device=device, dtype=dtype)
        encoder.context_dim = 4
        calls.append((config, device, dtype, encoder))
        return encoder

    monkeypatch.setattr(qwen_vl_encoder_module, "QwenVLEncoder", build)
    monkeypatch.setattr(internw0_delta_spec_module, "QwenVLEncoder", build)
    return calls


def _cached_video_spec(cfg):
    base = _tiny_spec(action_vlm_context_width=cfg.action_vlm_context_width, action_vlm_encoder=cfg.action_vlm_encoder)
    group, = base.attention_groups
    video, action = group.streams
    group = replace(group, streams=(replace(video, source_encoder=None), action))
    return replace(base, attention_groups=(group,))


def _model(cfg=None):
    if cfg is None:
        cfg = InternW0DeltaConfig(
            dtype="float32", action_vlm_context_width=4,
            action_vlm_encoder={"model_path": "/fake/online-vlm"},
        )
    cfg = replace(cfg, cached_video_only=True)
    spec = _cached_video_spec(cfg)
    with patch.object(InternW0DeltaConfig, "build_spec", return_value=spec):
        return InternW0DeltaArchModel.from_pretrained(cfg)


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


@pytest.mark.parametrize("miss", (True, False))
def test_bad_vlm_width_rejected_before_encoding(loader, miss):
    model = _model()
    batch = _collate([_miss(0) if miss else _hit(0)])
    batch.vlm_context_cache = torch.zeros(1, batch.vlm_mask_cache.shape[1], 5)
    with pytest.raises(ValueError, match="vlm_context_cache.*D=4"):
        _encode_batch(model, batch)
    assert len(loader) == 1 and not model.vlm.calls


def test_vlm_uses_declared_cache_keys_for_both_hits_and_misses(loader):
    from test_arch_internw0_delta_training import _latent_shell_sample

    cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4,
                            action_vlm_encoder={"model_path": "/fake/online-vlm"})
    base = _tiny_spec(action_vlm_context_width=4, action_vlm_encoder=cfg.action_vlm_encoder)
    spec = replace(base, conditions=tuple(
        replace(cond, source_key="custom_context", mask_key="custom_mask") if cond.name == "vlm" else cond
        for cond in base.conditions
    ))
    model = InternW0DeltaArchModel(cfg, InternW0DeltaArchModel.build_core(spec, config=cfg), vae=nn.Identity())
    assert len(loader) == 1 and model.vlm is loader[0][-1]
    sample = _latent_shell_sample(model, masked=False)
    rows = _collate([_hit(i) if i % 2 else _miss(i) for i in range(6)]).to_sample()
    rows["custom_context"] = rows.pop("vlm_context_cache")
    rows["custom_mask"] = rows.pop("vlm_mask_cache")
    encoded = model.encode_batch({**sample, **rows})
    assert len(loader) == 1
    assert encoded["custom_context"].shape == (6, 4, 4)
    assert encoded["custom_mask"].shape == (6, 4)
    assert encoded["custom_context"][0, 0, 0].item() == 1
    assert encoded["custom_context"][1, 0, 0].item() == 2
    assert "vlm_context_cache" not in encoded and "vlm_mask_cache" not in encoded


def test_online_encoder_is_built_once_before_first_batch_and_stays_out_of_checkpoints(loader):
    torch.manual_seed(20)
    model = _model()
    assert len(loader) == 1
    encoder = loader[0][-1]
    assert model.vlm is encoder and not encoder.calls
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())
    assert encoder not in model.modules()
    assert all(p is not encoder.weight for p in model.parameters())
    model.train()
    assert not encoder.training
    rng = torch.random.get_rng_state().clone()
    _encode_batch(model, _collate([_hit(0)]))
    assert not encoder.calls
    encoded = _encode_batch(model, _collate([_hit(0), _miss(1, views=2)]))
    assert encoded["vlm_context_cache"].shape == (2, 3, 4)
    assert len(encoder.calls) == 1 and encoder.calls[0][1] == ["1"]
    _encode_batch(model, _collate([_miss(2)]))
    assert len(loader) == 1 and len(encoder.calls) == 2
    assert torch.equal(rng, torch.random.get_rng_state())

    cached = _model(InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4))
    assert cached.vlm is None and len(loader) == 1
    assert set(model.state_dict()) == set(cached.state_dict())
    model.load_state_dict(cached.state_dict(), strict=True)
    cached.load_state_dict(model.state_dict(), strict=True)
    _encode_batch(cached, _collate([_hit(0)]))
    with pytest.raises(RuntimeError, match="Online VLM cache misses require"):
        _encode_batch(cached, _collate([_miss(0)]))
    assert len(loader) == 1


def test_vlm_width_mismatch_fails_at_model_construction(loader):
    cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=5,
                             action_vlm_encoder={"model_path": "/fake/online-vlm"})
    with pytest.raises(ValueError, match="hidden width 4 does not match action width 5"):
        _model(cfg)
    assert len(loader) == 1 and not loader[0][-1].calls


def test_model_moves_existing_vlm_with_precision_changes(loader):
    model = _model()
    first = model.vlm
    rng = torch.random.get_rng_state().clone()
    model.to(dtype=torch.bfloat16)
    assert model.vlm is first and first.weight.dtype == torch.bfloat16
    result = _encode_batch(model, _collate([_miss(1)]))
    assert result["vlm_context_cache"].dtype == torch.bfloat16
    model.float()
    assert model.vlm is first and first.weight.dtype == torch.float32
    assert len(loader) == 1 and torch.equal(rng, torch.random.get_rng_state())


def _wrap_for_precision_test(model, *, storage="float32", unshard=None):
    from loongforge.embodied.distributed import DistributedContext, parallel
    from loongforge.embodied.train.training_args import TrainingArgs

    args = TrainingArgs(
        train_iters=1, dtype="bfloat16", distributed_strategy="fsdp",
        fsdp_original_param_dtype=storage, fsdp_unshard_param_dtype=unshard,
    )
    ctx = DistributedContext()
    # Exercise the real policy and storage conversion without a device mesh.
    with (
        patch("loongforge.embodied.distributed.fsdp_utils.context.build_fsdp_device_mesh"),
        patch.object(parallel, "resolve_wrap_runs", return_value=[]),
        patch.object(parallel, "fully_shard_unit") as shard,
    ):
        parallel._wrap_fsdp(model, args, ctx, torch.bfloat16)
    return shard.call_args.args[1].fsdp_kwargs["mp_policy"]


@pytest.mark.parametrize("unshard", [None, "float32"])
@pytest.mark.parametrize("initial", [torch.bfloat16, torch.float32])
def test_fsdp_storage_cast_preserves_batch_and_rank_local_precision(loader, initial, unshard):
    model = _model().to(dtype=initial)
    policy = _wrap_for_precision_test(model, unshard=unshard)
    assert next(model.core.parameters()).dtype == torch.float32
    assert policy.param_dtype == (torch.bfloat16 if unshard is None else torch.float32)
    assert model.vlm.weight.dtype == torch.bfloat16
    batch = _encode_batch(model, _collate([_miss(1)]))
    assert batch["action"].dtype == batch["vlm_context_cache"].dtype == policy.param_dtype
    assert len(loader) == 1


def test_device_only_move_does_not_reset_fsdp_compute_dtype(loader):
    model = _model().bfloat16()
    model.cast_for_fsdp(storage_dtype=torch.float32, compute_dtype=torch.bfloat16)
    model.cpu()
    assert model._dtype == torch.bfloat16
    model.to(device="cpu")
    assert next(model.core.parameters()).dtype == torch.float32
    assert _encode_batch(model, _collate([_hit(0)]))["action"].dtype == torch.bfloat16
    model.float()
    assert _encode_batch(model, _collate([_hit(0)]))["action"].dtype == torch.float32


@pytest.mark.parametrize("unshard", [None, "bfloat16"])
def test_fsdp_infers_precision_after_casting_around_a_pinned_tower(unshard):
    class PinnedVAE(InternW0DeltaArchModel):
        tower_dtypes = {"vae": torch.float32}

    cfg = InternW0DeltaConfig(dtype="float32")
    core = PinnedVAE.build_core(_tiny_spec(), config=cfg)
    model = PinnedVAE(cfg, core, vae=nn.Linear(1, 1), image_encoder=None)
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    policy = _wrap_for_precision_test(model, storage="bfloat16", unshard=unshard)
    assert next(core.parameters()).dtype == torch.bfloat16
    assert model.vae.weight.dtype == torch.float32
    assert policy.param_dtype == (None if unshard is None else torch.bfloat16)


def test_train_begin_places_unbound_rank_local_tower_on_training_device(loader):
    from loongforge.embodied.distributed import DistributedContext

    model = _model().bfloat16()
    ctx = DistributedContext()
    ctx.device = torch.device("meta")
    model.on_train_begin(ctx=ctx)
    assert model.vlm.weight.device == ctx.device
    assert model.vlm.weight.dtype == torch.bfloat16
    assert not model.vlm.training and not model.vlm.weight.requires_grad
    assert next(model.core.parameters()).device.type == "cpu"


def test_failed_vlm_initialization_preserves_rng(monkeypatch):
    def factory(*, spec, config, device, dtype):
        torch.rand(7)
        raise RuntimeError("failed to load weights")

    monkeypatch.setattr(internw0_delta_spec_module, "QwenVLEncoder", factory)
    cfg = InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4,
                             action_vlm_encoder={"model_path": "/fake/online-vlm"})
    spec = _cached_video_spec(cfg)
    rng = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="failed to load weights"):
        InternW0DeltaArchModel.build_towers(cfg, spec)
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA RNG requires a GPU")
def test_model_vlm_device_change_preserves_cpu_and_cuda_rng(loader):
    model = _model()
    encoder = model.vlm
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone()
    model.to(device=device)
    assert model.vlm is encoder and encoder.weight.device == device
    _encode_batch(model, _collate([_miss(0)]))
    model.cpu()
    assert model.vlm is encoder and encoder.weight.device.type == "cpu"
    assert len(loader) == 1
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))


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
    encoder = model.vlm
    assert not encoder.training and all(not p.requires_grad for p in encoder.parameters())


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

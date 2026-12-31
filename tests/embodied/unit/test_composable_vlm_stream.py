# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``vlm_stream`` family shell: stream/condition batch mapping with no frozen towers.

The family runs the VLM inside the core ("VLM-as-a-stream"), so the shell owns
no tower and reads every stream and condition through its declared
``BatchSource``, falling back to ``SampleTensor`` / ``SampleCondition``. The
checks cover:

1. the config adds no weight path and stays abstract;
2. ``encode_batch`` maps the spec's batch keys, casts masks, forwards
   ``global_step`` and model-dtype targets, and omits absent keys;
3. a batch check that implements ``DeclaresBatchInputs`` gets its inputs
   forwarded and sees the encoded batch;
4. a missing stream key names the key; a spec with no streams is rejected;
5. the family declares no towers and rejects an injected tower;
6. ``on_train_begin`` binds the data-parallel group as the loss group unless
   one was set explicitly;
7. ``forward`` returns a scalar loss and the per-term metrics.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, replace

import pytest
import torch
from torch import nn

from loongforge.engines.torch.distributed import DistributedContext
from loongforge.models.embodied.composable.factory import (
    ArchModelConfig,
    VlmStreamFamilyBase,
    VlmStreamFamilyConfig,
)
from loongforge.models.embodied.composable.factory import families as families_pkg
from loongforge.models.embodied.composable.spec.batch_inputs import DeclaresBatchInputs
from loongforge.models.embodied.composable.spec.arch import ArchSpec
from loongforge.models.embodied.composable.streams.sources import SampleTensor
from test_composable_blocks import BATCH, CONTEXT_LEN, tiny_spec


@dataclass(frozen=True)
class TinyVlmConfig(VlmStreamFamilyConfig):
    """Concrete config for the shell tests, bypassing the provider registry."""

    model_type: str = "vlm_stream_test"

    def provider_kwargs(self):
        return {}


def replace_stream(spec: ArchSpec, name: str, **changes) -> ArchSpec:
    """Rewrite one stream in place, inside its attention group.

    ``ArchSpec.streams`` is derived from ``attention_groups``, so a
    stream cannot be swapped through ``dataclasses.replace(spec, streams=...)``.
    """
    groups = tuple(
        dataclasses.replace(group, streams=tuple(
            dataclasses.replace(s, **changes) if s.name == name else s
            for s in group.streams))
        for group in spec.attention_groups)
    return dataclasses.replace(spec, attention_groups=groups)


@pytest.fixture(scope="module")
def spec() -> ArchSpec:
    """The fastwam tiny topology with a plain tensor video source and no tower."""
    return replace_stream(tiny_spec("fastwam_composable"), "video",
                          source=SampleTensor(), source_encoder=None)


def make_shell(spec: ArchSpec) -> VlmStreamFamilyBase:
    """A family shell around the core built from ``spec``."""
    return VlmStreamFamilyBase(TinyVlmConfig(dtype="float32"), VlmStreamFamilyBase.build_core(spec))


def make_sample(spec: ArchSpec) -> dict[str, torch.Tensor]:
    """A batch in the keys the tiny fastwam spec declares."""
    geo = spec.geometry
    conds = {cond.name: cond for cond in spec.conditions}
    return {
        "video": torch.randn(BATCH, geo.latent_channels, *geo.latent_grid),
        "action": torch.randn(BATCH, geo.action_horizon, geo.action_dim),
        "context": torch.randn(BATCH, CONTEXT_LEN, conds["text"].width),
        "proprio": torch.randn(BATCH, geo.action_horizon, conds["proprio"].source_width),
        "image_is_pad": torch.zeros(BATCH, geo.num_frames, dtype=torch.uint8),
        "action_is_pad": torch.zeros(BATCH, geo.action_horizon, dtype=torch.uint8),
    }


def test_family_config_adds_no_weight_path_and_stays_abstract():
    with pytest.raises(TypeError, match="abstract"):
        VlmStreamFamilyConfig()
    names = [field.name for field in dataclasses.fields(VlmStreamFamilyConfig)]
    assert names == [field.name for field in dataclasses.fields(ArchModelConfig)]
    assert "model_id" not in names


def test_family_is_exported_from_factory_and_families():
    assert VlmStreamFamilyBase is families_pkg.VlmStreamFamilyBase
    assert VlmStreamFamilyConfig is families_pkg.VlmStreamFamilyConfig


def test_family_declares_no_towers(spec):
    assert VlmStreamFamilyBase.tower_sources == {}
    assert VlmStreamFamilyBase.build_towers(TinyVlmConfig(dtype="float32"), spec) == {}
    assert VlmStreamFamilyBase._tower_sources_for(spec) == {}
    with pytest.raises(TypeError, match=r"got towers \['vae'\] that are not in tower_sources"):
        VlmStreamFamilyBase(TinyVlmConfig(dtype="float32"),
                            VlmStreamFamilyBase.build_core(spec), vae=nn.Identity())


def test_encode_batch_maps_streams_conditions_and_masks(spec):
    geo = spec.geometry
    conds = {cond.name: cond for cond in spec.conditions}
    sample = make_sample(spec)
    shell = make_shell(spec)
    encoded = shell.encode_batch({**sample, "global_step": 7})
    assert encoded["global_step"] == 7
    assert set(encoded) == {
        "global_step", "video", "action", "context", "proprio", "image_is_pad", "action_is_pad"}
    assert tuple(encoded["video"].shape) == (BATCH, geo.latent_channels, *geo.latent_grid)
    assert tuple(encoded["action"].shape) == (BATCH, geo.action_horizon, geo.action_dim)
    assert tuple(encoded["context"].shape) == (BATCH, CONTEXT_LEN, conds["text"].width)
    # An encoded condition collapses the time axis: raw[:, 0, :] enters the encoder.
    assert tuple(encoded["proprio"].shape) == (BATCH, conds["proprio"].source_width)
    for key in ("video", "action", "context", "proprio"):
        assert encoded[key].dtype is torch.float32
    assert encoded["image_is_pad"].dtype is torch.bool
    assert encoded["action_is_pad"].dtype is torch.bool


def test_encode_batch_omits_absent_inputs(spec):
    sample = make_sample(spec)
    sample.pop("image_is_pad")
    shell = make_shell(spec)
    encoded = shell.encode_batch(sample)
    assert "image_is_pad" not in encoded
    assert "action_is_pad" in encoded
    assert "global_step" not in encoded


def test_encode_batch_forwards_target_keys_in_the_model_dtype(spec):
    losses = tuple(
        replace(loss, target_key="video_target") if loss.name == "video_flow"
        else replace(loss, target_key="action_target") if loss.name == "action_flow"
        else loss
        for loss in spec.losses)
    target_spec = replace(spec, losses=losses)
    assert set(target_spec.target_keys) == {"video_target", "action_target"}
    shell = make_shell(target_spec)
    sample = make_sample(target_spec)
    sample["video_target"] = torch.zeros(BATCH, dtype=torch.int64)
    sample["action_target"] = torch.zeros(BATCH, target_spec.geometry.action_horizon,
                                          target_spec.geometry.action_dim, dtype=torch.float64)
    encoded = shell.encode_batch(sample)
    assert encoded["video_target"].dtype is torch.int64
    assert encoded["action_target"].dtype is torch.float32
    assert tuple(encoded["action_target"].shape) == (
        BATCH, target_spec.geometry.action_horizon, target_spec.geometry.action_dim)


def test_encode_batch_omits_absent_target(spec):
    losses = tuple(replace(loss, target_key="action_target") if loss.name == "action_flow" else loss
                   for loss in spec.losses)
    target_spec = replace(spec, losses=losses)
    shell = make_shell(target_spec)
    encoded = shell.encode_batch(make_sample(target_spec))
    assert "action_target" not in encoded


class _ExtraMaskCheck(DeclaresBatchInputs):
    """Batch check declaring one mask input and recording the encoded batch."""

    batch_inputs = (("extra_mask", torch.bool),)

    def __init__(self):
        self.seen = None

    def __call__(self, batch):
        self.seen = dict(batch)


def test_encode_batch_forwards_declared_check_inputs_and_runs_checks(spec):
    check = _ExtraMaskCheck()
    calls = []

    def plain_check(batch):
        calls.append(batch)

    class Shell(VlmStreamFamilyBase):
        batch_checks = (check, plain_check)

    shell = Shell(TinyVlmConfig(dtype="float32"), VlmStreamFamilyBase.build_core(spec))
    sample = make_sample(spec)
    sample["extra_mask"] = torch.ones(BATCH, dtype=torch.uint8)
    sample["plain_only"] = torch.ones(BATCH)
    encoded = shell.encode_batch(sample)
    assert encoded["extra_mask"].dtype is torch.bool
    assert "plain_only" not in encoded
    assert check.seen is not None
    assert check.seen["extra_mask"].dtype is torch.bool
    assert len(calls) == 1 and "extra_mask" in calls[0]


def test_missing_stream_key_names_the_key(spec):
    sample = make_sample(spec)
    del sample["video"]
    shell = make_shell(spec)
    with pytest.raises(KeyError, match="composable batch needs 'video'"):
        shell.encode_batch(sample)


class _NoStreamsSpec:
    model_type = "stub"
    streams = ()
    conditions = ()
    batch_inputs = ()
    target_keys = ()


class _NoStreamsCore:
    spec = _NoStreamsSpec()

    def frozen_module_paths(self):
        return ()


def test_encode_batch_needs_at_least_one_stream():
    shell = VlmStreamFamilyBase(TinyVlmConfig(dtype="float32"), _NoStreamsCore())
    with pytest.raises(ValueError, match="at least one stream"):
        shell.encode_batch({})


def test_on_train_begin_binds_the_loss_group_from_the_data_parallel_group(spec):
    shell = make_shell(spec)
    assert shell.core.loss_process_group is None
    ctx = DistributedContext()
    group = object()
    ctx.data_parallel_group = group
    shell.on_train_begin(ctx=ctx)
    assert shell.core.loss_process_group is group
    other = object()
    shell.core.loss_process_group = other
    shell.on_train_begin(ctx=ctx)
    assert shell.core.loss_process_group is other


def test_forward_returns_a_scalar_loss_and_metrics(spec):
    shell = make_shell(spec)
    total, metrics = shell(make_sample(spec))
    assert total.ndim == 0 and torch.isfinite(total)
    assert {"loss_video_flow", "loss_action_flow"} <= set(metrics)

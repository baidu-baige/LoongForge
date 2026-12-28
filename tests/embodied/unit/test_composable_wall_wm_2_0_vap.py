# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""WALL-WM 2.0 VAP layout contracts, independent of model weights and the reference checkout."""

from __future__ import annotations

import pickle
from copy import deepcopy
from dataclasses import astuple, replace

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.data.embodied.wall_wm_2_0_vap.transforms.data_configuration_wall_wm_2_0_vap import (
    WallWm20VapDataConfig, resolve_vap_model_config,
)
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap import WallWm20VapArchModel, WallWm20VapConfig
from loongforge.models.embodied.composable.factory.wall_wm_2_0_vap.noising import Role, noisy_action, unpatchify_video
from loongforge.models.embodied.composable.streams.blocks.paired_streams import PairedModality
from loongforge.models.embodied.composable.geometry.phases import Phase

_HISTORY = (32, 64, 96, 128, 256)


def _core(config):
    with torch.device("meta"):
        return WallWm20VapArchModel.build_core(config.build_spec(), config=config)


@pytest.mark.parametrize("text, memory, total", [(64, False, 3312), (64, True, 3824), (512, True, 4272)])
def test_paired_layout(text, memory, total):
    config = WallWm20VapConfig(text_capacity=text, first_frame_memory_enabled=memory,
                               history_offsets=_HISTORY if memory else (), robust_a0=memory,
                               ptf={"action_prefix_noise_probability": 0.8} if memory else {})
    spec = config.build_spec()
    layout = spec.build_layout()
    assert deepcopy(spec) == spec
    assert pickle.loads(pickle.dumps(spec)) == spec
    assert layout.stream_names == ("video_text", "action")
    assert layout.total == total and total % 64 == 48
    assert spec.geometry.latent_grid == (9, 16, 20)
    assert spec.geometry.num_views == 1
    prefix = text + (480 if memory else 0)
    end = prefix + 3120
    assert layout.range_of("video_text").stop == end
    ref = spec.head("video_flow").source
    assert ref.phase == Phase.FUTURE and ref.token_range is None
    assert spec.resolve_ref(ref).token_range == (end - 1920, end)
    assert layout.phase_range("video_text", Phase.FUTURE) == (end - 1920, end)
    assert layout.labels_of("stream_id").tolist() == [0] * end + [1] * (total - end)
    assert not layout.labels_of("is_padding").any()

    modality = layout.labels_of("modality")
    assert (modality[:text] == PairedModality.TEXT).all()
    assert (modality[text:prefix] == PairedModality.MEMORY).all()
    assert (modality[prefix:end] == PairedModality.VIDEO).all()
    assert (modality[end:] == PairedModality.ACTION).all()
    role, stage = layout.labels_of("ptf_role"), layout.labels_of("stage")
    assert (role[:prefix + 240] == Role.CONDITION).all()
    assert (stage[:prefix + 240] == -1).all()
    assert stage[prefix + 240:end].tolist() == [1] * 1920 + [3] * 960
    assert role[prefix + 240:end].tolist() == [Role.CLEAN] * 960 + [Role.NOISY] * 1920
    blocks = [Role.CLEAN] + ([Role.ROBUST] if memory else []) + [Role.NOISY, Role.CLEAN, Role.NOISY]
    assert role[end:].tolist() == [r for r in blocks for _ in range(32)]
    assert stage[end:].tolist() == [0] * (96 if memory else 64) + [2] * 64

    frames = layout.labels_of("frame")[prefix:end].reshape(-1, 80)
    per_view = [0] * 3 + [1, 2, 3, 4] * 6 + [5, 6, 7, 8] * 3
    assert torch.equal(frames, torch.tensor(per_view)[:, None].expand(-1, 80))
    view = layout.labels_of("view")
    assert (view[:text] == -1).all() and (view[end:] == -1).all()
    assert (view[text:prefix] == 0).all()
    per_chunk = [0] * 4 + [1] * 4 + [2] * 4
    expected = torch.tensor([0, 1, 2] + per_chunk * 3).repeat_interleave(80)
    assert torch.equal(view[prefix:end], expected)
    cells = layout.labels_of("row")[text:end] * 10 + layout.labels_of("col")[text:end]
    assert torch.equal(cells, torch.arange(80).repeat(len(cells) // 80))


def test_provider_accepts_one_geometry_source_and_rejects_stale_layout_arguments():
    from loongforge.models.embodied.composable.spec.core import get_provider

    provider = get_provider("wall_wm_2_0_vap")
    cfg = WallWm20VapConfig()
    assert provider(geometry=cfg.input_geometry).geometry is cfg.input_geometry
    for kw in ({"action_steps_per_chunk": 16}, {"video_frames_per_chunk": 8}):
        with pytest.raises(ValueError, match="chunk lengths"):
            provider(geometry=cfg.input_geometry, **kw)
    with pytest.raises((TypeError, ValueError), match="layout"):
        provider(layout=object(), text_capacity=32)


def test_video_supervision_reverses_both_patch_and_camera_order():
    core = _core(WallWm20VapConfig())
    tokens = torch.arange(1920 * 192).view(1, 1920, 192)
    result = unpatchify_video(core.spec, tokens)
    assert result.shape == (1, 3, 48, 8, 16, 20)
    # Inverse reference: take true 2x2 windows from each camera before interleaving chunks.
    windows = result.unfold(-2, 2, 2).unfold(-2, 2, 2)
    packed = windows.unflatten(3, (2, 4)).permute(0, 3, 1, 4, 5, 6, 7, 8, 2)
    assert torch.equal(packed.reshape_as(tokens), tokens)
    assert result[0, 0, 0, 0, :2, :2].tolist() == [[0, 48], [96, 144]]


@pytest.mark.parametrize("robust, length, first", [(False, 128, 32), (True, 160, 64)])
def test_action_supervision_never_selects_clean_or_robust_tokens(robust, length, first):
    cfg = WallWm20VapConfig(robust_a0=robust, ptf={"action_prefix_noise_probability": 0.8})
    core = _core(cfg)
    x = torch.arange(length, dtype=torch.float32).view(1, length, 1).expand(2, -1, 20).requires_grad_()
    pred = noisy_action(core.spec, x)
    expected = torch.cat((torch.arange(first, first + 32), torch.arange(length - 32, length)))
    assert torch.equal(pred, x.index_select(1, expected))
    pred.sum().backward()
    grad = torch.zeros_like(x)
    grad[:, expected] = 1
    assert torch.equal(x.grad, grad)


def test_config_snapshots_sequences_before_resolving_cached_shapes():
    offsets, weights, axes = [32], [1.0] * 20, [8, 36, 42, 42]
    model = WallWm20VapConfig(first_frame_memory_enabled=True, history_offsets=offsets,
                              action_loss_dimension_weights=weights, rope_axes_dim=axes)
    offsets.append(64)
    weights[0] = -1
    axes.clear()
    assert model.history_offsets == (32,) and model.memory_slots == 2
    assert model.action_loss_dimension_weights == (1.0,) * 20
    assert model.rope_axes_dim == (8, 36, 42, 42)
    new = replace(model, history_offsets=offsets)
    offsets.clear()
    assert new.history_offsets == (32, 64) and new.memory_slots == 3
    assert model.build_spec().layout_transform.memory_slots == 2
    assert new.build_spec().layout_transform.memory_slots == 3
    assert WallWm20VapConfig(*astuple(new)) == new
    assert pickle.loads(pickle.dumps(new)) == deepcopy(new) == new


@pytest.mark.parametrize("name,value", [
    ("history_offsets", 123), ("history_offsets", ""), ("action_loss_dimension_weights", None),
    ("rope_axes_dim", {8, 36, 42}),
])
def test_recipe_requires_ordered_numeric_sequences(name, value):
    with pytest.raises(ValueError, match=name):
        WallWm20VapConfig(**{name: value})


def test_recipe_resolves_typed_overrides_before_data_loading():
    cfg = OmegaConf.merge(OmegaConf.structured(WallWm20VapConfig), {
        "geometry": {"frame_height": 512, "frame_width": 640, "patch_size": [1, 2, 2]},
        "first_frame_memory_enabled": True, "history_offsets": list(_HISTORY),
        "video_frames_per_chunk": 8, "action_steps_per_chunk": 16,
    })
    model = OmegaConf.to_object(cfg)
    assert model.history_offsets == _HISTORY
    assert isinstance(model.rope_axes_dim, tuple) and isinstance(model.action_loss_dimension_weights, tuple)
    data = WallWm20VapDataConfig(future_length=16)
    resolved = resolve_vap_model_config(None, model, data)
    assert resolved is model
    assert resolved.build_spec().geometry is resolved.input_geometry
    layout = resolved.build_spec().build_layout()
    memory = layout.labels_of("modality") == PairedModality.MEMORY
    assert int(memory.sum()) == 480
    assert layout.labels_of("row")[memory].tolist() == [r for r in range(1, 16, 2) for _ in range(10)] * 6
    assert layout.labels_of("col")[memory].tolist() == list(range(1, 20, 2)) * 48
    with pytest.raises(ValueError, match="future_length"):
        resolve_vap_model_config(None, model, replace(data, future_length=32))


@pytest.mark.parametrize("changes", [
    {"geometry": {"num_views": 3}},
    {"geometry": {"action_dim": 7}},
    {"geometry": {"latent_channels": 16}},
    {"first_frame_memory_enabled": True, "geometry": {"frame_width": 288}},
    {"geometry": {"action_horizon": 32}},
    {"geometry": {"num_frames": 17}},
    {"geometry": {"prefix_latent_frames": 1}},
    {"geometry": {"action_video_freq_ratio": 8}},
    {"text_capacity": 513}, {"text_capacity": False}, {"action_steps_per_chunk": 0},
    {"video_frames_per_chunk": 3}, {"video_frames_per_chunk": None}, {"action_steps_per_chunk": None},
    {"history_offsets": (32,)},
    {"first_frame_memory_enabled": True, "history_offsets": (32, 32)},
    {"first_frame_memory_enabled": True, "history_offsets": (32, True)},
    {"first_frame_memory_enabled": True, "history_offsets": (64, 32)},
])
def test_invalid_recipe_is_rejected_before_model_construction(changes):
    with pytest.raises(ValueError):
        WallWm20VapConfig(**changes)


def test_wrong_head_spans_and_incompatible_backends_are_rejected():
    core = _core(WallWm20VapConfig())
    with pytest.raises(ValueError, match="noisy video"):
        unpatchify_video(core.spec, torch.zeros(1, 1920, 48))
    with pytest.raises(ValueError, match="packed action"):
        noisy_action(core.spec, torch.zeros(1, 64, 20))
    with pytest.raises(ValueError, match="backend"):
        WallWm20VapDataConfig(backend="other")


@pytest.mark.parametrize("geometry", [
    {"num_views": True}, {"action_horizon": 64.0}, {"action_video_freq_ratio": 32.0},
    {"patch_size": [True, 2, 2]}, {"frame_height": 256.0},
])
def test_yaml_geometry_rejects_non_integer_dimensions(geometry):
    cfg = OmegaConf.merge(OmegaConf.structured(WallWm20VapConfig), {"geometry": geometry})
    with pytest.raises(ValueError, match="integer"):
        OmegaConf.to_object(cfg)

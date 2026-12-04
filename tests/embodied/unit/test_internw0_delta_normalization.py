# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO field conversion, normalization, sampling and recipe checks."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.embodied.data.datasets.internw0_delta.internw0_delta_dataset import (
    _InternW0EpisodeQuery,
    build_internw0_delta_dataset,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    InternW0KeyMappingTransform,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.normalization import InternW0FieldNormalizer
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _stats(width):
    low = torch.arange(width, dtype=torch.float32) / 5
    high = low + 2
    high[0] = low[0]  # Community constant ranges become scale=1, offset=-min.
    return {
        f"global_{key}": value.tolist()
        for key, value in [("min", low), ("max", high), ("q01", low), ("q99", high), ("mean", low), ("std", high)]
    }


def _field_stats():
    return dict(action={"default": _stats(7)}, state={"joint": _stats(7), "ee": _stats(9), "gripper": _stats(1)})


def _transform(stats=None, **kwargs):
    return InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32"),
        InternW0DataConfig(
            require_text_embedding_cache=False, use_image_transform=False, normalization_mode="min/max", **kwargs
        ),
        dataset_stats=stats,
    )


def _sample():
    return {
        "action": torch.ones(32, 7) * 20,
        "observation.states.joint_state": torch.arange(7, dtype=torch.float32),
        "observation.states.ee_state": torch.tensor([2.0, 3.0, 4.0, 0.0, 0.0, 0.0]),
        "observation.states.gripper_state": torch.tensor([0.2, 0.4]),
    }


@pytest.mark.parametrize("step,recent,pad", [(31, 0, True), (32, 0, False), (33, 1, False)])
def test_recent_is_previous_action_block_origin(step, recent, pad):
    query = _InternW0EpisodeQuery(tuple(range(0, 33, 4)), recent_lag=32)
    indices, padding = query.query_v2(None, step, step, 100)
    assert indices[:3] == [0, recent, step]
    assert padding[:3] == [False, pad, False]
    # The v3 adapter preserves the same boundary at a nonzero absolute origin.
    dataset = SimpleNamespace(
        meta=SimpleNamespace(
            episodes=[{"dataset_from_index": 100, "dataset_to_index": 200}], video_keys=["observation.images.image"]
        )
    )
    abs_indices, abs_padding = query.query_v3(dataset, step + 100, 0)
    assert abs_indices["observation.images.image"][:3] == [100, recent + 100, step + 100]
    assert abs_padding["observation.images.image_is_pad"][:3] == [False, pad, False]


def test_anchor_order_validation_only_applies_to_relative_sampler():
    InternW0DataConfig(memory_recent_offset=-32, episode_aware_sampling=True)
    with pytest.raises(ValueError, match="earlier"):
        InternW0DataConfig(memory_recent_offset=-32, episode_aware_sampling=False)


def test_libero_fields_merge_after_conversion_and_preserve_rotation():
    transform = _transform(_field_stats(), require_libero_state_fields=True)
    output = transform(_sample())
    assert not output["proprio_dim_is_pad"][40:57].any()
    assert output["proprio_dim_is_pad"][:40].all()
    assert output["proprio_dim_is_pad"][57:].all()
    assert output["proprio"][output["proprio_dim_is_pad"]].count_nonzero() == 0
    torch.testing.assert_close(output["proprio"][50:56], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), rtol=0, atol=0)
    torch.testing.assert_close(output["proprio"][56], torch.tensor(-0.1))
    assert output["action"][0, 47:53].tolist() == [5.0] * 6
    assert output["action"][0, 56] == 5
    assert output["action"][~output["action_mask"]].count_nonzero() == 0


def test_combined_ee_gripper_plus_joint_matches_separate_fields():
    raw = _sample()
    reference = _transform(_field_stats(), require_libero_state_fields=True)(raw)
    ee, gripper = raw.pop("observation.states.ee_state"), raw.pop("observation.states.gripper_state")
    raw["observation.state"] = torch.cat((ee, gripper))
    actual = _transform(_field_stats(), require_libero_state_fields=True)(raw)
    torch.testing.assert_close(actual["proprio"], reference["proprio"], rtol=0, atol=0)
    assert torch.equal(actual["proprio_dim_is_pad"], reference["proprio_dim_is_pad"])


def test_libero_recipe_rejects_missing_joint_and_raw_8d_stats():
    raw = {"action": torch.zeros(32, 7), "observation.state": torch.zeros(8)}
    with pytest.raises(ValueError, match="missing.*joint"):
        _transform(_field_stats(), require_libero_state_fields=True)(raw)
    with pytest.raises(ValueError, match="semantic field stats"):
        _transform({"state": _stats(8)})(raw)


def test_canonical_80d_stats_keep_full_canonical_path():
    output = _transform({"action": {"default": _stats(80)}, "state": _stats(80)})(
        {"action": torch.zeros(32, 80), "observation.state": torch.zeros(80)}
    )
    assert output["action"].shape == (32, 80)
    assert not output["proprio_dim_is_pad"].any()


def test_norm_stats_file_is_used_for_each_semantic_field(tmp_path, monkeypatch):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(_field_stats()))
    expected = _transform(_field_stats())(_sample())
    monkeypatch.chdir(tmp_path)
    actual = _transform(norm_stats_path=path.name)(_sample())
    torch.testing.assert_close(actual["action"], expected["action"], rtol=0, atol=0)
    torch.testing.assert_close(actual["proprio"], expected["proprio"], rtol=0, atol=0)


def test_libero_recipe_schema_and_reader_constraints(tmp_path, monkeypatch):
    recipe = OmegaConf.load(REPO / "configs/models/embodied/arch/internw0_delta.yaml")
    cfg = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(InternW0DataConfig), recipe.data, {"native_posttrain_recipe": "libero"})
    )
    model_cfg = InternW0DeltaConfig(**OmegaConf.to_container(recipe.model))
    assert -cfg.memory_recent_offset == model_cfg.action_horizon == 32
    assert cfg.normalization_mode == "min/max" and cfg.require_libero_state_fields
    assert cfg.norm_stats_path is None
    path = tmp_path / "libero_stats.json"
    path.write_text(json.dumps(_field_stats()))
    monkeypatch.chdir(tmp_path)
    transform = _transform(norm_stats_path=str(path), require_libero_state_fields=True)
    assert set(transform.field_normalizers) == {"action.default", "state.joint", "state.ee", "state.gripper"}
    args = SimpleNamespace(dataset_path="/tmp/unused", streaming=False, lerobotdataset_version="v1.0")
    with pytest.raises(ValueError, match="Unsupported lerobotdataset_version"):
        build_internw0_delta_dataset(model_cfg, cfg, args)


def test_native_libero_preserves_state_window_and_absolute_padded_gripper(tmp_path):
    stats = _field_stats()
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    raw = _sample()
    for key, value in tuple(raw.items()):
        if key.startswith("observation.states."):
            raw[key] = value.unsqueeze(0).repeat(32, 1)
    raw["action_is_pad"] = torch.zeros(32, dtype=torch.bool)
    raw["action_is_pad"][-2:] = True
    actual = _transform(
        native_posttrain_recipe="libero",
        norm_stats_path=str(path),
        libero_augmentation=False,
        require_vlm_cache=False,
    )(raw)
    expected = _transform(stats)(_sample())
    assert actual["proprio"].shape == (32, 80)
    torch.testing.assert_close(actual["proprio"][0], expected["proprio"], rtol=0, atol=0)
    padded = raw["action"][-1].clone()
    padded[:6] = 0.0
    normalized = InternW0FieldNormalizer(stats["action"]["default"], "min/max").forward(padded)
    torch.testing.assert_close(actual["action"][-1, 47:53], normalized[:6], rtol=0, atol=0)
    torch.testing.assert_close(actual["action"][-1, 56], normalized[6], rtol=0, atol=0)
    assert not actual["action_mask"][-1].any()


def test_libero_reader_derives_window_offsets_from_model_geometry(monkeypatch):
    monkeypatch.setattr(
        "loongforge.embodied.data.datasets.internw0_delta.internw0_delta_dataset._InternW0V2Dataset",
        lambda **kwargs: kwargs,
    )
    args = SimpleNamespace(
        dataset_path="/tmp/unused",
        streaming=False,
        lerobotdataset_version="v2.1",
        video_backend="pyav",
    )
    model = InternW0DeltaConfig(geometry={"action_horizon": 16, "action_video_freq_ratio": 2})
    cfg = InternW0DataConfig(memory_recent_offset=-16, require_libero_state_fields=True)
    reader = build_internw0_delta_dataset(model, cfg, args)
    assert reader["action_horizon"] == 16
    assert reader["observation_delta_indices"] == [-8, -16, *range(0, 17, 2)]
    indices, padding = reader["observation_query_fn"](None, 0, 16, 40)
    assert indices == [0, 0, *range(16, 33, 2)]
    assert not any(padding)

    short_window = InternW0DataConfig(num_video_frames=5, memory_recent_offset=-16, require_libero_state_fields=True)
    with pytest.raises(ValueError, match=r"video window must cover model\.geometry\.action_horizon"):
        build_internw0_delta_dataset(model, short_window, args)


@pytest.fixture
def community(monkeypatch):
    source = os.environ.get("INTERNW0_DELTA_SOURCE_ROOT")
    if not source or not (Path(source) / "wam").is_dir():
        pytest.skip("set INTERNW0_DELTA_SOURCE_ROOT to enable community data comparisons")
    root = Path(source).resolve()
    monkeypatch.syspath_prepend(str(root))
    modules = [
        importlib.import_module(name)
        for name in (
            "wam.datasets.lerobot.utils.normalizer",
            "wam.datasets.lerobot.transforms.libero",
            "wam.datasets.lerobot.transforms.action_state_merger",
        )
    ]
    for module in modules:
        assert Path(module.__file__).resolve().is_relative_to(root)
    return SimpleNamespace(normalizer=modules[0], libero=modules[1], merger=modules[2], root=root)


@pytest.mark.parametrize("mode", ["min/max", "q99", "mean_std"])
def test_field_normalizer_matches_community_including_constant_and_passthrough_dims(community, mode):
    stats = _stats(9)
    value = torch.linspace(-10, 10, 27).reshape(3, 9)
    actual = InternW0FieldNormalizer(stats, mode, passthrough=tuple(range(3, 9))).forward(value)
    aliases = {"q99": "q01/q99", "mean_std": "z-score"}
    expected = community.normalizer.SingleFieldLinearNormalizer(
        {key.removeprefix("global_"): torch.tensor(v) for key, v in stats.items()},
        mode=aliases.get(mode, mode),
        passthrough_dims=tuple(range(3, 9)),
    ).forward(value)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_complete_libero_fields_match_community_with_official_statistics(community):
    stats_path = community.root.parent / "assets/stats/libero.json"
    raw = _sample()
    raw["action"] = torch.linspace(-2, 2, 224).reshape(32, 7)
    raw["observation.states.ee_state"] = torch.tensor([0.2, -0.1, 0.3, 0.2, -0.5, 0.7])
    actual = _transform(norm_stats_path=str(stats_path), require_libero_state_fields=True)(raw)
    recipe = OmegaConf.load(community.root.parent / "configs/data/libero.yaml").train
    processor = recipe.processor
    merger = community.merger.ConcatLeftAlign(
        action_target_dim=80,
        state_target_dim=80,
        action_target_slices=OmegaConf.to_container(processor.action_state_merger.action_target_slices),
        state_target_slices=OmegaConf.to_container(processor.action_state_merger.state_target_slices),
    )
    merger.set_shape_meta(OmegaConf.to_container(recipe.shape_meta))
    reference = {
        "action": {"default": raw["action"].clone()},
        "state": {
            "joint": raw["observation.states.joint_state"][None].clone(),
            "ee": raw["observation.states.ee_state"][None].clone(),
            "gripper": raw["observation.states.gripper_state"][None].clone(),
        },
    }
    reference = community.libero.LiberoRight80NoFrameTransform().forward(reference)
    stats = json.loads(stats_path.read_text())
    for kind in ("action", "state"):
        for name, value in reference[kind].items():
            normalizer = community.normalizer.SingleFieldLinearNormalizer(
                {
                    key.removeprefix("global_"): torch.tensor(v)
                    for key, v in stats[kind][name].items()
                    if key.startswith("global_")
                },
                mode="min/max",
                passthrough_dims=tuple(range(3, 9)) if name == "ee" else (),
            )
            reference[kind][name] = normalizer.forward(value)
    reference = merger.forward(reference)
    torch.testing.assert_close(actual["action"], reference["action"], rtol=0, atol=0)
    torch.testing.assert_close(actual["proprio"], reference["state"][0], rtol=0, atol=0)
    assert torch.equal(actual["action_dim_is_pad"], reference["action_dim_is_pad"])
    assert torch.equal(actual["proprio_dim_is_pad"], reference["state_dim_is_pad"])


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_rotation_conversion_matches_community_at_zero_and_small_angles(community, dtype):
    from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
        _axis_angle_to_rotation_6d,
    )

    rotation = importlib.import_module("wam.datasets.lerobot.utils.rotation")
    values = torch.tensor(
        [[0.0, 0.0, 0.0], [1e-8, -1e-9, 1e-10], [1e-5, -1e-4, 0.01], [0.2, -0.5, 0.7], [3.141592653589793, 0.0, 0.0]],
        dtype=dtype,
    )
    expected = rotation.axis_angle_to_matrix(values)[..., :, :2].transpose(-1, -2).reshape(-1, 6)
    torch.testing.assert_close(_axis_angle_to_rotation_6d(values), expected, rtol=0, atol=0)


def test_libero_does_not_silently_skip_missing_field_normalization_stats():
    with pytest.raises(ValueError, match="semantic field normalization stats"):
        _transform(require_libero_state_fields=True)

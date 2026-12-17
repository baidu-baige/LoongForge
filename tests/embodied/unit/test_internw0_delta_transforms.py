# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Image augmentation, camera layouts and canonical field normalization."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn
from torchvision.transforms import Resize

from loongforge.embodied.data.datasets.internw0_delta.internw0_delta_dataset import (
    build_internw0_delta_dataset,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
    InternW0DeltaPreprocessor,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    InternW0KeyMappingTransform,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.fields import (
    InternW0FieldNormalizer,
    InternW0PosttrainFields,
)
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.embodied.model.arch.factory.internw0_delta.preprocess import _materialize_vlm_batch


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _image_transform(*, vlm=False, augmentation=False):
    return InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4 if vlm else None),
        InternW0DataConfig(
            require_text_embedding_cache=False,
            require_vlm_cache=False,
            libero_augmentation=augmentation,
        ),
        defer_vlm_online_encoding=vlm,
    )


def _image_sample(images):
    return dict(
        task="pick up object",
        action=torch.zeros(32, 80),
        **{
            "observation.state": torch.zeros(80),
            "observation.images.image": images,
            "observation.images.wrist_image": images.flip(-1),
        },
    )


@pytest.mark.parametrize("defer", [False, True])
def test_custom_text_template_keeps_the_original_vlm_instruction(defer):
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import DEFAULT_ROBOT_PROMPT

    seen = []

    def encode(*, frames, prompts, **kwargs):
        seen.extend(prompts)
        return torch.ones(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)

    config = InternW0DataConfig(prompt_template="Task: {task}", require_text_embedding_cache=False,
                                require_vlm_cache=False)
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(action_vlm_context_width=4), config,
        vlm_online_encoder=encode, defer_vlm_online_encoding=defer,
    )
    sample = _image_sample(torch.zeros(11, 3, 32, 48))
    sample["task"] = "pick cup."
    result = transform(sample)
    assert result["prompt"] == "Task: pick cup."
    assert (result["vlm_prompt"] if defer else seen[0]) == DEFAULT_ROBOT_PROMPT.format(task="pick cup.")
    sample["prompt"] = result["prompt"]
    del sample["task"]
    with pytest.raises(ValueError, match="task"):
        transform(sample)


def test_libero_training_augmentation_replays_and_preserves_padded_state():
    raw = torch.rand(11, 3, 32, 48, generator=torch.Generator().manual_seed(3))
    sample = _image_sample(raw)
    sample["observation.state"] = torch.zeros(7)
    transform = _image_transform(vlm=True, augmentation=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        first = transform(sample)
        first_rng = torch.get_rng_state()
        torch.manual_seed(17)
        second = transform(sample)
        assert torch.equal(torch.get_rng_state(), first_rng)
    transform.eval()
    baseline = transform(sample)
    for key in ("video", "memory_video_anchor", "memory_video_recent", "vlm_current_images", "proprio"):
        assert torch.equal(first[key], second[key])
        assert not torch.equal(first[key], baseline[key])
    assert torch.equal(first["proprio_dim_is_pad"], baseline["proprio_dim_is_pad"])
    assert torch.count_nonzero(first["proprio"][first["proprio_dim_is_pad"]]) == 0
    assert torch.equal(first["action"], baseline["action"])


@pytest.mark.parametrize("shape", [(512, 512), (240, 320), (192, 256)])
def test_two_camera_canvas_matches_community_torchvision_resize_bitwise(shape):
    raw = torch.rand(11, 3, *shape, generator=torch.Generator().manual_seed(37))
    sample = _image_sample(raw)
    actual = _image_transform()(sample)
    assert actual["video"].shape == (3, 9, 384, 256)
    assert actual["memory_video_anchor"].shape == (3, 384, 256)
    assert actual["video_spatial_valid_mask"].shape == (384, 256)
    assert actual["video_spatial_valid_mask"].all()
    resize = Resize((192, 256))
    expected = torch.cat((resize(raw), resize(raw.flip(-1))), dim=-2) * 2 - 1
    torch.testing.assert_close(actual["memory_video_anchor"], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual["memory_video_recent"], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual["video"], expected[2:].permute(1, 0, 2, 3), rtol=0, atol=0)


def test_vlm_preserves_camera_names_raw_pixels_and_each_camera_current_padding():
    raw = torch.rand(11, 3, 192, 256, generator=torch.Generator().manual_seed(37))
    sample = _image_sample(raw)
    sample["observation.images.image_is_pad"] = torch.tensor([False, False, True] + [False] * 8)
    sample["observation.images.wrist_image_is_pad"] = torch.zeros(11, dtype=torch.bool)
    output = _image_transform(vlm=True)(sample)
    assert output["vlm_current_view_names"] == "image|wrist_image"
    assert output["vlm_current_view_valid_mask"].tolist() == [False, True]
    torch.testing.assert_close(output["vlm_current_images"][0], raw[2] * 255, rtol=0, atol=0)
    collator = InternW0DeltaPreprocessor(SimpleNamespace(action_vlm_context_width=4), None)
    batch = collator([output])
    assert batch.vlm_miss_view_names == ["image|wrist_image"]
    seen = []

    class Encoder(nn.Module):
        def forward(self, *, frames, prompts, view_valid_mask, view_names):
            seen.append((view_names, view_valid_mask.clone()))
            return torch.ones(1, 2, 4), torch.ones(1, 2, dtype=torch.bool)

    sample = batch.to_sample()
    condition = InternW0DeltaConfig(action_vlm_context_width=4).build_spec().condition("vlm")
    _materialize_vlm_batch(
        sample, encoder=Encoder(), condition=condition, device=torch.device("cpu"), dtype=torch.float32,
    )
    assert seen[0][0] == ["image|wrist_image"]
    assert seen[0][1].tolist() == [[[False, True]]]
    assert "vlm_miss_view_names" not in sample


def test_dark_uint8_rgb_keeps_its_byte_scale_in_video_and_vlm():
    raw = torch.ones(11, 3, 192, 256, dtype=torch.uint8)
    result = _image_transform(vlm=True)(_image_sample(raw))
    assert torch.all(result["vlm_current_images"] == 1)
    torch.testing.assert_close(result["video"][0, 0, 0, 0], torch.tensor(1.0 / 255.0) * 2 - 1, rtol=0, atol=0)


def test_three_camera_canvas_preserves_configured_view_order_and_masks():
    raw = torch.rand(11, 3, 24, 32, generator=torch.Generator().manual_seed(37))
    keys = ("observation.images.head", "observation.images.left", "observation.images.right")
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4),
        InternW0DataConfig(
            camera_keys=keys, video_concat="robotwin", require_text_embedding_cache=False, require_vlm_cache=False
        ),
        defer_vlm_online_encoding=True,
    )
    sample = {
        "action": torch.ones(32, 80),
        "observation.state": torch.ones(80),
        "action_mask": torch.ones(32, 80, dtype=torch.bool),
        "action_dim_is_pad": torch.zeros(80, dtype=torch.bool),
        "proprio_dim_is_pad": torch.zeros(80, dtype=torch.bool),
        keys[0]: raw,
        keys[1]: raw.flip(-1),
        keys[2]: raw.flip(-2),
    }
    sample["action_mask"][1, 3] = False
    sample["action_dim_is_pad"][5] = True
    sample["proprio_dim_is_pad"][7] = True
    actual = transform(sample)
    bottom = torch.cat((Resize((128, 128))(raw.flip(-1)), Resize((128, 128))(raw.flip(-2))), dim=-1)
    expected = torch.cat((Resize((256, 256))(raw), bottom), dim=-2) * 2 - 1
    torch.testing.assert_close(actual["video"], expected[2:].permute(1, 0, 2, 3), rtol=0, atol=0)
    assert actual["vlm_current_view_names"] == "head|left|right"
    assert not actual["action_mask"][1, 3] and actual["action"][1, 3] == 0
    assert not actual["action_mask"][:, 5].any() and actual["proprio"][7] == 0


@pytest.mark.parametrize("cache_field", ("video_latents", "vlm_context_cache"))
def test_bimanual_augmentation_rejects_inline_visual_features(cache_field):
    cfg = InternW0DataConfig(
        native_posttrain_recipe="robodojo", norm_stats_path="unused_in_transform.json",
        require_text_embedding_cache=False, require_vlm_cache=False,
    )
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4),
        cfg,
        defer_vlm_online_encoding=True,
    )
    frames = torch.zeros(11, 3, 24, 32)
    sample = dict.fromkeys(cfg.camera_keys, frames)
    sample[cache_field] = torch.ones(1)
    with pytest.raises(ValueError, match="native posttrain augmentation requires online visual features"):
        transform(sample)


def test_single_masked_canvas_has_neutral_lower_half():
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=None),
        InternW0DataConfig(video_concat="single_masked", require_text_embedding_cache=False),
    )
    output = transform(
        {
            "action": torch.zeros(32, 80),
            "observation.state": torch.zeros(80),
            "observation.images.head": torch.ones(11, 3, 24, 32),
        }
    )
    assert output["video_spatial_valid_mask"][:192].all()
    assert not output["video_spatial_valid_mask"][192:].any()
    assert output["video"][:, :, 192:].count_nonzero() == 0


@pytest.mark.parametrize("layout,views", [("grid2x2", 4), ("head_right_wrist_masked", 2)])
def test_native_pretrain_canvas_layouts(layout, views):
    keys = tuple(f"observation.images.view{i}" for i in range(views))
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=None),
        InternW0DataConfig(
            native_pretrain=True,
            camera_keys=keys,
            video_concat=layout,
            require_text_embedding_cache=False,
            image_resize_antialias=False,
        ),
    )
    sample = {"action": torch.zeros(32, 80), "observation.state": torch.zeros(80)}
    sample.update({key: torch.full((11, 3, 8, 8), i / 4) for i, key in enumerate(keys)})
    output = transform(sample)
    video = output["video"]
    assert video.shape == (3, 9, 384, 256)
    if layout == "grid2x2":
        assert [video[0, 0, h, w].item() for h, w in ((0, 0), (0, 128), (192, 0), (192, 128))] == [-1, -0.5, 0, 0.5]
        assert output["video_spatial_valid_mask"].all()
    else:
        assert not output["video_spatial_valid_mask"][256:, :128].any()
        assert output["video_spatial_valid_mask"][256:, 128:].all()
        assert not video[..., 256:, :128].any()


REPO = Path(__file__).resolve().parents[3]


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


def _normalized_transform(stats=None, **kwargs):
    return InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32"),
        InternW0DataConfig(
            require_text_embedding_cache=False, use_image_transform=False, normalization_mode="min/max", **kwargs
        ),
        dataset_stats=stats,
    )


def _normalized_sample():
    return {
        "action": torch.ones(32, 7) * 20,
        "observation.states.joint_state": torch.arange(7, dtype=torch.float32),
        "observation.states.ee_state": torch.tensor([2.0, 3.0, 4.0, 0.0, 0.0, 0.0]),
        "observation.states.gripper_state": torch.tensor([0.2, 0.4]),
    }


def test_libero_fields_merge_after_conversion_and_preserve_rotation():
    transform = _normalized_transform(_field_stats(), require_libero_state_fields=True)
    output = transform(_normalized_sample())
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
    raw = _normalized_sample()
    reference = _normalized_transform(_field_stats(), require_libero_state_fields=True)(raw)
    ee, gripper = raw.pop("observation.states.ee_state"), raw.pop("observation.states.gripper_state")
    raw["observation.state"] = torch.cat((ee, gripper))
    actual = _normalized_transform(_field_stats(), require_libero_state_fields=True)(raw)
    torch.testing.assert_close(actual["proprio"], reference["proprio"], rtol=0, atol=0)
    assert torch.equal(actual["proprio_dim_is_pad"], reference["proprio_dim_is_pad"])


def test_libero_recipe_rejects_missing_joint_and_raw_8d_stats():
    raw = {"action": torch.zeros(32, 7), "observation.state": torch.zeros(8)}
    with pytest.raises(ValueError, match="missing.*joint"):
        _normalized_transform(_field_stats(), require_libero_state_fields=True)(raw)
    with pytest.raises(ValueError, match="semantic field stats"):
        _normalized_transform({"state": _stats(8)})(raw)


def test_canonical_80d_stats_keep_full_canonical_path():
    output = _normalized_transform({"action": {"default": _stats(80)}, "state": _stats(80)})(
        {"action": torch.zeros(32, 80), "observation.state": torch.zeros(80)}
    )
    assert output["action"].shape == (32, 80)
    assert not output["proprio_dim_is_pad"].any()


def test_norm_stats_file_is_used_for_each_semantic_field(tmp_path, monkeypatch):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(_field_stats()))
    expected = _normalized_transform(_field_stats())(_normalized_sample())
    monkeypatch.chdir(tmp_path)
    actual = _normalized_transform(norm_stats_path=path.name)(_normalized_sample())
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
    transform = _normalized_transform(norm_stats_path=str(path), require_libero_state_fields=True)
    assert set(transform.field_normalizers) == {"action.default", "state.joint", "state.ee", "state.gripper"}
    args = SimpleNamespace(dataset_path="/tmp/unused", streaming=False, lerobotdataset_version="v1.0")
    with pytest.raises(ValueError, match="Unsupported lerobotdataset_version"):
        build_internw0_delta_dataset(model_cfg, cfg, args)


def test_native_libero_preserves_state_window_and_absolute_padded_gripper(tmp_path):
    stats = _field_stats()
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    raw = _normalized_sample()
    for key, value in tuple(raw.items()):
        if key.startswith("observation.states."):
            raw[key] = value.unsqueeze(0).repeat(32, 1)
    raw["action_is_pad"] = torch.zeros(32, dtype=torch.bool)
    raw["action_is_pad"][-2:] = True
    actual = _normalized_transform(
        native_posttrain_recipe="libero",
        norm_stats_path=str(path),
        libero_augmentation=False,
        require_vlm_cache=False,
    )(raw)
    expected = _normalized_transform(stats)(_normalized_sample())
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
    raw = _normalized_sample()
    raw["action"] = torch.linspace(-2, 2, 224).reshape(32, 7)
    raw["observation.states.ee_state"] = torch.tensor([0.2, -0.1, 0.3, 0.2, -0.5, 0.7])
    actual = _normalized_transform(norm_stats_path=str(stats_path), require_libero_state_fields=True)(raw)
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
    from loongforge.embodied.data.datasets.internw0_delta.transforms.fields import (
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
        _normalized_transform(require_libero_state_fields=True)


def test_ebench_joint_ee_aperture_pose_and_delta_padding(tmp_path):
    def stats(width):
        return {
            "global_mean": [0.0] * width,
            "global_std": [1.0] * width,
            "global_min": [-1.0] * width,
            "global_max": [1.0] * width,
        }

    payload = {
        kind: {"joints": stats(12), "gripper": stats(2), "base": stats(3), "ee": stats(12 if kind == "action" else 18)}
        for kind in ("action", "state")
    }
    path = tmp_path / "norm_stats.json"
    path.write_text(json.dumps(payload))
    joint = np.arange(12, dtype=np.float32) / 10
    finger = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    base = np.array([0.2, 0.3, 0.4], dtype=np.float32)
    pose = np.tile(np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), 2)
    table = pd.DataFrame(
        {
            "action.joints": [joint],
            "state.joints": [joint],
            "action.gripper": [finger],
            "state.gripper": [finger],
            "action.base_delta": [base],
            "state.base": [base],
            "action.ee_pose_delta": [pose],
            "state.ee_pose": [pose],
        }
    )
    result = InternW0PosttrainFields("ebench_joint_ee", str(path))(table, 0, 2)
    assert result["action_is_pad"].tolist() == [False, True]
    torch.testing.assert_close(result["action"][:, 16], torch.tensor([0.3, 0.3]))
    torch.testing.assert_close(result["action"][:, 56], torch.tensor([0.7, 0.7]))
    torch.testing.assert_close(result["action"][0, 77:80], torch.from_numpy(base))
    assert result["action"][1, 77:80].count_nonzero() == 0
    assert result["action"][1, 7:13].count_nonzero() == 0
    assert torch.equal(result["proprio"][0, 10:16], torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    assert (~result["action_dim_is_pad"]).sum() == 29
    assert (~result["proprio_dim_is_pad"]).sum() == 35


def test_transform_scatter_libero_action_and_proprio_semantics() -> None:
    transform = InternW0KeyMappingTransform(
        model_cfg=InternW0DeltaConfig(dtype="float32"),
        data_cfg=InternW0DataConfig(
            require_text_embedding_cache=False,
            use_image_transform=False,
        ),
    )
    action = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
    state = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.2, 0.4]])
    sample = transform.apply(
        {
            "task": "pick up the object",
            "action": action,
            "action_is_pad": torch.tensor([False]),
            "observation.state": state,
            "observation.states.joint_state": torch.arange(7, dtype=torch.float32),
        }
    )

    assert torch.equal(sample["action"][0, 47:53], action[0, :6])
    assert torch.equal(sample["action"][0, 56:57], action[0, 6:7])
    assert not bool(sample["action_dim_is_pad"][47:53].any())
    assert not bool(sample["action_dim_is_pad"][56])
    assert bool(sample["action_dim_is_pad"][55])

    expected_rotation = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    assert torch.equal(sample["proprio"][47:50], state[0, :3])
    torch.testing.assert_close(sample["proprio"][50:56], expected_rotation)
    torch.testing.assert_close(sample["proprio"][56:57], torch.tensor([-0.1]))
    assert not bool(sample["proprio_dim_is_pad"][40:47].any())
    torch.testing.assert_close(sample["proprio"][40:47], torch.arange(7, dtype=torch.float32))
    assert not bool(sample["proprio_dim_is_pad"][47:57].any())


def test_bimanual_joint_and_gripper_fields_map_to_both_robot_arms():
    transform = InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=None),
        InternW0DataConfig(require_text_embedding_cache=False, normalization_mode="identity"),
    )
    row = torch.arange(14, dtype=torch.float32)
    output = transform({"action": row.repeat(32, 1), "observation.state": row})
    active = torch.tensor([0, 1, 2, 3, 4, 5, 16, 40, 41, 42, 43, 44, 45, 56])
    assert torch.equal(output["action"][0, active], row)
    assert torch.equal(output["proprio"][active], row)
    assert output["action_dim_is_pad"].sum() == 66
    assert output["proprio_dim_is_pad"].sum() == 66

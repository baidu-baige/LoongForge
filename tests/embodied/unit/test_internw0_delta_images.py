# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pixel-level resize and VLM camera metadata parity."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torchvision.transforms import Resize

from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
    InternW0DeltaPreprocessor,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    InternW0KeyMappingTransform,
)
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.embodied.model.arch.factory.internw0_delta.vlm import materialize_vlm_batch


@pytest.fixture(autouse=True)
def _threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _transform(*, vlm=False, augmentation=False):
    return InternW0KeyMappingTransform(
        InternW0DeltaConfig(dtype="float32", action_vlm_context_width=4 if vlm else None),
        InternW0DataConfig(
            require_text_embedding_cache=False,
            require_vlm_cache=False,
            libero_augmentation=augmentation,
        ),
        defer_vlm_online_encoding=vlm,
    )


def _sample(images):
    return dict(
        task="pick up object",
        action=torch.zeros(32, 80),
        **{
            "observation.state": torch.zeros(80),
            "observation.images.image": images,
            "observation.images.wrist_image": images.flip(-1),
        },
    )


def test_libero_training_augmentation_replays_and_preserves_padded_state():
    raw = torch.rand(11, 3, 32, 48, generator=torch.Generator().manual_seed(3))
    sample = _sample(raw)
    sample["observation.state"] = torch.zeros(7)
    transform = _transform(vlm=True, augmentation=True)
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
    sample = _sample(raw)
    actual = _transform()(sample)
    resize = Resize((192, 256))
    expected = torch.cat((resize(raw), resize(raw.flip(-1))), dim=-2) * 2 - 1
    torch.testing.assert_close(actual["memory_video_anchor"], expected[0], rtol=0, atol=0)
    torch.testing.assert_close(actual["memory_video_recent"], expected[1], rtol=0, atol=0)
    torch.testing.assert_close(actual["video"], expected[2:].permute(1, 0, 2, 3), rtol=0, atol=0)


def test_vlm_preserves_camera_names_raw_pixels_and_each_camera_current_padding():
    raw = torch.rand(11, 3, 192, 256, generator=torch.Generator().manual_seed(37))
    sample = _sample(raw)
    sample["observation.images.image_is_pad"] = torch.tensor([False, False, True] + [False] * 8)
    sample["observation.images.wrist_image_is_pad"] = torch.zeros(11, dtype=torch.bool)
    output = _transform(vlm=True)(sample)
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
    materialize_vlm_batch(sample, encoder=Encoder(), width=4, device=torch.device("cpu"), dtype=torch.float32)
    assert seen[0][0] == ["image|wrist_image"]
    assert seen[0][1].tolist() == [[[False, True]]]
    assert "vlm_miss_view_names" not in sample


def test_dark_uint8_rgb_keeps_its_byte_scale_in_video_and_vlm():
    raw = torch.ones(11, 3, 192, 256, dtype=torch.uint8)
    result = _transform(vlm=True)(_sample(raw))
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

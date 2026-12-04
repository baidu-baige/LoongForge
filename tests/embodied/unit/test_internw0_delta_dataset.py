# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from loongforge.embodied.data.datasets.internw0_delta.internw0_delta_dataset import (
    _InternW0EpisodeQuery,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_transform import (
    InternW0KeyMappingTransform,
)
from loongforge.embodied.model.arch.factory.internw0_delta.config import (
    InternW0DeltaConfig,
)


def test_episode_query_matches_community_boundary_semantics() -> None:
    query = _InternW0EpisodeQuery(
        window_frame_offsets=tuple(range(0, 33, 4)),
        recent_lag=32,
    )

    indices, padding = query.query_v2(None, 0, 0, 3)
    assert indices == [0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
    assert padding == [False, True, False, True, True, True, True, True, True, True, True]

    indices, padding = query.query_v2(None, 33, 33, 70)
    assert indices[:2] == [0, 1]
    assert indices[2:] == [33, 37, 41, 45, 49, 53, 57, 61, 65]
    assert padding == [False] * 11


def test_episode_query_uses_absolute_v3_episode_ranges() -> None:
    query = _InternW0EpisodeQuery(
        window_frame_offsets=tuple(range(0, 33, 4)),
        recent_lag=32,
    )

    class _Meta:
        episodes = [{"dataset_from_index": 100, "dataset_to_index": 103}]
        video_keys = ["observation.images.camera"]

    class _Dataset:
        meta = _Meta()

    indices, padding = query.query_v3(_Dataset(), 100, 0)
    assert indices["observation.images.camera"] == [100, 100, 100, 102, 102, 102, 102, 102, 102, 102, 102]
    assert padding["observation.images.camera_is_pad"] == [
        False,
        True,
        False,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    ]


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


def test_transform_packs_two_libero_cameras_into_vertical_canvas() -> None:
    transform = InternW0KeyMappingTransform(
        model_cfg=InternW0DeltaConfig(dtype="float32"),
        data_cfg=InternW0DataConfig(
            require_text_embedding_cache=False,
            use_image_transform=False,
        ),
    )
    sample = transform.apply(
        {
            "task": "pick up the object",
            "action": torch.zeros(32, 80),
            "action_is_pad": torch.zeros(32, dtype=torch.bool),
            "observation.state": torch.zeros(80),
            "observation.images.image": torch.zeros(11, 3, 192, 256),
            "observation.images.wrist_image": torch.ones(11, 3, 192, 256),
            "image_is_pad": torch.zeros(11, dtype=torch.bool),
        }
    )

    assert tuple(sample["video"].shape) == (3, 9, 384, 256)
    assert tuple(sample["memory_video_anchor"].shape) == (3, 384, 256)
    assert torch.equal(sample["video"][:, 0, :192], torch.full((3, 192, 256), -1.0))
    assert torch.equal(sample["video"][:, 0, 192:], torch.full((3, 192, 256), 1.0))
    assert tuple(sample["video_spatial_valid_mask"].shape) == (384, 256)


def test_online_vlm_encoder_receives_two_current_camera_views() -> None:
    encoder = _FakeVlmEncoder()
    transform = InternW0KeyMappingTransform(
        model_cfg=InternW0DeltaConfig(
            dtype="float32",
            action_vlm_context_width=2048,
        ),
        data_cfg=InternW0DataConfig(
            use_image_transform=False,
            require_text_embedding_cache=False,
            require_vlm_cache=False,
        ),
        vlm_online_encoder=encoder,
    )
    transform.apply(
        {
            "index": torch.tensor(0),
            "task": "pick up the object",
            "observation.images.image": torch.zeros(11, 3, 192, 256),
            "observation.images.wrist_image": torch.ones(11, 3, 192, 256),
            "observation.state": torch.zeros(80),
            "action": torch.zeros(32, 80),
            "action_is_pad": torch.zeros(32, dtype=torch.bool),
        }
    )

    assert tuple(encoder.frames.shape) == (1, 1, 2, 3, 192, 256)
    assert torch.equal(encoder.frames[0, 0, 0], torch.zeros(3, 192, 256))
    assert torch.equal(encoder.frames[0, 0, 1], torch.full((3, 192, 256), 255.0))


class _FakeVlmEncoder:
    def __init__(self) -> None:
        self.frames = None
        self.prompts = None

    def __call__(self, *, frames, prompts, view_valid_mask):
        self.frames = frames
        self.prompts = prompts
        assert tuple(view_valid_mask.shape[:2]) == (1, 1)
        return {
            "vlm_context": torch.ones(1, 2, 2048),
            "vlm_mask": torch.tensor([[True, False]]),
        }


def test_transform_uses_online_vlm_encoder_for_cache_miss() -> None:
    encoder = _FakeVlmEncoder()
    transform = InternW0KeyMappingTransform(
        model_cfg=InternW0DeltaConfig(
            dtype="float32",
            action_vlm_context_width=2048,
        ),
        data_cfg=InternW0DataConfig(
            use_image_transform=False,
            require_text_embedding_cache=False,
            require_vlm_cache=False,
        ),
        vlm_online_encoder=encoder,
    )
    sample = transform.apply(
        {
            "index": torch.tensor(0),
            "task": "pick up the object",
            "observation.images.camera": torch.zeros(11, 3, 384, 256),
            "observation.state": torch.zeros(80),
            "action": torch.zeros(32, 80),
            "action_is_pad": torch.zeros(32, dtype=torch.bool),
        }
    )

    assert tuple(encoder.frames.shape) == (1, 1, 1, 3, 384, 256)
    assert encoder.prompts == [sample["prompt"]]
    assert tuple(sample["vlm_context_cache"].shape) == (2, 2048)
    assert tuple(sample["vlm_mask_cache"].shape) == (2,)
    assert not bool(sample["vlm_cache_hit_mask"])
    assert torch.count_nonzero(sample["vlm_context_cache"][1]) == 0


def test_community_t5_cache_clears_padding_and_exposes_all_slots(tmp_path):
    import hashlib

    cfg = InternW0DeltaConfig(tokenizer_max_len=4)
    data_cfg = InternW0DataConfig(text_embedding_cache_dir=str(tmp_path), text_cache_attend_zero_padding=True)
    transform = InternW0KeyMappingTransform(cfg, data_cfg)
    text = transform._prompt({"task": "pick up the block"})
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    context = torch.ones(4, transform.text_width)
    torch.save({"context": context, "mask": torch.tensor([True, True, False, False])}, tmp_path / f"{digest}.pt")
    actual, mask = transform._text_cache(text)
    assert mask.tolist() == [True, True, True, True]
    assert torch.equal(actual[:2], context[:2]) and actual[2:].count_nonzero() == 0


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

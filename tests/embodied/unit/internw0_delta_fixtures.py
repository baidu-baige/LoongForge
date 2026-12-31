# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared InternW0 model and batch fixtures."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import torch

from loongforge.models.embodied.composable.diffusion.schedule import RectifiedFlow
from loongforge.models.embodied.composable.factory.families.video_stream_transfer import PROPRIO_PAYLOAD_KEY
from loongforge.models.embodied.composable.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.models.embodied.composable.spec.world import WorldModelSpec


@dataclass(frozen=True)
class Legacy:
    """The source-side modules, built and in eval mode.

    Attributes:
        mot: The joint driver holding both experts.
        video: The video expert, kept for ``pre_dit`` and its head.
        action: The action expert, kept for ``pre_dit`` and its head.
        proprio: The proprioception encoder, a sibling of ``mot`` on the
            source model rather than a part of it
            (``world_action_model.py:95-98``).
    """

    mot: Any
    video: Any
    action: Any
    proprio: Any

    def payload(self) -> dict[str, Any]:
        """Return the payload ``internw0_delta_to_arch`` consumes."""
        return {"mot": self.mot.state_dict(),
                PROPRIO_PAYLOAD_KEY: self.proprio.state_dict()}


def build_legacy(spec: WorldModelSpec) -> Legacy:
    """Build the source model to the shape ``spec`` describes.

    Every number is read off the spec, so the two sides cannot drift apart
    silently: one edit to ``tiny_spec`` moves both.

    Two flags carry the load. ``seperated_timestep=True`` is what makes the
    video timestep per token rather than per sample, and
    ``fuse_vae_embedding_in_latents`` has to be set both here and at the
    ``pre_dit`` call -- the constructor flag sizes the patch embedding, the
    call-time one is asserted (``wan_video_dit.py:826``).

    ``attention_backend="sdpa"`` with ``mot_checkpoint_mixed_attn=False`` and
    ``compile_mode="off"`` is what keeps the joint driver runnable on CPU: the
    flex backend compiles a block mask, and checkpointing needs grad.

    Args:
        spec: The provider spec both sides are built from.

    Returns:
        The source modules, in eval mode.
    """
    from wam.model.backbones.wan22 import wan_video_dit as _video_dit
    from wam.model.modules.experts import action_dit as _action_dit
    from wam.model.modules.mot import mixture_of_transformers as _mot
    from wam.model.modules.memory import proprio_encoder as _proprio

    geo = spec.geometry
    video_stream, action_stream = spec.streams
    text_width = spec.condition("text").width
    video = _video_dit.WanVideoDiT(
        hidden_dim=video_stream.residual_width,
        in_dim=geo.latent_channels,
        ffn_dim=video_stream.ffn_width,
        out_dim=geo.latent_channels,
        text_dim=text_width,
        freq_dim=video_stream.timestep_embed_width,
        eps=1e-6,
        patch_size=tuple(geo.patch_size),
        num_heads=video_stream.num_heads,
        attn_head_dim=video_stream.head_dim,
        num_layers=video_stream.num_layers,
        has_image_input=False,
        seperated_timestep=True,
        fuse_vae_embedding_in_latents=True).eval()
    video.configure_future_delta_queries(
        num_tokens=geo.tokens_per_frame,
        patch_dim=geo.latent_channels * math.prod(geo.patch_size),
        num_future_delta_frames=geo.patch_grid[0] - video_stream.token_timestep.clean_prefix)
    action = _action_dit.ActionDiT(
        hidden_dim=action_stream.residual_width,
        action_dim=geo.action_dim,
        ffn_dim=action_stream.ffn_width,
        text_dim=text_width,
        freq_dim=action_stream.timestep_embed_width,
        eps=1e-6,
        num_heads=action_stream.num_heads,
        attn_head_dim=action_stream.head_dim,
        num_layers=action_stream.num_layers).eval()
    mot = _mot.MoT({"video": video, "action": action},
                   mot_checkpoint_mixed_attn=False,
                   attention_backend="sdpa",
                   compile_mode="off").eval()
    proprio_spec = spec.condition("proprio")
    proprio = _proprio.ProprioContextEncoder(proprio_spec.source_width,
                                             proprio_spec.width).eval()
    return Legacy(mot=mot, video=video, action=action, proprio=proprio)


def _tiny_spec(*, steps=None, depth=21, action_horizon=3, action_vlm_context_width=None,
               head_dim=8, align_to=1, action_vlm_encoder=None, dtype="float32"):
    spec = InternW0DeltaConfig(
        dtype=dtype,
        geometry=dict(
            frame_height=64,
            frame_width=96,
            num_frames=9,
            num_views=1,
            latent_channels=2,
            align_to=align_to,
            action_horizon=action_horizon,
            action_video_freq_ratio=1,
            action_dim=3,
        ),
        streams=dict(
            video=dict(residual_width=16, num_heads=2, head_dim=head_dim, num_layers=depth, ffn_width=24),
            action=dict(residual_width=12, num_heads=2, head_dim=head_dim, num_layers=depth, ffn_width=20),
        ),
        action_vlm_context_width=action_vlm_context_width,
        action_vlm_encoder=action_vlm_encoder,
        attention_backend="dense",
    ).build_spec()
    # Shrink context projections, while preserving append-to-text compatibility.
    spec = replace(
        spec, conditions=tuple(replace(c, width=24) if c.name in ("text", "proprio") else c for c in spec.conditions)
    )
    if steps is not None:
        spec = replace(spec, diffusion=replace(spec.diffusion, schedule=RectifiedFlow(num_train_timesteps=steps)))
    return spec


def _action_batch(horizon=3):
    mask = torch.ones(6, horizon, 3, dtype=torch.bool)
    mask[0, 1, 1] = False
    mask[2, 1:] = False
    mask[5] = False
    time_pad = torch.zeros(6, horizon, dtype=torch.bool)
    time_pad[0, -1] = True
    time_pad[1, 0] = True
    dim_pad = torch.zeros(6, 3, dtype=torch.bool)
    dim_pad[0, -1] = True
    dim_pad[4, -1] = True
    return dict(
        action_mask=mask,
        action_is_pad=time_pad,
        action_dim_is_pad=dim_pad,
        action_dim_loss_weight=torch.tensor(
            [[1.0, 50.0, 0.5], [2.0, 0.3, 4.0], [2.0, 6.0, 10.0], [3.0, 9.0, 15.0], [2.0, 3.0, 4.0], [1.0, 1.0, 1.0]]
        ),
        action_loss_weight=torch.tensor([2.5, 1.0, 2.0, 3.0, 0.5, 1.0]),
        action_loss_weighted_valid_cells=torch.tensor([False, False, True, True, True, True]),
        # The third family is globally empty; the last member of family 1 is empty.
        action_loss_weighted_valid_cells_pool=torch.tensor(
            [
                [False, False, False],
                [False, False, False],
                [True, False, False],
                [True, False, False],
                [False, True, False],
                [False, True, False],
            ]
        ),
    )


def _batch(core, dtype, *, masked=True):
    geo = core.spec.geometry
    generator = torch.Generator().manual_seed(712)
    batch = {
        "video": torch.randn(6, geo.latent_channels, *geo.latent_grid, generator=generator).to(dtype),
        "action": torch.randn(6, geo.action_horizon, geo.action_dim, generator=generator).to(dtype),
    }
    if not masked:
        return batch
    batch.update(_action_batch(geo.action_horizon))
    spatial, _, _ = _expected_masks()
    pixel = spatial.repeat_interleave(geo.vae_spatial_stride, 1).repeat_interleave(geo.vae_spatial_stride, 2)
    # One bad source pixel invalidates a latent cell and its entire DiT patch.
    pixel[1, : geo.vae_spatial_stride, : geo.vae_spatial_stride] = True
    pixel[1, 0, 0] = False
    batch["video_spatial_valid_mask"] = pixel
    padded = torch.zeros(6, 9, dtype=torch.bool)
    padded[0, 1:5] = True
    padded[1, 1:4] = True  # Partially padded groups still count.
    padded[3, 5:] = True
    padded[5] = True
    batch["image_is_pad"] = padded
    return batch


def _expected_masks():
    """Literal canvas/temporal expectations, independent of pooling code."""
    spatial = torch.ones(6, 4, 6, dtype=torch.bool)
    spatial[0, :, -2:] = False
    spatial[1, 0, 0] = False
    spatial[2] = False
    spatial[4, :, :2] = False
    tokens = torch.tensor(
        [
            [True, True, False, True, True, False],
            [False, True, True, True, True, True],
            [False, False, False, False, False, False],
            [True, True, True, True, True, True],
            [False, True, True, False, True, True],
            [True, True, True, True, True, True],
        ]
    )
    future = torch.tensor([[False, True], [True, True], [True, True], [True, False], [True, True], [False, False]])
    return spatial, tokens, future

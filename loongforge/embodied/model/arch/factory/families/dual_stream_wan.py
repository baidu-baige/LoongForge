# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``dual_stream_wan`` family shell: pixels in, joint attention, Wan towers.

Three models sit in this family (``vpp2``, ``fastwam``, ``internw0_delta``),
and everything they share above the spec layer is here:

* the engine, ``JointAttentionEngine``, because equal-depth streams attending
  jointly per layer *is* this family's topology;
* the batch path, which VAE-encodes pixel video into the latents the video
  stream reads and materialises the three conditions that depend on the
  model's own geometry;
* the two frozen Wan towers, built from the ``source_encoder`` the spec
  declares next to the key each one feeds.

The weight path lives on this family's config rather than on
``ArchModelConfig``: "where do the frozen towers come from" is only a question
for a family that has frozen towers, and a shared field would have to be
filled in by families that have none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn

from ...builder import WorldModel
from ...spec.core import build
from ...spec.world import WorldModelSpec
from ...streams.conditions import ConditionSpec, InjectionKind
from ...streams.engine import JointAttentionEngine
from ..base import ArchModelBase, ArchModelConfig

__all__ = ["DualStreamWanBase", "DualStreamWanConfig"]


@dataclass(frozen=True)
class DualStreamWanConfig(ArchModelConfig):
    """Shared ``model:`` section for the ``dual_stream_wan`` family.

    Attributes:
        model_id: Repo or directory holding the VAE and CLIP image encoder.
            The streams are built from the spec, so this is the *tower* stack
            only; fine-tuned DiT weights arrive via ``--pretrained-checkpoint``.
        compile_vae_encode: Wrap the VAE encode call in ``torch.compile``.
    """

    model_id: str = "Wan-AI/Wan2.1-I2V-14B-480P"
    compile_vae_encode: bool = False


class DualStreamWanBase(ArchModelBase):
    """Shell for the dual-stream Wan family.

    Attributes:
        vae: Frozen video VAE turning pixel frames into latents.
        image_encoder: Frozen CLIP encoder feeding the ``clip_image`` slot.
            ``None`` when the spec declares no such condition.
    """

    engine_cls: Optional[type] = JointAttentionEngine
    config_cls: type = DualStreamWanConfig
    tower_dtypes: Optional[Dict[str, torch.dtype]] = None
    """Per-tower dtype to pin, or ``None`` to let the model-wide cast decide.

    A tower whose dtype is pinned is excluded from that cast rather than cast
    and cast back: rounding FP32 VAE weights through BF16 and widening them
    again is lossy, and the loss is invisible because the dtype afterwards
    looks right. Pinned towers are also frozen and kept in ``eval``.
    """

    passthrough_keys: Tuple[str, ...] = ()
    """Boolean batch keys ``encode_batch`` forwards to the core as-is.

    Padding and validity masks are produced by the data pipeline and consumed
    by a model's loss or condition hooks, so they travel through the batch
    rather than being derived twice. They are cast to ``bool`` and to the
    latents' device, and a key the sample does not carry is simply absent.
    """

    def __init__(self, config: DualStreamWanConfig, core: WorldModel, *,
                 vae: nn.Module, image_encoder: Optional[nn.Module]) -> None:
        """Wire a built core and its frozen towers into one module.

        Args:
            config: Typed config instance for this model.
            core: Assembled ``WorldModel``.
            vae: Frozen video VAE.
            image_encoder: Frozen CLIP encoder, or ``None``.
        """
        super().__init__(config, core)
        self.vae = vae
        self.image_encoder = image_encoder
        for tower_name, tower_dtype in (self.tower_dtypes or {}).items():
            tower = getattr(self, tower_name, None)
            if tower is not None:
                tower.to(dtype=tower_dtype).requires_grad_(False).eval()

    def _apply(self, fn, recurse=True):
        """Cast the core, moving pinned towers without changing their dtype."""
        if self.tower_dtypes is None:
            return super()._apply(fn, recurse=recurse)
        pinned_towers = {
            tower_name: self._modules.pop(tower_name)
            for tower_name in self.tower_dtypes if tower_name in self._modules
        }
        try:
            super()._apply(fn, recurse=recurse)
            self._dtype = next(self.core.parameters()).dtype
            for tower_name, tower in pinned_towers.items():
                if tower is None:
                    continue
                tower_dtype = self.tower_dtypes[tower_name]

                def move(tensor, dtype=tower_dtype):
                    target_device = fn(tensor.new_empty(0)).device
                    return tensor.to(device=target_device, dtype=(
                        dtype if tensor.is_floating_point() else tensor.dtype))

                tower._apply(move, recurse=recurse)
        finally:
            self._modules.update(pinned_towers)
        return self

    def train(self, mode: bool = True) -> "DualStreamWanBase":
        """Keep pinned towers in ``eval`` through the trainer's ``train()``."""
        super().train(mode)
        for tower_name in self.tower_dtypes or {}:
            tower = getattr(self, tower_name, None)
            if tower is not None:
                tower.eval()
        return self

    @classmethod
    def build_towers(cls, cfg: Any, spec: WorldModelSpec) -> Dict[str, Any]:
        """Build the two frozen Wan towers the spec declares.

        Which towers exist is read off the spec rather than decided here: the
        video stream's ``source_encoder`` is the VAE and ``clip_image``'s is
        the CLIP encoder, and a model without the CLIP condition gets ``None``
        without this method knowing which model that is.

        Args:
            cfg: The typed config; ``model_id`` is the weight root.
            spec: The validated spec.

        Returns:
            ``{"vae": ..., "image_encoder": ...}``.

        Raises:
            ValueError: The video stream declares no ``source_encoder``, which
                would leave the family with no way to reach latents.
        """
        video_stream = next(
            (s for s in spec.streams if s.name == "video"), None)
        if video_stream is None or video_stream.source_encoder is None:
            raise ValueError(
                f"model {spec.model_type!r} is in the dual_stream_wan family "
                "but its 'video' stream declares no source_encoder; the "
                "family reads pixels and cannot reach latents without one")
        clip_cond = next((c for c in spec.conditions
                          if c.name == "clip_image" and c.enabled), None)
        return {
            "vae": build(
                video_stream.source_encoder, spec=spec, path=cfg.model_id),
            "image_encoder": (
                None if clip_cond is None or clip_cond.source_encoder is None
                else build(clip_cond.source_encoder, path=cfg.model_id)),
        }

    def forward(self, batch: Any, iteration: Optional[int] = None
                ) -> Tuple[Tensor, Dict[str, Any]]:
        """Run one training step. Interface I4: ``(loss, metrics)``.

        Args:
            batch: Either a ``FastWAMPreparedBatch`` or a plain dict with the
                same keys (``video``, ``action``, ``context``, ``proprio``).
            iteration: Optimizer steps completed before this one, from the
                trainer; it becomes the core's ``global_step``
                (``ArchModelBase._sample_at_step``).

        Returns:
            The weighted total loss and the per-term metrics dict.

        Raises:
            ValueError: The sample already carries a different
                ``global_step``.
        """
        return self.core(self.encode_batch(self._sample_at_step(batch, iteration)))

    def encode_batch(self, sample: Mapping[str, Any]) -> Dict[str, Any]:
        """Map a pixel-space sample onto the keys the spec declares.

        Three kinds of keys come out: one raw tensor per stream, named by
        ``StreamSpec.batch_key``; one per enabled ``ConditionSpec``, named by
        its ``source_key``; and the masks the spec declares, passed through
        as bool when the sample has them (see ``ArchModelBase._mask_keys``).
        All three lists are read off the spec, so adding a condition to a
        provider does not require editing this method unless the new
        condition needs an encoder that does not exist yet.

        Args:
            sample: Collated batch in pixel space. ``video`` is
                ``[B, 3, T, H, W]`` in ``[-1, 1]``; ``action`` is ``[B, T, D]``.

        Returns:
            The batch ``WorldModel.forward`` consumes.

        Raises:
            KeyError: The sample lacks a key some stream or condition needs.
            ValueError: A stream tensor disagrees with the spec's geometry.
        """
        video = self._require(sample, "video").to(dtype=self._dtype)
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] <= 0:
            raise ValueError("video must be [B,3,T,H,W] with at least one frame")
        video_latents = self.encode_video(video)
        return self._populate_batch(sample, video, video_latents)

    def _populate_batch(self, sample: Mapping[str, Any], video: Tensor,
                        video_latents: Tensor) -> Dict[str, Any]:
        """Fill the encoded batch from ``sample``, ``video`` and latents."""
        geometry = self.spec.geometry
        encoded_batch: Dict[str, Any] = {}
        if "global_step" in sample:
            encoded_batch["global_step"] = int(sample["global_step"])
        for stream_spec in self.spec.streams:
            if stream_spec.name == "video":
                encoded_batch[stream_spec.batch_key] = video_latents
                continue
            stream_tensor = self._require(sample, stream_spec.name).to(
                device=video_latents.device, dtype=self._dtype)
            if stream_spec.name == "action" and stream_tensor.shape != (
                    video.shape[0], geometry.action_horizon,
                    geometry.action_dim):
                raise ValueError(
                    "action must match geometry [B,action_horizon,action_dim]")
            encoded_batch[stream_spec.batch_key] = stream_tensor
        for cond_spec in self.spec.conditions:
            if not cond_spec.enabled:
                continue
            encoded_batch[cond_spec.source_key] = self._condition_value(
                cond_spec, sample, video, video_latents)
        for mask_key in self._mask_keys():
            mask = sample.get(mask_key)
            if mask is not None:
                encoded_batch[mask_key] = mask.to(
                    device=video_latents.device, dtype=torch.bool,
                    non_blocking=True)
        for target_key in self._target_keys():
            target = sample.get(target_key)
            if target is not None:
                target_dtype = (
                    self._dtype if target.is_floating_point() else target.dtype)
                encoded_batch[target_key] = target.to(
                    device=video_latents.device, dtype=target_dtype,
                    non_blocking=True)
        for key in self.passthrough_keys:
            if key not in encoded_batch:
                flag = sample.get(key)
                if flag is not None:
                    encoded_batch[key] = flag.to(
                        device=video_latents.device, dtype=torch.bool)
        return encoded_batch

    @torch.no_grad()
    def _encode_pixels(self, video: Tensor) -> Tensor:
        """VAE-encode pixel frames, checking the grid against the geometry.

        The VAE's own dtype wins over the model dtype when it is pinned: an
        FP32 VAE fed BF16 pixels silently computes in BF16.
        """
        geometry = self.spec.geometry
        if (video.shape[2] - 1) % geometry.vae_temporal_stride:
            raise ValueError("pixel transitions must divide by VAE temporal stride")
        vae_dtype = (self.tower_dtypes or {}).get("vae")
        vae_input = (video if vae_dtype is None
                     else video.to(dtype=self._dtype).to(dtype=vae_dtype))
        video_latents = self.vae.encode(vae_input, tiled=False).to(
            dtype=self._dtype)
        expected_grid = (
            (video.shape[2] - 1) // geometry.vae_temporal_stride + 1,
            *geometry.latent_grid[1:],
        )
        if (video_latents.shape[1] != geometry.latent_channels
                or tuple(video_latents.shape[2:]) != expected_grid):
            raise ValueError(
                f"VAE produced a {tuple(video_latents.shape[1:])} latent block "
                f"while the geometry says "
                f"{(geometry.latent_channels, *expected_grid)}. Check "
                "num_frames / frame_height / frame_width / num_views against "
                "the dataset, not the VAE")
        return video_latents

    @torch.no_grad()
    def encode_video(self, video: Tensor) -> Tensor:
        """VAE-encode a full-length pixel video into the stream's latents.

        Reuses the pixel encoder's dtype and shape checks, then requires the
        full latent grid declared by the geometry.

        Args:
            video: ``[B, 3, T, H, W]`` in ``[-1, 1]``.

        Returns:
            ``[B, latent_channels, f, h, w]`` matching ``geometry.latent_grid``.
        """
        video_latents = self._encode_pixels(video)
        expected_grid = self.spec.geometry.latent_grid
        if tuple(video_latents.shape[2:]) != expected_grid:
            raise ValueError(
                f"VAE produced a {tuple(video_latents.shape[2:])} latent grid "
                f"while geometry says {expected_grid}. Check num_frames / "
                "frame_height / frame_width / num_views against the dataset, "
                "not the VAE")
        return video_latents

    def _condition_value(self, cond_spec: ConditionSpec,
                         sample: Mapping[str, Any], video: Tensor,
                         video_latents: Tensor) -> Tensor:
        """Materialise the raw input of one condition slot.

        Three conditions are produced here instead of by the data pipeline,
        each because it depends on the model's own geometry: the CLIP feature
        (the tower is a model weight), the i2v channel-concat block (its
        channel count is ``4 + latent_channels``) and the proprioception vector
        (sliced to the single step the token encoder expects). Everything else
        is taken from the sample as-is.

        Args:
            cond_spec: The ``ConditionSpec`` being materialised.
            sample: Collated batch in pixel space.
            video: Pixel video, already cast to the model dtype.
            video_latents: Clean video latents from :meth:`encode_video`.

        Returns:
            A tensor shaped as the condition's consumer expects.

        Raises:
            KeyError: A pass-through condition has no value in the sample.
        """
        if cond_spec.name == "clip_image":
            clip_features = sample.get("clip_fea")
            if clip_features is None:
                clip_features = self.encode_first_frame(video)
            return clip_features.to(
                device=video_latents.device, dtype=self._dtype)
        if cond_spec.kind is InjectionKind.CHANNEL_CONCAT:
            return self._i2v_channels(cond_spec, video_latents)
        raw_cond = self._require(sample, cond_spec.source_key).to(
            device=video_latents.device, dtype=self._dtype)
        if cond_spec.encoder is not None and raw_cond.ndim == 3:
            # The token encoder takes ``[B, source_width]``; the collator
            # repeats proprioception over the action horizon, so take the step
            # the official implementation takes — the first one.
            raw_cond = raw_cond[:, 0, :]
        return raw_cond

    @torch.no_grad()
    def encode_first_frame(self, video: Tensor) -> Tensor:
        """CLIP-encode the first pixel frame into the ``clip_image`` slot.

        The encoder iterates its argument and interpolates each element, so it
        has to be handed ``[B, 1, 3, H, W]`` — one ``[1, 3, H, W]`` image per
        sample — and not a ``[B, 3, T, H, W]`` video.

        A pinned CLIP dtype is also the dtype its input is fed in. Model-specific
        encoder contracts are applied by subclasses through ``bind_image_encoder``.

        Args:
            video: ``[B, 3, T, H, W]`` in ``[-1, 1]``.

        Returns:
            ``[B, 257, 1280]`` CLIP patch features.

        Raises:
            RuntimeError: The spec declares ``clip_image`` but no encoder was
                built, which can only happen through direct construction.
        """
        if self.image_encoder is None:
            raise RuntimeError(
                "the spec declares a 'clip_image' condition but this instance "
                "was built without an image encoder")
        encoder_dtype = (self.tower_dtypes or {}).get("image_encoder")
        first_frame = video[:, :, :1].transpose(1, 2).to(dtype=self._dtype)
        if encoder_dtype is None:
            return self.image_encoder.encode_image(first_frame).to(
                dtype=self._dtype)
        bound_encoder = self.bind_image_encoder(self.image_encoder)
        return bound_encoder.encode_image(
            first_frame.to(dtype=encoder_dtype)).to(dtype=self._dtype)

    def bind_image_encoder(self, encoder):
        """Return the image encoder with any model-specific contract applied."""
        return encoder

    def _i2v_channels(self, cond_spec: ConditionSpec,
                      video_latents: Tensor) -> Tensor:
        """Build the image-to-video channel-concat block.

        Layout, matching the upstream Wan i2v input: four mask channels that
        are 1 on the conditioned leading latent frames and 0 elsewhere,
        followed by ``latent_channels`` channels holding the clean latents of
        those same frames and zeros after them. The mask is *generated* from
        the frame count rather than carried in the batch, which is why this is
        one condition of width ``4 + latent_channels`` and not two.

        Args:
            cond_spec: The channel-concat ``ConditionSpec``; its ``width`` is
                the authority on the total channel count.
            video_latents: Clean video latents ``[B, C, f, h, w]``.

        Returns:
            ``[B, cond_spec.width, f, h, w]``.

        Raises:
            ValueError: ``cond_spec.width`` is not ``4 + latent_channels``, or
                more frames are conditioned than exist.
        """
        latent_channels = video_latents.shape[1]
        if cond_spec.width != 4 + latent_channels:
            raise ValueError(
                f"condition {cond_spec.name!r} declares width="
                f"{cond_spec.width}, but the i2v block is 4 mask channels + "
                f"{latent_channels} latent channels = {4 + latent_channels}")
        cond_frames = getattr(self.config, "condition_frames", None) or 1
        if cond_frames > video_latents.shape[2]:
            raise ValueError(
                f"condition_frames={cond_frames} exceeds the "
                f"{video_latents.shape[2]} latent frames the geometry produces")
        cond_mask = video_latents.new_zeros(
            (video_latents.shape[0], 4, *video_latents.shape[2:]))
        cond_mask[:, :, :cond_frames] = 1.0
        clean_latents = torch.zeros_like(video_latents)
        clean_latents[:, :, :cond_frames] = video_latents[:, :, :cond_frames]
        return torch.cat([cond_mask, clean_latents], dim=1)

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
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor

from ...streams.conditions import ConditionSpec
from ...streams.engine import JointAttentionEngine
from ..base import ArchModelBase, ArchModelConfig, TowerSource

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

    config_cls: type = DualStreamWanConfig
    core_options = {"engine_cls": JointAttentionEngine}
    tower_sources = {
        "vae": TowerSource(stream="video"),
        "image_encoder": TowerSource(condition="clip_image", required=False),
    }

    condition_clips: Optional[Callable[..., Dict[str, Any]]] = None
    """Pixel selection for each tower-encoded condition, or ``None``.

    ``fn(model, sample, video) -> {source_key: pixels}``. A value may be one
    ``[B, 3, T, H, W]`` clip or a sequence of clips; each clip goes through the
    condition's ``source_encoder`` tower separately and the results are joined
    along the frame axis. ``None`` means every tower condition reads the first
    pixel frame (``_default_condition_clips``).
    """

    target_latents: Optional[Callable[..., Tensor]] = None
    """The video stream's latents, or ``None`` to VAE-encode the full video.

    ``fn(model, sample, video) -> [B, C, f, h, w]``.
    """

    allow_latent_video: bool = False
    """Allow ``target_latents`` to consume pre-encoded latent caches without raw ``video``."""

    prepare_sample: Optional[Callable[..., Mapping[str, Any]]] = None
    """Optional pre-encoding sample hook ``fn(model, sample, device) -> sample``."""

    condition_transform: Optional[Callable[..., Tensor]] = None
    """Optional non-tower condition hook ``fn(model, cond_spec, value, sample, device) -> Tensor``."""

    passthrough_keys: Tuple[str, ...] = ()
    """Boolean batch keys ``encode_batch`` forwards to the core as-is.

    Padding and validity masks are produced by the data pipeline and consumed
    by a model's loss or condition hooks, so they travel through the batch
    rather than being derived twice. They are cast to ``bool`` and to the
    latents' device, and a key the sample does not carry is simply absent.
    """

    float_passthrough_keys: Tuple[str, ...] = ()
    """Float32 batch keys ``encode_batch`` forwards to the core as-is."""

    metadata_passthrough_keys: Tuple[str, ...] = ()
    """Non-tensor scalar or metadata batch keys ``encode_batch`` forwards as-is."""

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
        total, metrics = self.core(
            self.encode_batch(self._sample_at_step(batch, iteration)))
        return total, self._publish_metrics(total, metrics)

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
            The batch the core's forward consumes.

        Raises:
            KeyError: The sample lacks a key some stream or condition needs.
            ValueError: A stream tensor disagrees with the spec's geometry.
        """
        geometry = self.spec.geometry
        device = next(self.core.parameters()).device
        if self.prepare_sample is not None:
            sample = self.prepare_sample(sample, device)
        if self.allow_latent_video:
            if self.target_latents is None:
                raise RuntimeError(
                    f"{type(self).__name__} sets allow_latent_video=True without target_latents")
            raw_video = sample.get("video")
            video = None if raw_video is None else raw_video.to(device=device, dtype=self._dtype)
            video_latents = self.target_latents(sample, video)
        else:
            video = self._require(sample, "video").to(dtype=self._dtype)
            if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] <= 0:
                raise ValueError("video must be [B,3,T,H,W] with at least one frame")
            video_latents = (self.encode_video(video) if self.target_latents is None
                             else self.target_latents(sample, video))
        clips = (self._default_condition_clips(sample, video)
                 if self.condition_clips is None
                 else self.condition_clips(sample, video))
        batch_size = video_latents.shape[0]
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
                    batch_size, geometry.action_horizon,
                    geometry.action_dim):
                raise ValueError(
                    "action must match geometry [B,action_horizon,action_dim]")
            encoded_batch[stream_spec.batch_key] = stream_tensor
        for cond_spec in self.spec.conditions:
            if not cond_spec.enabled or cond_spec.source_key in encoded_batch:
                continue
            encoded_batch[cond_spec.source_key] = self._condition_value(
                cond_spec, sample, clips, video_latents)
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
        for key in self.float_passthrough_keys:
            if key not in encoded_batch:
                value = sample.get(key)
                if value is not None:
                    encoded_batch[key] = value.to(
                        device=video_latents.device, dtype=torch.float32)
        for key in self.metadata_passthrough_keys:
            if key not in encoded_batch and key in sample and sample[key] is not None:
                encoded_batch[key] = sample[key]
        self._run_batch_checks(encoded_batch)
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

    def _is_lazy_condition(self, name: str) -> bool:
        """Whether ``name`` is backed by a lazy ``TowerSource`` materialized in ``prepare_sample``."""
        return any(source.lazy and source.condition == name for source in self.tower_sources.values())

    def _default_condition_clips(self, sample: Mapping[str, Any],
                                 video: Optional[Tensor]) -> Dict[str, Tensor]:
        """Every eager tower-encoded condition reads the first pixel frame."""
        del sample
        if video is None:
            return {}
        return {cond.source_key: video[:, :, :1]
                for cond in self.spec.conditions
                if cond.enabled and cond.source_encoder is not None
                and not self._is_lazy_condition(cond.name)}

    def _condition_value(self, cond_spec: ConditionSpec,
                         sample: Mapping[str, Any],
                         clips: Mapping[str, Any],
                         video_latents: Tensor) -> Tensor:
        """Materialise the raw input of one condition slot.

        A condition that declares an eager ``source_encoder`` is produced here by
        that frozen tower from the pixels ``condition_clips`` selected for its
        key; anything its trainable ``encoder`` does afterwards runs in core
        step 2. A lazy tower condition (already materialized in
        ``prepare_sample``) or a ``clip_fea`` the sample already carries skips
        the eager tower. Everything else passes through from the sample, with
        the proprioception vector sliced to the step the token encoder expects.

        Args:
            cond_spec: The ``ConditionSpec`` being materialised.
            sample: Collated batch in pixel space.
            clips: ``source_key`` to the pixels selected for its tower.
            video_latents: The video stream's latents (device reference).

        Returns:
            A tensor shaped as the condition's consumer expects.

        Raises:
            KeyError: A pass-through condition has no value in the sample, or
                no pixels were selected for a tower condition.
        """
        device = video_latents.device
        if (cond_spec.source_encoder is None
                or self._is_lazy_condition(cond_spec.name)
                or (cond_spec.name == "clip_image"
                    and sample.get(cond_spec.source_key) is not None)):
            raw_cond = self._require(sample, cond_spec.source_key).to(
                device=device, dtype=self._dtype)
            if self.condition_transform is not None:
                return self.condition_transform(cond_spec, raw_cond, sample, device)
            if cond_spec.encoder is not None and raw_cond.ndim == 3:
                # The token encoder takes ``[B, source_width]``; the collator
                # repeats proprioception over the action horizon, so take the
                # step the official implementation takes -- the first one.
                raw_cond = raw_cond[:, 0, :]
            return raw_cond
        if cond_spec.source_key not in clips:
            raise KeyError(
                f"condition {cond_spec.name!r} declares a source_encoder but "
                f"condition_clips selected no pixels for "
                f"{cond_spec.source_key!r}; selected: {sorted(clips)}")
        selected = clips[cond_spec.source_key]
        parts = [selected] if isinstance(selected, Tensor) else list(selected)
        encode = (self.encode_first_frame if cond_spec.name == "clip_image"
                  else self._encode_pixels)
        value = torch.cat([encode(part) for part in parts], dim=2) \
            if len(parts) > 1 else encode(parts[0])
        return value.to(device=device, dtype=self._dtype)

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

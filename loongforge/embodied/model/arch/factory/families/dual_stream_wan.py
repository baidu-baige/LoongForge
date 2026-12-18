# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``dual_stream_wan`` family shell: Wan video latents, a configurable engine, Wan towers.

Four models sit in this family (``vpp2``, ``fastwam``, ``internw0_delta``,
``arch_lingbot_va``), and everything they share above the spec layer is here:

* the engine binding. ``engine_cls`` defaults to ``JointAttentionEngine``
  (equal-depth streams attending jointly per layer); a model whose streams
  share one trunk sets ``SharedTrunkEngine``. It is a class attribute rather
  than a config field, because the engine is topology;
* the batch path, which VAE-encodes pixel video into the latents the video
  stream reads, or takes cached latents through ``target_latents``, and
  materialises the conditions that depend on the model's own geometry;
* the frozen Wan towers, built from the ``source_encoder`` the spec declares
  next to the key each one feeds. A model reading cached latents builds none.

The weight path lives on this family's config rather than on
``ArchModelConfig``: "where do the frozen towers come from" is only a question
for a family that has frozen towers, and a shared field would have to be
filled in by families that have none.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn

from ...spec.world import WorldModelSpec
from ...streams.conditions import ConditionSpec
from ...streams.engine import JointAttentionEngine
from ..base import ArchCore, ArchModelBase, ArchModelConfig, TowerSource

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
        vae: Frozen video VAE turning pixel frames into latents. ``None`` when
            the video stream reads cached latents.
        image_encoder: Frozen CLIP encoder feeding the ``clip_image`` slot.
            ``None`` when the spec declares no such condition.
    """

    config_cls: type = DualStreamWanConfig
    engine_cls: type = JointAttentionEngine
    """The ``StreamEngine`` the core runs on; a model package overrides it."""
    engine_options: Mapping[str, Any] = {}
    """Constructor options for ``engine_cls``, merged under ``core_options``'s own."""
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
    """Boolean masks needed by shell checks when the spec does not already forward them."""

    preserve_input_dtype: Tuple[str, ...] = ()
    """Non-video streams whose batch tensor keeps its incoming floating dtype.

    The default casts every stream input to the model dtype. A listed stream is
    noised in its own dtype, and its entry casts to the weight dtype, which is
    where a reference implementation that noises FP32 actions casts as well.
    """

    @classmethod
    def core_options_for(cls, config: Optional[ArchModelConfig]) -> Dict[str, Any]:
        """Bind ``engine_cls`` and merge ``engine_options`` into the core options."""
        options = super().core_options_for(config)
        options.setdefault("engine_cls", cls.engine_cls)
        engine = {**cls.engine_options, **dict(options.get("engine_options", {}))}
        if engine:
            options["engine_options"] = engine
        return options

    @classmethod
    def _tower_sources_for(cls, spec: WorldModelSpec) -> Mapping[str, TowerSource]:
        if spec.geometry.prefix_latent_frames and cls.target_latents is None:
            raise ValueError("A video stream with a latent prefix requires target_latents")
        sources = dict(cls.tower_sources)
        if cls.allow_latent_video and spec.stream("video").source_encoder is None:
            sources["vae"] = replace(sources["vae"], required=False)
        for cond in spec.conditions:
            if not cond.enabled or not cond.preprocess_source:
                continue
            if cls.prepare_sample is None:
                raise ValueError(f"Condition {cond.name!r} requires a prepare_sample hook")
            if cond.name in sources or any(source.condition == cond.name for source in sources.values()):
                raise ValueError(f"Condition {cond.name!r} conflicts with a family tower")
            sources[cond.name] = TowerSource(
                condition=cond.name, required=cond.source_encoder is not None, path_field=None, rank_local=True)
        return sources

    def __init__(self, config: DualStreamWanConfig, core: ArchCore | None = None,
                 **towers: nn.Module | None) -> None:
        if not isinstance(self.passthrough_keys, tuple):
            raise TypeError("passthrough_keys must be a tuple of bool mask names. Declare typed inputs on the hook.")
        super().__init__(config, core, **towers)
        # Bind names only. Registering a shared module twice would duplicate
        # its checkpoint keys. Rank-local encoders run in prepare_sample.
        self._pixel_towers: dict[str, str] = {}
        for cond in self.spec.conditions:
            if not cond.enabled:
                continue
            if cond.source_encoder_stream is not None:
                if cond.source_encoder_stream != self.tower_sources["vae"].stream:
                    raise ValueError(f"Condition {cond.name!r} must share the Wan video stream's VAE")
                self._pixel_towers[cond.name] = "vae"
            elif cond.source_encoder is not None:
                matches = [name for name, source in self.tower_sources.items() if source.condition == cond.name]
                if len(matches) != 1:
                    raise ValueError(f"Condition {cond.name!r} requires exactly one TowerSource, got {matches}")
                name = matches[0]
                if self.tower_sources[name].rank_local:
                    continue
                if name != "image_encoder":
                    raise ValueError(f"Unsupported Wan condition tower {name!r} for {cond.name!r}")
                self._pixel_towers[cond.name] = name
        if config.compile_vae_encode and self.vae is not None:
            self.vae.compile()
        if self.vae is None and self.spec.stream("video").source_encoder is None:
            self.register_load_state_dict_pre_hook(self._omit_unused_vae)

    @staticmethod
    def _omit_unused_vae(module: nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
        """Accept older full-shell checkpoints when inputs are exclusively pre-encoded."""
        for key in tuple(state_dict):
            if key.startswith(prefix + "vae.model."):
                del state_dict[key]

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

        The spec identifies the encoded streams and conditions, extra batch
        inputs with fixed dtype policies, and explicit loss targets.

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
        # Pixel-only shells follow the input video and can use a parameterless core.
        device = (next(self.core.parameters()).device
                  if self.prepare_sample is not None or self.allow_latent_video else None)
        if self.prepare_sample is not None:
            sample = self.prepare_sample(sample, device)
        if self.allow_latent_video:
            if self.target_latents is None:
                raise RuntimeError(
                    f"{type(self).__name__} sets allow_latent_video=True without target_latents")
            raw_video = sample.get("video") if self.vae is not None else None
            video = None if raw_video is None else raw_video.to(device=device, dtype=self._dtype)
            video_latents = self.target_latents(sample, video)
        else:
            video = self._require(sample, "video").to(dtype=self._dtype)
            if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] <= 0:
                raise ValueError("video must be [B,3,T,H,W] with at least one frame")
            video_latents = (self.encode_video(video) if self.target_latents is None
                             else self.target_latents(sample, video))
        clips = (self._default_condition_clips(video)
                 if self.condition_clips is None
                 else self.condition_clips(sample, video))
        batch_size = video_latents.shape[0]
        if geometry.dynamic_frames:
            geometry = geometry.with_latent_frames(int(video_latents.shape[2]))
        encoded_batch: Dict[str, Any] = {}
        if "global_step" in sample:
            encoded_batch["global_step"] = int(sample["global_step"])
        for stream_spec in self.spec.streams:
            if stream_spec.name == "video":
                encoded_batch[stream_spec.batch_key] = video_latents
                continue
            raw = self._require(sample, stream_spec.batch_key)
            dtype = (raw.dtype if stream_spec.name in self.preserve_input_dtype
                     and raw.is_floating_point() else self._dtype)
            stream_tensor = raw.to(device=video_latents.device, dtype=dtype)
            if stream_spec.name == "action" and stream_tensor.shape != (
                    batch_size, geometry.action_horizon,
                    geometry.action_dim):
                raise ValueError(
                    "action must match geometry [B,action_horizon,action_dim], "
                    f"got {tuple(stream_tensor.shape)}")
            encoded_batch[stream_spec.batch_key] = stream_tensor
        for cond_spec in self.spec.conditions:
            if not cond_spec.enabled or cond_spec.source_key in encoded_batch:
                continue
            encoded_batch[cond_spec.source_key] = self._condition_value(
                cond_spec, sample, clips, video_latents)
        for key, target_dtype in self.spec.batch_inputs:
            value = sample.get(key)
            if value is None:
                continue
            if target_dtype is not None:
                if not isinstance(value, Tensor):
                    raise TypeError(f"Batch input {key!r} must be a tensor")
                value = value.to(device=video_latents.device, dtype=target_dtype, non_blocking=True)
            encoded_batch[key] = value
        for target_key in self.spec.target_keys:
            target = sample.get(target_key)
            if target is not None:
                target_dtype = (
                    self._dtype if target.is_floating_point() else target.dtype)
                encoded_batch[target_key] = target.to(
                    device=video_latents.device, dtype=target_dtype,
                    non_blocking=True)
        for key in self.passthrough_keys:
            if key in encoded_batch:
                continue
            mask = sample.get(key)
            if mask is not None:
                encoded_batch[key] = mask.to(device=video_latents.device, dtype=torch.bool)
        self._run_batch_checks(encoded_batch)
        return encoded_batch

    @torch.no_grad()
    def _encode_pixels(self, video: Tensor) -> Tensor:
        """VAE-encode pixel frames, checking the grid against the geometry.

        The VAE's own dtype wins over the model dtype when it is pinned: an
        FP32 VAE fed BF16 pixels silently computes in BF16.
        """
        if self.vae is None:
            raise RuntimeError("Pixel video encoding requires a VAE")
        geometry = self.spec.geometry
        clip_frames = geometry.latent_frames_for(video.shape[2])
        vae_dtype = (self.tower_dtypes or {}).get("vae")
        vae_input = (video if vae_dtype is None
                     else video.to(dtype=self._dtype).to(dtype=vae_dtype))
        video_latents = self.vae(vae_input, tiled=False).to(
            dtype=self._dtype)
        expected_grid = (clip_frames, *geometry.latent_grid[1:])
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
        full latent grid declared by the geometry. Models with a separately
        encoded prefix must supply the complete sequence via target_latents.

        Args:
            video: ``[B, 3, T, H, W]`` in ``[-1, 1]``.

        Returns:
            ``[B, latent_channels, f, h, w]`` matching ``geometry.latent_grid``.
        """
        if self.spec.geometry.prefix_latent_frames and self.vae is not None:
            raise ValueError("encode_video cannot supply a latent prefix. Use target_latents to join the segments.")
        video_latents = self._encode_pixels(video)
        expected_grid = self.spec.geometry.latent_grid
        if tuple(video_latents.shape[2:]) != expected_grid:
            raise ValueError(
                f"VAE produced a {tuple(video_latents.shape[2:])} latent grid "
                f"while geometry says {expected_grid}. Check num_frames / "
                "frame_height / frame_width / num_views against the dataset, "
                "not the VAE")
        return video_latents

    def _default_condition_clips(self, video: Optional[Tensor]) -> Dict[str, Tensor]:
        """Every eager tower-encoded condition reads the first pixel frame."""
        if video is None:
            return {}
        return {cond.source_key: video[:, :, :1]
                for cond in self.spec.conditions
                if cond.name in self._pixel_towers}

    def _condition_value(self, cond_spec: ConditionSpec,
                         sample: Mapping[str, Any],
                         clips: Mapping[str, Any],
                         video_latents: Tensor) -> Tensor:
        """Materialise the raw input of one condition slot.

        Pixel towers consume the clips selected by ``condition_clips``. Other
        conditions come from the sample or ``prepare_sample``, including
        precomputed CLIP features. Trainable encoders run in core step 2.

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
        tower = self._pixel_towers.get(cond_spec.name)
        if tower is None or (tower == "image_encoder" and sample.get(cond_spec.source_key) is not None):
            raw_cond = self._require(sample, cond_spec.source_key).to(
                device=device, dtype=self._dtype)
            if self.condition_transform is not None:
                raw_cond = self.condition_transform(cond_spec, raw_cond, sample, device)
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
        encode = (self.encode_first_frame if tower == "image_encoder"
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

        The spec selects ``towers.build_wan_clip`` as its source encoder.
        The first frame is cast to the pinned CLIP dtype when configured.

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
        if encoder_dtype is not None:
            first_frame = first_frame.to(dtype=encoder_dtype)
        return self.image_encoder(first_frame).to(dtype=self._dtype)

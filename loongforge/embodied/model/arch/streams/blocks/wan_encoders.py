# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen Wan tower encoders outside the core.

A tower turns a raw modality into the tensor a stream or a condition reads:
``WanVaeEncoder`` produces the video stream's latents, and ``WanClipEncoder``
produces the ``clip_image`` condition's source. Neither is trained, and neither
holds parameters the core's state dict knows about. Encoders are selected by
the spec rather than by a YAML string.

The heavy ``dreamzero`` imports stay inside ``__init__`` on purpose:
importing a spec module must not pull a VAE implementation into the process.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from ..encoders import FrozenEncoder

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

logger = logging.getLogger(__name__)

__all__ = ["WanClipEncoder", "WanVaeEncoder"]


# The VAE generation is selected by latent width rather than by a YAML string.
# The two generations differ in channel count *and* spatial stride, and
# ``GeometrySpec`` already carries both numbers, so a separate preset name in
# the config would be a second place for the same fact to live.
_VAE_PRESETS: Dict[int, Tuple[str, int]] = {
    16: ("Wan2.1_VAE.pth", 8),      # Wan2.1: 16 latent channels, /8 spatially
    48: ("Wan2.2_VAE.pth", 16),     # Wan2.2: 48 latent channels, /16
}

_CLIP_FILENAME = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"


def _optional_file(root: str, filename: str) -> Optional[str]:
    """Resolve ``root`` to a concrete weight file, or ``None`` if absent.

    A weight path may be a HuggingFace repo id, a local Wan checkpoint
    directory or a direct path to one weight file. Only the last two can be
    loaded from disk; a repo id that has not been downloaded yet leaves the
    tower randomly initialised, which is what ``--dry_run`` and unit tests
    need.

    Args:
        root: Directory or file path from the config.
        filename: File looked for when ``root`` is a directory.

    Returns:
        An existing file path, or ``None`` when nothing was found.
    """
    if not root:
        return None
    path = Path(root).expanduser()
    if path.is_file():
        return str(path)
    candidates = (path / filename, path / Path(filename).with_suffix(".safetensors"))
    return next((str(candidate) for candidate in candidates if candidate.is_file()), None)


def _load_into(module: nn.Module, weights: Optional[str], what: str, *,
               strict: bool = False) -> None:
    """Load a plain state dict into a frozen tower, logging the key counts.

    Non-strict loading remains the default for the existing Wan family.
    Recipes requiring a complete trunk checkpoint explicitly request strict
    loading. The log records the actual file and key counts.

    Args:
        module: Destination module (the wrapper's inner trunk).
        weights: State dict path (.pth or .safetensors), or ``None`` to skip.
        what: Component name used in the log line.
        strict: Require every trunk key to match.
    """
    if weights is None:
        return
    if Path(weights).suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(weights, device="cpu")
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    missing, unexpected = module.load_state_dict(state, strict=strict)
    logger.info("[arch] %s loaded from %s; strict=%s tensors=%d missing=%d unexpected=%d",
                what, weights, strict, len(state), len(missing), len(unexpected))


def _build_1d_blend_mask(
    length: int,
    left_bound: bool,
    right_bound: bool,
    border_width: int,
    device: torch.device,
) -> Tensor:
    """Build a 1-D linear blending ramp along unbounded tile edges."""
    ramp = torch.ones((length,), device=device)
    if border_width <= 0:
        return ramp
    border = torch.arange(border_width, device=device) + 1
    if not left_bound:
        ramp[:border_width] = border / border_width
    if not right_bound:
        ramp[-border_width:] = torch.flip(border / border_width, dims=(0,))
    return ramp


def _build_2d_blend_mask(
    height: int,
    width: int,
    is_bound: tuple[bool, bool, bool, bool],
    border_width: tuple[int, int],
    device: torch.device,
) -> Tensor:
    """Build a ``[1, 1, 1, H, W]`` tile-blending mask matching ``WanVideoVAE.build_mask``."""
    h_mask = _build_1d_blend_mask(height, is_bound[0], is_bound[1], border_width[0], device)
    w_mask = _build_1d_blend_mask(width, is_bound[2], is_bound[3], border_width[1], device)
    return torch.minimum(h_mask[:, None], w_mask[None, :]).view(1, 1, 1, height, width)


def _tiled_encode_clip(
    trunk: nn.Module,
    video: Tensor,
    scale: list[Tensor],
    *,
    upsampling_factor: int,
    z_dim: int,
    tile_size: tuple[int, int] = (34, 34),
    tile_stride: tuple[int, int] = (18, 16),
) -> Tensor:
    """Encode one ``[1, 3, T, H, W]`` clip tile-by-tile without wrapper metaprogramming."""
    _, _, num_frames, height, width = video.shape
    if (len(tile_size) != 2 or len(tile_stride) != 2
            or any(type(size) is not int or type(step) is not int or not 0 < step <= size
                   for size, step in zip(tile_size, tile_stride))):
        raise ValueError(
            f"tiled VAE requires 0 < tile_stride <= tile_size on both axes, got {tile_stride} and {tile_size}")
    size_h = tile_size[0] * upsampling_factor
    size_w = tile_size[1] * upsampling_factor
    stride_h = tile_stride[0] * upsampling_factor
    stride_w = tile_stride[1] * upsampling_factor

    tasks: list[tuple[int, int, int, int]] = []
    for h in range(0, height, stride_h):
        if h - stride_h >= 0 and h - stride_h + size_h >= height:
            continue
        for w in range(0, width, stride_w):
            if w - stride_w >= 0 and w - stride_w + size_w >= width:
                continue
            tasks.append((h, h + size_h, w, w + size_w))

    out_frames = (num_frames + 3) // 4
    out_h = height // upsampling_factor
    out_w = width // upsampling_factor
    weight = torch.zeros((1, 1, out_frames, out_h, out_w), dtype=video.dtype, device=video.device)
    values = torch.zeros((1, z_dim, out_frames, out_h, out_w), dtype=video.dtype, device=video.device)

    border_h = (size_h - stride_h) // upsampling_factor
    border_w = (size_w - stride_w) // upsampling_factor
    for h, h_end, w, w_end in tasks:
        tile_latent = trunk.encode(video[:, :, :, h:h_end, w:w_end], scale)
        mask = _build_2d_blend_mask(
            tile_latent.shape[3],
            tile_latent.shape[4],
            is_bound=(h == 0, h_end >= height, w == 0, w_end >= width),
            border_width=(border_h, border_w),
            device=tile_latent.device,
        ).to(dtype=video.dtype)
        target_h = h // upsampling_factor
        target_w = w // upsampling_factor
        values[:, :, :, target_h:target_h + tile_latent.shape[3], target_w:target_w + tile_latent.shape[4]] += (
            tile_latent * mask
        )
        weight[:, :, :, target_h:target_h + tile_latent.shape[3], target_w:target_w + tile_latent.shape[4]] += mask
    return values / weight


class WanVaeEncoder(FrozenEncoder):
    """Frozen Wan video VAE matching the spec's latent geometry."""

    def __init__(
        self,
        *,
        spec: WorldModelSpec,
        path: str = "",
        require_weights: bool = False,
        strict: bool = False,
        scale_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Build the frozen video VAE matching the spec's latent geometry.

        Registers the underlying ``VideoVAE`` / ``VideoVAE38`` trunk directly at
        ``self.model`` so shell checkpoints keep the ``vae.model.*`` namespace
        (INV-3). Normalization stats are stored as immutable CPU tensors and
        materialized onto the encoding device at ``scale_dtype`` (or FP32 when
        ``scale_dtype`` is ``None``), remaining immune to FSDP storage casts and
        ``to_empty()``.

        Args:
            spec: Built world-model spec; its geometry fixes both the latent
                channel count and the spatial stride the VAE must have.
            path: Directory (or file) holding the Wan encoder weights. Empty
                leaves the tower randomly initialised.
            require_weights: Reject absent weights before constructing the VAE.
            strict: Require a complete trunk checkpoint when loading weights.
            scale_dtype: Optional explicit precision used to quantize
                ``mean``/``std`` before taking ``scale[1] = 1 / std``
                (matching InternW0 parity). ``None`` keeps FP32 stats.

        Raises:
            ValueError: The geometry asks for a latent width no Wan VAE produces,
                or the declared spatial stride disagrees with that generation's.
            FileNotFoundError: Required weights were not found.
        """
        super().__init__()
        from loongforge.embodied.model.dreamzero.modules.wan_video_vae import (
            WanVideoVAE, WanVideoVAE38)

        channels = spec.geometry.latent_channels
        if channels not in _VAE_PRESETS:
            raise ValueError(
                f"geometry.latent_channels={channels} matches no Wan VAE; "
                f"known generations produce {sorted(_VAE_PRESETS)} channels")
        filename, stride = _VAE_PRESETS[channels]
        if spec.geometry.vae_temporal_stride != 4:
            raise ValueError(
                f"geometry.vae_temporal_stride={spec.geometry.vae_temporal_stride}, "
                f"but {Path(filename).stem} requires temporal stride 4.")
        if spec.geometry.vae_spatial_stride != stride:
            raise ValueError(
                f"geometry says vae_spatial_stride="
                f"{spec.geometry.vae_spatial_stride}, but a {channels}-channel "
                f"Wan VAE compresses by {stride}. The latent grid would be off by "
                f"{stride / spec.geometry.vae_spatial_stride:g}x in each spatial "
                "axis, which shows up as a token-count mismatch, not as a "
                "shape error")
        weights = _optional_file(path, filename)
        if weights is None and require_weights:
            raise FileNotFoundError(f"Required Wan VAE weights {filename} were not found under {path!r}")
        factory = WanVideoVAE if channels == 16 else WanVideoVAE38
        vae = factory(z_dim=channels, vae_pretrained_path=weights)
        trunk = vae.model
        _load_into(trunk, weights, "VAE", strict=strict)
        self.model = trunk
        self.upsampling_factor = stride
        self.z_dim = channels
        self.batch_encode = False
        self._scale_dtype = scale_dtype
        raw_mean = vae.mean
        raw_std = vae.std
        self._base_mean = raw_mean.detach().to(device="cpu", dtype=torch.float32).clone()
        self._base_std = raw_std.detach().to(device="cpu", dtype=torch.float32).clone()
        # Drop the outer WanVideoVAE wrapper after extracting its trunk and
        # normalization stats so only ``self.model`` is owned by this module
        # (INV-3).
        self.mean: Optional[Tensor] = None
        self.std: Optional[Tensor] = None
        self.scale: list[Tensor] = []
        self._materialize_scale(device=torch.device("cpu"))
        self._freeze()

    def _materialize_scale(self, *, device: torch.device) -> None:
        """Compute ``mean``/``std``/``scale`` from immutable CPU stats on ``device``."""
        if self._base_mean is None or self._base_std is None:
            return
        if device.type == "meta":
            self.mean = None
            self.std = None
            self.scale = []
            return
        dtype = torch.float32 if self._scale_dtype is None else self._scale_dtype
        mean = self._base_mean.to(device=device, dtype=dtype)
        std = self._base_std.to(device=device, dtype=dtype)
        self.mean = mean
        self.std = std
        self.scale = [mean, 1.0 / std]

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if not recurse:
            return self
        first = next(self.model.parameters(), None)
        if first is not None:
            if first.is_meta:
                self._materialize_scale(device=first.device)
            elif self.mean is None or self.mean.device != first.device:
                self._materialize_scale(device=first.device)
        return self

    def _sync_scale_device(self, device: torch.device) -> None:
        if self._base_mean is not None and (self.mean is None or self.mean.device != device):
            self._materialize_scale(device=device)

    @torch.no_grad()
    def forward(
        self,
        video: Tensor,
        *,
        tiled: bool = False,
        tile_size: tuple[int, int] = (34, 34),
        tile_stride: tuple[int, int] = (18, 16),
    ) -> Tensor:
        """Encode pixel video ``[B, 3, T, H, W]`` into video latents."""
        # A replicated VAE can keep FP32 weights under BF16 core computation.
        # Nested FSDP units still expose storage DTensors until their own forward.
        weight = next(self.model.parameters(), None)
        if weight is not None and not isinstance(weight, DTensor):
            video = video.to(dtype=weight.dtype)
        self._sync_scale_device(video.device)
        if tiled:
            return torch.stack([
                _tiled_encode_clip(
                    self.model,
                    clip.unsqueeze(0),
                    self.scale,
                    upsampling_factor=self.upsampling_factor,
                    z_dim=self.z_dim,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                ).squeeze(0)
                for clip in video
            ])
        if self.batch_encode:
            return self.model.encode(video, self.scale).clone()
        return torch.stack([
            self.model.encode(clip.unsqueeze(0), self.scale).clone().squeeze(0)
            for clip in video
        ])

    def encode(
        self,
        video: Tensor,
        *,
        tiled: bool = False,
        tile_size: tuple[int, int] = (34, 34),
        tile_stride: tuple[int, int] = (18, 16),
    ) -> Tensor:
        """Alias delegating through ``__call__`` so PyTorch/FSDP hooks always run."""
        return self(video, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)


class _Fp32LayerNorm(nn.LayerNorm):
    """Picklable FP32 LayerNorm wrapper preserving original parameters in place."""

    def __init__(self, source: nn.LayerNorm) -> None:
        super().__init__(
            source.normalized_shape,
            eps=source.eps,
            elementwise_affine=source.elementwise_affine,
        )
        self.weight = source.weight
        self.bias = source.bias

    def forward(self, x: Tensor) -> Tensor:
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).type_as(x)


def _is_wan_layer_norm(module: nn.Module) -> bool:
    """Whether ``module`` is the Wan CLIP tower's FP32 LayerNorm subclass."""
    return (
        isinstance(module, nn.LayerNorm)
        and type(module) is not nn.LayerNorm
        and not isinstance(module, _Fp32LayerNorm)
    )


def _replace_wan_layer_norms(root: nn.Module) -> None:
    """Replace Wan CLIP LayerNorm subclasses in place with picklable ``_Fp32LayerNorm``."""
    for name, child in list(root.named_children()):
        if _is_wan_layer_norm(child):
            root.add_module(name, _Fp32LayerNorm(child))
        else:
            _replace_wan_layer_norms(child)


class WanClipEncoder(FrozenEncoder):
    """Frozen Wan CLIP image encoder feeding the ``clip_image`` slot."""

    def __init__(
        self,
        *,
        spec: WorldModelSpec,
        path: str = "",
        require_weights: bool = False,
        strict: bool = False,
        wan_contract: bool = False,
    ) -> None:
        """Build the frozen CLIP image encoder.

        Registers the underlying CLIP trunk directly at ``self.model`` so shell
        checkpoints keep the ``image_encoder.model.*`` namespace (INV-3).

        Args:
            spec: Unused.
            path: Directory (or file) holding the Wan encoder weights. Empty
                leaves the tower randomly initialised.
            require_weights: Reject absent weights before constructing CLIP.
            strict: Require a complete trunk checkpoint when loading weights.
            wan_contract: Apply the Wan CLIP FP32 LayerNorm contract to the
                visual trunk's LayerNorm subclasses.
        """
        super().__init__()
        del spec
        from loongforge.embodied.model.dreamzero.modules.wan_video_image_encoder \
            import WanImageEncoder

        weights = _optional_file(path, _CLIP_FILENAME)
        if weights is None and require_weights:
            raise FileNotFoundError(
                f"Required Wan CLIP weights {_CLIP_FILENAME} were not found under {path!r}"
            )
        encoder = WanImageEncoder(image_encoder_pretrained_path=weights)
        trunk = encoder.model
        _load_into(trunk, weights, "CLIP", strict=strict)
        self.model = trunk
        self.transforms = encoder.transforms
        if wan_contract:
            _replace_wan_layer_norms(self.model.visual)
        self._freeze()

    @torch.no_grad()
    def forward(self, videos: Tensor) -> Tensor:
        """Encode ``[B, 1, 3, H, W]`` frames into CLIP feature tokens."""
        size = (self.model.image_size,) * 2
        pixels = torch.cat([
            F.interpolate(frame, size=size, mode="bicubic", align_corners=False)
            for frame in videos
        ])
        normalize = self.transforms.transforms[-1]
        pixels = normalize(pixels.mul(0.5).add(0.5))
        dtype = next(self.model.visual.parameters()).dtype
        out = self.model.visual(pixels.to(dtype), use_31_block=True)
        # torch.compile output must be cloned before it is consumed.
        return out.clone()

    def encode_image(self, videos: Tensor) -> Tensor:
        """Alias delegating through ``__call__`` so PyTorch/FSDP hooks always run."""
        return self(videos)

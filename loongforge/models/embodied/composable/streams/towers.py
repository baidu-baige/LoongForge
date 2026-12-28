# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Builders for the **frozen** towers that sit outside the core.

A tower turns a raw modality into the tensor a stream or a condition reads:
the Wan video VAE produces the video stream's latents, the Wan CLIP image
encoder produces the ``clip_image`` condition's source. None of them is
trained, none of them holds a parameter the core's state dict knows about,
and all of them are selected by the spec rather than by a YAML string.

Why L2 rather than private helpers in ``factory/``: the spec layer declares
*which* tower feeds *which* key (``StreamSpec.source_encoder`` and
``ConditionSpec.source_encoder`` hold a ``Spec`` wrapping one of these
functions), while the shell layer in ``factory/`` is what actually builds it,
injecting the weight path its own config carries. A provider importing from
``factory/`` would invert the dependency; both layers importing from
``streams/`` does not. It is not under ``streams/blocks/`` because importing
that package pulls in every block module (Wan DiT, Qwen-VL, the VAE and CLIP
wrappers).

The heavy ``dreamzero`` imports stay inside the function bodies on purpose:
importing a spec module must not pull a VAE implementation into the process.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
from torch import nn

if TYPE_CHECKING:
    from ..geometry import GeometrySpec
    from ..spec.world import WorldModelSpec

logger = logging.getLogger(__name__)

__all__ = ["build_wan_clip", "build_wan_vae", "wan_vae_meta_state"]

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
    logger.info("[composable] %s loaded from %s; strict=%s tensors=%d missing=%d unexpected=%d",
                what, weights, strict, len(state), len(missing), len(unexpected))


def _wan_vae_preset(geometry: GeometrySpec) -> tuple[str, int, type[nn.Module], type[nn.Module]]:
    """Resolve the checkpoint, stride, training wrapper and bare trunk together."""
    from loongforge.models.embodied.dreamzero.modules.wan_video_vae import (
        VideoVAE, VideoVAE38, WanVideoVAE, WanVideoVAE38)

    channels = geometry.latent_channels
    if channels not in _VAE_PRESETS:
        raise ValueError(
            f"geometry.latent_channels={channels} matches no Wan VAE; "
            f"known generations produce {sorted(_VAE_PRESETS)} channels")
    filename, stride = _VAE_PRESETS[channels]
    if geometry.vae_temporal_stride != 4:
        raise ValueError(
            f"geometry.vae_temporal_stride={geometry.vae_temporal_stride}, "
            f"but {Path(filename).stem} requires temporal stride 4.")
    if geometry.vae_spatial_stride != stride:
        raise ValueError(
            f"geometry says vae_spatial_stride="
            f"{geometry.vae_spatial_stride}, but a {channels}-channel "
            f"Wan VAE compresses by {stride}. The latent grid would be off by "
            f"{stride / geometry.vae_spatial_stride:g}x in each spatial "
            "axis, which shows up as a token-count mismatch, not as a "
            "shape error")
    if channels == 16:
        return filename, stride, WanVideoVAE, VideoVAE
    return filename, stride, WanVideoVAE38, VideoVAE38


def wan_vae_meta_state(geometry: GeometrySpec) -> dict[str, torch.Tensor]:
    """Return unprefixed trunk shapes without loading weights or creating CUDA statistics."""
    _, _, _, trunk = _wan_vae_preset(geometry)
    with torch.device("meta"):
        return trunk(z_dim=geometry.latent_channels).state_dict()


def _replace_channel_norms(trunk: nn.Module) -> None:
    """Validate the entire Wan2.2 trunk before changing any registered module."""
    from loongforge.models.embodied.dreamzero.modules.wan_video_vae import RMSNorm

    from .blocks.wan_vae import FP32ChannelRMSNorm

    norms = [(name, layer) for name, layer in trunk.named_modules() if isinstance(layer, RMSNorm)]
    if not norms:
        raise ValueError("No channel RMSNorm layers found in the Wan VAE")
    for name, layer in norms:
        # DreamZero uses a float zero for disabled bias. A zero-valued Parameter is still a bias.
        if (not layer.channel_first or type(layer.bias) is not float or layer.bias != 0.0
                or layer.gamma.shape[1:] not in ((1, 1), (1, 1, 1))):
            raise ValueError(f"Wan VAE {name} requires channel-first RMSNorm without bias and [C,1,1(,1)] gamma")
    for name, layer in norms:
        trunk.set_submodule(name, FP32ChannelRMSNorm(layer.gamma))


def build_wan_vae(*, spec: WorldModelSpec, path: str = "", require_weights: bool = False,
                  strict: bool = False, scale_dtype: torch.dtype | None = None,
                  batch_encode: bool = False, fp32_channel_norm: bool = False) -> nn.Module:
    """Build the frozen video VAE matching the spec's latent geometry.

    Args:
        spec: Built world-model spec; its geometry fixes both the latent
            channel count and the spatial stride the VAE must have.
        path: Directory (or file) holding the Wan encoder weights. Empty
            leaves the tower randomly initialised.
        require_weights: Reject missing weights before constructing the tower.
        strict: Require all trunk keys to match.
        scale_dtype: Cast mean and std before taking the reciprocal of std.
        batch_encode: Encode untiled clips together instead of one clip per call.
        fp32_channel_norm: Apply channel-first RMS normalization in FP32 on Wan2.2.

    Returns:
        A frozen, eval-mode VAE module.

    Raises:
        ValueError: The geometry asks for a latent width no Wan VAE produces,
            or the declared spatial stride disagrees with that generation's.
    """
    from .blocks.wan_vae import WanVaeEncoder

    channels = spec.geometry.latent_channels
    if type(batch_encode) is not bool or type(fp32_channel_norm) is not bool:
        raise TypeError("batch_encode and fp32_channel_norm must be booleans")
    if fp32_channel_norm and channels != 48:
        raise ValueError("fp32_channel_norm requires a 48-channel Wan VAE")
    filename, stride, factory, _ = _wan_vae_preset(spec.geometry)
    weights = _optional_file(path, filename)
    if weights is None and require_weights:
        raise FileNotFoundError(f"Required Wan VAE weights {filename} were not found under {path!r}")
    vae = factory(z_dim=channels, vae_pretrained_path=weights)
    trunk = vae.model
    _load_into(trunk, weights, "VAE", strict=strict)
    if fp32_channel_norm:
        _replace_channel_norms(trunk)
    return WanVaeEncoder(trunk, mean=vae.mean, std=vae.std, stride=stride,
                         channels=channels, scale_dtype=scale_dtype, batch_encode=batch_encode)


def build_wan_clip(*, spec: WorldModelSpec, path: str = "", require_weights: bool = False,
                   strict: bool = False) -> nn.Module:
    """Build the frozen CLIP image encoder feeding the ``clip_image`` slot.

    The tower comes out with the Wan encoding contract already applied
    (``WanClipEncoderComponent``): a spec that declares this builder as its
    ``source_encoder`` declares the contract with it.

    ``spec`` is unused: nothing about this tower varies with the geometry,
    and the 1280-wide output is already declared by the condition that reads
    it. The parameter exists so every tower builder has the signature
    ``ArchModelBase.build_towers`` calls, ``(*, spec, path)``.

    Args:
        spec: Unused.
        require_weights: Reject missing weights before constructing the tower.
        strict: Require all trunk keys to match.
        path: Directory (or file) holding the Wan encoder weights. Empty
            leaves the tower randomly initialised.

    Returns:
        A frozen, eval-mode ``WanClipEncoderComponent``.
    """
    from loongforge.models.embodied.dreamzero.modules.wan_video_image_encoder \
        import LayerNorm, WanImageEncoder

    from .blocks.wan_clip import WanClipEncoderComponent

    weights = _optional_file(path, _CLIP_FILENAME)
    if weights is None and require_weights:
        raise FileNotFoundError(f"Required Wan CLIP weights {_CLIP_FILENAME} were not found under {path!r}")
    encoder = WanImageEncoder(image_encoder_pretrained_path=weights)
    _load_into(encoder.model, weights, "CLIP", strict=strict)
    return WanClipEncoderComponent(encoder.model, encoder.transforms.transforms[-1], fp32_norm=LayerNorm)

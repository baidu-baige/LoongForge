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
    from ..spec.arch import ArchSpec

logger = logging.getLogger(__name__)

__all__ = ["Qwen3VlTower", "build_qwen3_vl", "build_wan_clip", "build_wan_vae"]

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


def build_wan_vae(*, spec: ArchSpec, path: str = "", require_weights: bool = False,
                  strict: bool = False, scale_dtype: torch.dtype | None = None) -> nn.Module:
    """Build the frozen video VAE matching the spec's latent geometry.

    Args:
        spec: Built world-model spec; its geometry fixes both the latent
            channel count and the spatial stride the VAE must have.
        path: Directory (or file) holding the Wan encoder weights. Empty
            leaves the tower randomly initialised.
        require_weights: Reject missing weights before constructing the tower.
        strict: Require all trunk keys to match.
        scale_dtype: Cast mean and std before taking the reciprocal of std.

    Returns:
        A frozen, eval-mode VAE module.

    Raises:
        ValueError: The geometry asks for a latent width no Wan VAE produces,
            or the declared spatial stride disagrees with that generation's.
    """
    from loongforge.models.embodied.dreamzero.modules.wan_video_vae import (
        WanVideoVAE, WanVideoVAE38)

    from .blocks.wan_vae import WanVaeEncoder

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
    return WanVaeEncoder(trunk, mean=vae.mean, std=vae.std, stride=stride,
                         channels=channels, scale_dtype=scale_dtype)


def build_wan_clip(*, spec: ArchSpec, path: str = "", require_weights: bool = False,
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


class Qwen3VlTower(nn.Module):
    """Return the selected decoder output before final RMS normalization."""

    def __init__(self, model: nn.Module, select_layer: int):
        super().__init__()
        self.model = model
        layers = model.language_model.layers
        if not 1 <= select_layer <= len(layers):
            raise ValueError(f"select_layer must be between 1 and {len(layers)}")
        del layers[select_layer:]
        self._features = None
        layers[-1].register_forward_hook(self._capture)

    def _capture(self, module, args, output):
        self._features = output[0] if isinstance(output, (tuple, list)) else output

    def forward(self, pixels: torch.Tensor, *, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                image_grid_thw: torch.Tensor, position_ids: torch.Tensor | None = None,
                mm_token_type_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        images = input_ids == self.model.config.image_token_id
        options = {}
        if position_ids is not None:
            options["position_ids"] = position_ids
        else:
            options["mm_token_type_ids"] = images.long() if mm_token_type_ids is None else mm_token_type_ids
        try:
            self.model(input_ids=input_ids, attention_mask=attention_mask, image_grid_thw=image_grid_thw,
                       pixel_values=pixels.to(dtype=self.model.visual.dtype), use_cache=False, **options)
            if self._features is None:
                raise RuntimeError("Selected decoder layer produced no features")
            return self._features.float(), attention_mask == 1, images
        finally:
            self._features = None


def build_qwen3_vl(*, spec: ArchSpec, model_name: str, select_layer: int,
                   dtype: str | torch.dtype = torch.float32) -> Qwen3VlTower:
    """Load the vision and language backbone without the unused vocabulary projection."""
    from transformers import Qwen3VLModel

    model = Qwen3VLModel.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa")
    return Qwen3VlTower(model, select_layer).requires_grad_(False).eval()

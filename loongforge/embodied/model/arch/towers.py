# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Builders and lifecycle management for frozen towers outside the core.

A tower turns a raw modality into the tensor a stream or a condition reads:
the Wan video VAE produces the video stream's latents, the Wan CLIP image
encoder produces the ``clip_image`` condition's source. None of them is
trained, and none holds a parameter the core's state dict knows about.
Wan builders are selected by the spec rather than by a YAML string. Shells
also bind optional lazy tower factories to ``FrozenTower``, which manages
rank-local construction and cleanup without registering the lazy module.

Why a module of its own rather than private helpers in ``factory/``: the spec
layer declares *which* tower feeds *which* key (``StreamSpec.source_encoder``
and ``ConditionSpec.source_encoder`` hold a ``Spec`` wrapping one of these
functions), while the shell layer in ``factory/`` is what actually builds it,
injecting the weight path its own config carries. A provider importing from
``factory/`` would invert the dependency; both layers importing from here does
not.

The heavy ``dreamzero`` imports stay inside the function bodies on purpose:
importing a spec module must not pull a VAE implementation into the process.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch
from torch import nn

if TYPE_CHECKING:
    from .spec.world import WorldModelSpec

logger = logging.getLogger(__name__)

__all__ = ["FrozenTower", "build_wan_clip", "build_wan_vae"]


class FrozenTower:
    """Manage an eager module or a rank-local lazily loaded frozen tower.

    This is a plain object so a lazy module does not join the model's module
    tree, optimizer, or checkpoint. Eager modules remain registered by the
    family shell, which owns their device moves and checkpoint namespace.
    """

    def __init__(self, *, module: nn.Module | None = None,
                 factory: Callable[..., nn.Module] | None = None) -> None:
        if (module is None) == (factory is None):
            raise ValueError("FrozenTower requires exactly one module or factory")
        self._factory = factory
        self._module = None if module is None else module.eval().requires_grad_(False)
        self._key: tuple[torch.device, torch.dtype] | None = None

    @property
    def module(self) -> nn.Module | None:
        """The materialized module; lazy towers return None until loaded."""
        return self._module

    def get(self, *, device: torch.device, dtype: torch.dtype) -> nn.Module:
        """Get a frozen module at the requested device and precision.

        Lazy construction preserves the CPU and target CUDA RNG states. A
        device or dtype change releases the previous instance before loading
        its replacement, and a failed load leaves no cached module.
        """
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (device, dtype)
        if self._factory is not None and (self._module is None or self._key != key):
            self.close()
            devices = [device] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                module = self._factory(device=device, dtype=dtype)
                module = module.to(device=device, dtype=dtype).eval().requires_grad_(False)
            self._module, self._key = module, key
        assert self._module is not None
        if self._factory is None:
            self._module.to(device=device, dtype=dtype).eval().requires_grad_(False)
        return self._module

    def close(self) -> None:
        """Release lazy resources; the shell retains ownership of eager modules."""
        if self._factory is not None:
            self._module = None
            self._key = None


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
               strict: bool = False) -> dict[str, Any]:
    """Load a plain state dict into a frozen tower, logging the key counts.

    Non-strict loading remains the default for the existing Wan family.
    Recipes requiring a complete trunk checkpoint explicitly request strict
    loading. The returned receipt records the actual file and key counts.

    Args:
        module: Destination module (the wrapper's inner trunk).
        weights: State dict path (.pth or .safetensors), or ``None`` to skip.
        what: Component name used in the log line.
        strict: Require every trunk key to match.

    Returns:
        Weight-loading receipt, including any missing or unexpected keys.
    """
    if weights is None:
        return {"loaded": False, "strict": strict}
    if Path(weights).suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(weights, device="cpu")
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    missing, unexpected = module.load_state_dict(state, strict=strict)
    logger.info("[arch] %s loaded from %s; missing=%d unexpected=%d",
                what, weights, len(missing), len(unexpected))
    return {
        "loaded": True, "path": str(Path(weights).resolve()), "strict": strict,
        "tensor_keys": len(state), "missing_keys": list(missing), "unexpected_keys": list(unexpected),
    }


def build_wan_vae(*, spec: WorldModelSpec, path: str = "", require_weights: bool = False,
                  strict: bool = False) -> nn.Module:
    """Build the frozen video VAE matching the spec's latent geometry.

    Args:
        spec: Built world-model spec; its geometry fixes both the latent
            channel count and the spatial stride the VAE must have.
        path: Directory (or file) holding the Wan encoder weights. Empty
            leaves the tower randomly initialised.
        require_weights: Reject absent weights before constructing the VAE.
        strict: Require a complete trunk checkpoint when loading weights.

    Returns:
        A frozen, eval-mode VAE module.

    Raises:
        ValueError: The geometry asks for a latent width no Wan VAE produces,
            or the declared spatial stride disagrees with that generation's.
        FileNotFoundError: Required weights were not found.
    """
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
    vae._arch_weight_receipt = _load_into(getattr(vae, "model", vae), weights, "VAE", strict=strict)
    return vae.eval().requires_grad_(False)


def build_wan_clip(*, path: str = "") -> nn.Module:
    """Build the frozen CLIP image encoder feeding the ``clip_image`` slot.

    It takes no ``spec``: unlike the VAE, nothing about this tower varies with
    the geometry, and the 1280-wide output is already declared by the
    condition that reads it.

    Args:
        path: Directory (or file) holding the Wan encoder weights. Empty
            leaves the tower randomly initialised.

    Returns:
        A frozen, eval-mode ``WanImageEncoder``.
    """
    from loongforge.embodied.model.dreamzero.modules.wan_video_image_encoder \
        import WanImageEncoder

    weights = _optional_file(path, _CLIP_FILENAME)
    encoder = WanImageEncoder(image_encoder_pretrained_path=weights)
    _load_into(getattr(encoder, "model", encoder), weights, "CLIP")
    return encoder.eval().requires_grad_(False)

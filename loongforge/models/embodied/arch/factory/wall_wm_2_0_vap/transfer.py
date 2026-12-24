# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Joint VAP checkpoint interchange and Wan2.2 TI2V initialization."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from ...streams.towers import wan_vae_meta_state
from ..base import RenameRules, remap_state_dict
from .config import WallWm20VapConfig

__all__ = ["export_to_upstream_safetensors", "load_vap_checkpoint"]


def _expert_rules(stream: str, expert: str) -> RenameRules:
    """Move per-stream layers back into the single upstream block list."""
    root = rf"^core\.blocks\.{stream}\."
    layer = root + r"blocks\.(\d+)\."
    return (
        (layer + r"pre_attn_module\.main\.", rf"core.blocks.\1.attention.{expert}_"),
        (layer + r"post_attn_module\.main\.", rf"core.blocks.\1.attention.{expert}_o."),
        (layer + r"post_attn_module\.ffn\.", rf"core.blocks.\1.{expert}_ffn."),
        (layer + r"modulation$", rf"core.blocks.\1.{expert}_modulation"),
        (root + r"time\.", f"core.{expert}_time."),
    )


# The published joint checkpoint uses core.* and vae.model.*. The family
# rules target separate mixtures.video.* and mixtures.action.* checkpoints.
_EXPORT_RENAME_RULES: RenameRules = (
    *_expert_rules("video_text", "video"),
    *_expert_rules("action", "action"),
    (r"^core\.blocks\.video_text\.blocks\.(\d+)\.pre_attn_module\.text\.", r"core.blocks.\1.attention.text_"),
    (r"^core\.blocks\.video_text\.blocks\.(\d+)\.post_attn_module\.text\.", r"core.blocks.\1.attention.text_o."),
    (r"^core\.blocks\.video_text\.(video_patch_embedding|video_identity|text_input_projector)\.", r"core.\1."),
    (r"^core\.blocks\.action\.(action_encoder|action_identity)\.", r"core.\1."),
    (r"^core\.heads\.(action|video)_flow\.", r"core.\1_head."),
    (r"^vae\.model\.", "vae.model."),
)


def _published_key_map(state: Mapping[str, Tensor]) -> dict[str, str]:
    """Map each published checkpoint key to its original model state key."""
    names = {}
    for key in state:
        plain = ".".join(part for part in key.split(".") if part != "_orig_mod")
        if plain in names:
            raise ValueError(f"Compiled VAP key collision: {key!r} and {names[plain]!r}")
        names[plain] = key
    return remap_state_dict(names, _EXPORT_RENAME_RULES)


def _validated_published_key_map(state: Mapping[str, Tensor]) -> dict[str, str]:
    """Build the key map and check VAE presence and published tensor dtypes."""
    result = _published_key_map(state)
    if not any(k.startswith("vae.model.") for k in result):
        raise ValueError("A VAP checkpoint must include the frozen VAE")
    for name, key in result.items():
        expected = torch.float32 if name.startswith("core.") else torch.bfloat16
        if state[key].dtype != expected:
            raise ValueError(f"VAP {name} requires {expected}, got {state[key].dtype}")
    return result


def _check_keys(expected: set[str], actual: set[str], source: str) -> None:
    if expected != actual:
        missing, extra = sorted(expected - actual)[:5], sorted(actual - expected)[:5]
        raise ValueError(f"{source}: missing={missing}, unexpected={extra}")


def _standard_state(config: WallWm20VapConfig | None = None) -> dict[str, Tensor]:
    """Rebuild the configured core and standard Wan VAE shapes without loading weights."""
    from .modeling import WallWm20VapArchModel

    with torch.device("meta"):
        if config is None:
            config = WallWm20VapConfig()
        spec = config.build_spec()
        core = WallWm20VapArchModel.build_core(spec, config=config)
    state = core.state_dict(prefix="core.")
    state.update((f"vae.model.{key}", tensor) for key, tensor in wan_vae_meta_state(spec.geometry).items())
    return state


def export_to_upstream_safetensors(model: nn.Module | Mapping[str, Tensor], path: str | Path, *,
                                   reference: nn.Module | None = None) -> None:
    """Write an unsharded model or its consolidated state dict.

    For DMuon, call dmuon.get_model_state_dict on every rank first, then
    pass the complete CPU mapping here on rank zero. A VAP shell supplies
    its core configuration. Other inputs default to the published topology.
    For injected towers or nonstandard mappings pass an independent, complete
    reference module. This function does no collectives.
    """
    from safetensors.torch import save_file
    from torch.distributed.tensor import DTensor

    from .modeling import WallWm20VapArchModel

    if reference is model:
        raise ValueError("VAP export requires an independent reference")
    state = model.state_dict() if isinstance(model, nn.Module) else model
    if any(isinstance(t, DTensor) or t.is_meta or not t.numel() for t in state.values()):
        raise ValueError("VAP export needs complete tensors. Consolidate distributed weights before writing.")
    keys = _validated_published_key_map(state)
    if reference is not None:
        target = reference.state_dict()
    else:
        config = model.config if isinstance(model, WallWm20VapArchModel) else None
        target = _standard_state(config)
    expected = _published_key_map(target)
    _check_keys(set(expected), set(keys), "VAP export")
    for name, key in keys.items():
        shape = target[expected[name]].shape
        if state[key].shape != shape:
            raise ValueError(f"VAP export {name}: expected {shape}, got {state[key].shape}")
    save_file({name: state[key].detach().cpu().contiguous() for name, key in keys.items()}, str(path))


def _load_published(model: nn.Module, path: Path) -> None:
    """Validate the entire mixed-precision file before copying any parameter."""
    from safetensors import safe_open

    state = model.state_dict()
    keys = _validated_published_key_map(state)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        _check_keys(set(keys), set(source.keys()), str(path))
        tensors = {}
        for name, key in keys.items():
            value, target = source.get_tensor(name), state[key]
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"{name}: expected {target.shape} {target.dtype}, got {value.shape} {value.dtype}")
            tensors[key] = value
        model.load_state_dict(tensors, strict=True)


def _resize_action(source: Tensor, target: Tensor) -> Tensor:
    """Resize each modulation slot independently and preserve linear fan-in variance."""
    x = source.float()
    if x.shape == target.shape:
        return x
    if x.ndim != target.ndim or x.ndim not in (1, 2, 3):
        raise ValueError(f"Cannot resize Wan shape {source.shape} to {target.shape}")
    if x.ndim == 3 and x.shape[:-1] != target.shape[:-1]:
        raise ValueError("Wan and VAP modulation slots must match")
    if x.shape[-1] != target.shape[-1]:
        x = F.interpolate(x.reshape(1, -1, x.shape[-1]), size=target.shape[-1], mode="linear", align_corners=False)
        x = x.reshape(*source.shape[:-1], target.shape[-1])
    if x.ndim == 2:
        if x.shape[0] != target.shape[0]:
            x = F.interpolate(x.T[None], size=target.shape[0], mode="linear", align_corners=False)[0].T.contiguous()
        if source.shape[1] != target.shape[1]:
            x = x * (source.shape[1] / target.shape[1]) ** 0.5
    return x


def _wan_source(name: str) -> str | None:
    """Map a published VAP name to its Wan source, excluding VAP-only parameters."""
    if name.startswith("vae.model."):
        return name.removeprefix("vae.model.")
    key = name.removeprefix("core.")
    if key.startswith("blocks."):
        _, index, field = key.split(".", 2)
        if field.startswith("attention."):
            suffix = field.removeprefix("attention.").split("_", 1)[1]
            return f"blocks.{index}.self_attn.{suffix}"
        return f"blocks.{index}." + field.split("_", 1)[1]
    if key.startswith(("video_time.", "action_time.")):
        return key.split(".", 1)[1]
    if key.startswith(("video_patch_embedding.", "video_head.")):
        return key.removeprefix("video_")
    if key == "action_head.modulation":
        return "head.modulation"
    return None


def _load_wan(model: nn.Module, root: Path) -> None:
    """Initialize from a local Wan2.2 DiT shard directory plus its VAE."""
    from safetensors.torch import load_file

    state = model.state_dict()
    keys = _validated_published_key_map(state)
    dit = {}
    for path in sorted(root.glob("diffusion_pytorch_model*.safetensors")):
        shard = load_file(str(path), device="cpu")
        if dit.keys() & shard.keys():
            raise ValueError(f"Duplicate Wan weights in {path}")
        dit.update(shard)
    if not dit:
        raise FileNotFoundError(f"No Wan2.2 DiT shards in {root}")
    vae = torch.load(root / "Wan2.2_VAE.pth", map_location="cpu", weights_only=True)
    _check_keys({k.removeprefix("vae.model.") for k in keys if k.startswith("vae.")}, set(vae), "Wan VAE")
    sources = (_wan_source(k) for k in keys if k.startswith("core."))
    required = {k for k in sources if k is not None}
    # Only known Wan text, cross-attention and norm3 parameters are discarded.
    unused = {k.replace(".self_attn.", ".cross_attn.") for k in required if ".self_attn." in k}
    unused.update(k.replace("time_embedding.", "text_embedding.") for k in required if k.startswith("time_embedding."))
    unused.update(k.removesuffix("modulation") + "norm3." + suffix
                  for k in required if k.startswith("blocks.") and k.endswith(".modulation")
                  for suffix in ("weight", "bias"))
    _check_keys(required, dit.keys() - unused, "Wan DiT")
    tensors = {}
    for name, key in keys.items():
        target = state[key]
        source = _wan_source(name)
        if source is None:
            zero = name.startswith(("core.action_head.head.", "core.video_identity.camera."))
            value = torch.zeros_like(target) if zero else target
        else:
            value = (vae if name.startswith("vae.") else dit)[source]
            if not value.is_floating_point():
                raise ValueError(f"Wan {source} requires floating point weights")
            if name.startswith("core.action_") or ".action_" in name:
                value = _resize_action(value.bfloat16(), target)
        if value.shape != target.shape:
            raise ValueError(f"Wan {source}: expected {target.shape}, got {value.shape}")
        # The Wan pipeline materializes BF16 parameters before promoting to FP32 masters.
        tensors[key] = value.bfloat16()
    model.load_state_dict(tensors, strict=True)


def load_vap_checkpoint(model: nn.Module, path: str | Path) -> None:
    """Accept a published VAP file, its directory, or a Wan2.2 TI2V directory."""
    source = Path(path).expanduser()
    if source.is_dir():
        published = source / "model.safetensors"
        if not published.is_file():
            _load_wan(model, source)
            return
        source = published
    _load_published(model, source)

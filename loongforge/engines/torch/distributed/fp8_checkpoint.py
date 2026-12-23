# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""TE E4M3 128x128 primary-weight checkpoint codec (no TE dependency).

The wire format matches the deployed 12_2 donor: ``.fp8_data`` plus
``.fp8_scale_inv`` and optional ``loongforge_fp8_params`` safetensors metadata.
Unpacking stays on the input device; it never selects or initializes CUDA.
"""

import json
from pathlib import Path

import torch

FP8_DATA_SUFFIX = ".fp8_data"
FP8_SCALE_SUFFIX = ".fp8_scale_inv"
FP8_META_KEY = "loongforge_fp8_params"
_BLOCK = 128


def is_fp8_blockwise_tensor(tensor) -> bool:
    return type(tensor).__name__ == "Float8BlockwiseQTensor"


def packed_parameter_names(state_dict) -> set[str]:
    return {k[:-len(FP8_DATA_SUFFIX)] for k in state_dict if k.endswith(FP8_DATA_SUFFIX)}


def _validate_layout(data, scale, block=_BLOCK):
    if block != _BLOCK:
        raise ValueError(f"Unsupported FP8 block size: {block!r}")
    if data.ndim != 2 or data.dtype != torch.float8_e4m3fn:
        raise ValueError("FP8 data must be a 2D float8_e4m3fn tensor")
    if not data.is_contiguous() or scale.ndim != 2 or scale.dtype != torch.float32:
        raise ValueError("Unsupported FP8 data/scale layout or scale dtype")
    rows, cols = data.shape
    if rows <= 0 or cols <= 0:
        raise ValueError("Empty FP8 weights are unsupported")
    nr, nc = -(-rows // block), -(-cols // block)
    if scale.shape[0] < nr or scale.shape[1] < nc:
        raise ValueError("FP8 scale grid is too small for the weight")
    if scale.device != data.device:
        raise ValueError("FP8 data and scales must be on the same device")
    active = scale[:nr, :nc]
    if not bool(torch.all(torch.isfinite(active) & (active > 0))):
        raise ValueError("FP8 inverse scales must be finite and positive")
    # Exact bf16 reconstruction requires power-of-two scales.
    mantissa, _ = torch.frexp(active)
    if not bool(torch.all(mantissa == 0.5)):
        raise ValueError("FP8 inverse scales must be powers of two")
    if not bool(torch.all(torch.isfinite(data.float()))):
        raise ValueError("FP8 data contains non-finite values")


def _pack_buffers(value):
    data = getattr(value, "_rowwise_data", None)
    scale = getattr(value, "_rowwise_scale_inv", None)
    if (
        data is None or scale is None or value.dim() != 2
        or not getattr(value, "_is_2D_scaled", False)
        or "E4M3" not in str(getattr(value, "_fp8_dtype", ""))
        or tuple(data.shape) != tuple(value.shape)
        or data.dtype not in (torch.uint8, torch.float8_e4m3fn)
    ):
        raise ValueError("Unsupported FP8 primary-weight format/layout (requires 2D E4M3)")
    data = data.detach().view(torch.float8_e4m3fn)
    scale = scale.detach()
    _validate_layout(data, scale)
    return data, scale


def pack_fp8_state_dict(state_dict) -> tuple[dict, dict]:
    packed, info = {}, {}
    for name, value in state_dict.items():
        if name.endswith((FP8_DATA_SUFFIX, FP8_SCALE_SUFFIX)):
            raise ValueError(f"Reserved FP8 checkpoint key: {name}")
        if is_fp8_blockwise_tensor(value):
            try:
                data, scale = _pack_buffers(value)
            except ValueError as exc:
                raise ValueError(f"Cannot pack FP8 weight {name}: {exc}") from exc
            packed[name + FP8_DATA_SUFFIX] = data
            packed[name + FP8_SCALE_SUFFIX] = scale
            info[name] = {"shape": list(value.shape), "block": _BLOCK, "dtype": "e4m3"}
        elif type(value).__name__.startswith(("Float8", "MXFP8")):
            raise ValueError(f"Unsupported FP8 primary-weight tensor: {name} ({type(value).__name__})")
        else:
            packed[name] = value
    return packed, info


def dequantize_blockwise_2d(data, scale_inv, dtype=torch.bfloat16, block=_BLOCK):
    _validate_layout(data, scale_inv, block)
    rows, cols = data.shape
    scale = scale_inv[: -(-rows // block), : -(-cols // block)]
    scale = scale.repeat_interleave(block, 0)[:rows]
    scale = scale.repeat_interleave(block, 1)[:, :cols]
    dense = data.float() * scale
    result = dense.to(dtype)
    if not torch.equal(result.float(), dense):
        raise ValueError(f"FP8 values are not exactly representable in {dtype}")
    return result


def unpack_fp8_state_dict(state_dict, dtype=torch.bfloat16, metadata=None):
    names = packed_parameter_names(state_dict)
    scale_names = {k[:-len(FP8_SCALE_SUFFIX)] for k in state_dict if k.endswith(FP8_SCALE_SUFFIX)}
    if names != scale_names:
        raise ValueError(
            f"FP8 missing scales: {sorted(names - scale_names)}; "
            f"orphan scales: {sorted(scale_names - names)}"
        )
    if names.intersection(state_dict):
        raise ValueError(f"Dense/packed FP8 collision: {sorted(names.intersection(state_dict))}")
    if metadata is not None:
        info = metadata.get(FP8_META_KEY)
        if info is not None:
            info = json.loads(info) if isinstance(info, str) else info
            if not isinstance(info, dict) or set(info) != names:
                raise ValueError("FP8 metadata does not match packed checkpoint keys")
            for name, entry in info.items():
                if (
                    not isinstance(entry, dict) or entry.get("block") != _BLOCK
                    or entry.get("dtype") != "e4m3"
                    or entry.get("shape") != list(state_dict[name + FP8_DATA_SUFFIX].shape)
                ):
                    raise ValueError(f"Unsupported or inconsistent FP8 metadata: {name}")
    if not names:
        return state_dict
    out = {k: v for k, v in state_dict.items() if not k.endswith((FP8_DATA_SUFFIX, FP8_SCALE_SUFFIX))}
    for name in sorted(names):
        out[name] = dequantize_blockwise_2d(
            state_dict[name + FP8_DATA_SUFFIX], state_dict[name + FP8_SCALE_SUFFIX], dtype=dtype
        )
    return out


def read_checkpoint_state(path, device=None) -> tuple[dict, set[str]]:
    """Read single-file or sharded safetensors/PT; reject duplicate shard keys."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    path = Path(path)
    location = str(device) if device is not None else "cpu"
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.exists():
            with index.open(encoding="utf-8") as stream:
                weight_map = json.load(stream)["weight_map"]
            state, metadata_info = {}, {}
            for shard in sorted(set(weight_map.values())):
                shard_path = path / shard
                values = load_file(str(shard_path), device=location)
                overlap = state.keys() & values.keys()
                if overlap:
                    raise ValueError(f"Checkpoint shard key collision: {sorted(overlap)}")
                state.update(values)
                with safe_open(str(shard_path), framework="pt", device=location) as stream:
                    meta = stream.metadata() or {}
                if FP8_META_KEY in meta:
                    entries = json.loads(meta[FP8_META_KEY])
                    if metadata_info.keys() & entries.keys():
                        raise ValueError("FP8 shard metadata collision")
                    metadata_info.update(entries)
            if set(state) != set(weight_map):
                raise ValueError("Checkpoint index does not match shard tensor keys")
            metadata = {FP8_META_KEY: metadata_info} if metadata_info else None
        else:
            for filename in ("model.safetensors", "pytorch_model.pt"):
                if (path / filename).exists():
                    return read_checkpoint_state(path / filename, device=device)
            raise FileNotFoundError(f"No single-file checkpoint weights in {path}")
    elif path.suffix == ".safetensors":
        state = load_file(str(path), device=location)
        with safe_open(str(path), framework="pt", device=location) as stream:
            metadata = stream.metadata()
    else:
        state = torch.load(path, map_location=location, weights_only=True)
        metadata = None
    names = packed_parameter_names(state)
    return unpack_fp8_state_dict(state, metadata=metadata), names


def insert_mapped_tensor(mapped, target, value, source):
    """Never silently overwrite a key after model-specific prefix normalization."""
    if target in mapped:
        raise RuntimeError(f"Checkpoint key mapping collision: {source!r} -> {target!r}")
    mapped[target] = value

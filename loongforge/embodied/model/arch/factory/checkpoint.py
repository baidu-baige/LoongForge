# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``SplitCheckpointMixin``: warm start from per-stream checkpoint files.

``ArchModelBase.load_pretrained`` takes one path and runs it through
``transfer``. A model whose legacy weights are several files (one per stream)
cannot name them with one path, so this mixin adds the split branch and keeps
the single-file branch as the fallback. It is driven by class attributes only:

``split_sources``
    ``stream -> (config field, payload subkey)``. The config field holds the
    path of that stream's file; the subkey is the dict entry inside it that
    holds the state dict, and is also how a single ``path`` is recognised as
    one half of the split.
``split_transfer``
    ``fn(*states) -> core state dict``, one state per stream in
    ``split_sources`` order.
``preserved_module_paths``
    Core module prefixes no split file carries (e.g. freshly initialised
    projections). Their values come from ``preserved_source_field`` when that
    config field is set, else from the constructor.
``preserved_source_field``
    Config field naming the file that supplies the preserved tensors.

Use it in front of the family base, ``class M(SplitCheckpointMixin, Family)``,
so its ``load_pretrained`` / ``from_pretrained`` win the MRO.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Tuple

import torch

from .base import RenameRules, remap_state_dict

__all__ = ["SplitCheckpointMixin", "load_sharded_safetensors_remapped"]
logger = logging.getLogger(__name__)


class SplitCheckpointMixin:
    """Split per-stream warm start for an ``ArchModelBase`` subclass."""

    split_sources: Mapping[str, Tuple[str, str]] = {}
    split_transfer: Optional[Callable[..., Dict[str, Any]]] = None
    preserved_module_paths: Tuple[str, ...] = ()
    preserved_source_field: Optional[str] = None

    @classmethod
    def from_pretrained(cls, cfg):
        """Build, then load the split pair when the config names any file."""
        model = super().from_pretrained(cfg)
        fields = [field for field, _ in cls.split_sources.values()]
        if cls.preserved_source_field is not None:
            fields.append(cls.preserved_source_field)
        if any(getattr(cfg, field, None) for field in fields):
            model.load_pretrained()
        return model

    def _detect_split(self, payload: Any) -> Optional[str]:
        """The stream whose split file ``payload`` is, or ``None``."""
        if not isinstance(payload, dict):
            return None
        for stream, (_, subkey) in self.split_sources.items():
            if subkey in payload:
                return stream
        return None

    def _resolve_paths(self, path: Optional[str],
                       stream: Optional[str]) -> Dict[str, str]:
        """One path per split stream: the given one, the rest from config."""
        paths = {s: getattr(self.config, field, None)
                 for s, (field, _) in self.split_sources.items()}
        if stream is not None:
            paths[stream] = path
        missing = sorted(s for s, p in paths.items() if not p)
        if missing:
            raise ValueError(
                f"Split initialization requires a checkpoint for every "
                f"stream; missing {missing} (config fields "
                f"{[self.split_sources[s][0] for s in missing]})")
        return paths

    def _preserved_state(self) -> Dict[str, Any]:
        """Tensors under ``preserved_module_paths``, from file or constructor."""
        source = (None if self.preserved_source_field is None
                  else getattr(self.config, self.preserved_source_field, None))
        if source:
            state = torch.load(source, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            return dict(state)
        return {key: value for key, value in self.core.state_dict().items()
                if any(key.startswith(f"{prefix}.")
                       for prefix in self.preserved_module_paths)}

    def load_pretrained(self, path: Optional[str] = None,
                        device: Any = None) -> Optional[int]:
        """Load the split per-stream files, or one full checkpoint.

        ================  ==========================  ======================
        ``path``          source of the other files   loads
        ================  ==========================  ======================
        ``None``          ``config`` (all of them)    split
        one split file    ``config``                  split
        full checkpoint   --                          ``transfer(payload)``
        ================  ==========================  ======================

        The trainer's ``load_pretrained(path, device)`` call is unchanged.

        Returns:
            The full checkpoint's ``step``; ``None`` for a split load, since
            source pretraining progress is not optimizer resume progress.
        """
        payload = None if path is None else torch.load(
            path, map_location="cpu", mmap=True, weights_only=True)
        stream = self._detect_split(payload)
        if path is not None and stream is None:
            self.core.load_state_dict(self.transfer(payload), strict=True)
            step = payload.get("step") if isinstance(payload, dict) else None
        else:
            states = {}
            for name, file in self._resolve_paths(path, stream).items():
                subkey = self.split_sources[name][1]
                states[name] = torch.load(
                    file, map_location="cpu", weights_only=True)[subkey]
            state = self.split_transfer(*states.values())
            state.update(self._preserved_state())
            self.core.load_state_dict(state, strict=True)
            logger.info("[arch] loaded split initialization: %s", {
                name: len(value) for name, value in states.items()})
            step = None
        if device is not None:
            self.to(device)
        return step if type(step) is int else None


def _resolve_safetensors_dir(path: str) -> Path:
    root = Path(path).expanduser().resolve()
    transformer = root / "transformer"
    return transformer if transformer.is_dir() else root


def _read_safetensors_index(directory: Path) -> Tuple[Path, Dict[str, str]]:
    indexes = sorted(directory.glob("*.safetensors.index.json"))
    if len(indexes) != 1:
        raise FileNotFoundError(
            f"Expected one sharded safetensors index in {directory}, "
            f"found {len(indexes)}"
        )
    with indexes[0].open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    weight_map = payload.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid or empty weight_map in {indexes[0]}")
    return indexes[0], weight_map


def load_sharded_safetensors_remapped(
    module: torch.nn.Module,
    path: str,
    rules: RenameRules,
    *,
    drop: Iterable[str] = (),
    optional_drop: Iterable[str] = (),
) -> Dict[str, Any]:
    """Stream a sharded safetensors directory into ``module`` via ``rules``.

    Applies the same strict key-mapping discipline as ``remap_state_dict``
    without materializing a full 20 GB state dict in host RAM:

    1. Remap every key in the index ``weight_map`` up front using
       ``remap_state_dict`` (with ``drop`` plus whichever ``optional_drop``
       prefixes are present), catching unmapped keys, collisions, and stale
       mandatory drops before touching shard tensors.
    2. Stream each shard via ``safetensors.safe_open`` and copy every mapped
       tensor directly into ``module``'s matching parameter/buffer, checking
       shapes strictly.
    3. Raise ``RuntimeError`` on any missing, unexpected, or shape-mismatched
       tensor so a warm start can never silently leave weights uninitialized.

    Args:
        module: Target ``nn.Module`` (typically ``model.core``).
        path: Directory containing ``*.safetensors.index.json`` or a parent
            directory with a ``transformer/`` subfolder.
        rules: Ordered ``(pattern, replacement)`` rules passed to
            ``remap_state_dict``.
        drop: Mandatory key prefixes to discard (must match at least one key).
        optional_drop: Key prefixes discarded when present, ignored when absent
            (e.g. legacy redundant keys that only some checkpoints carry).

    Returns:
        Report dict with ``checkpoint``, ``index``, ``loaded_count``, and
        ``dropped_optional``.
    """
    from safetensors import safe_open

    directory = _resolve_safetensors_dir(path)
    index_path, weight_map = _read_safetensors_index(directory)

    active_optional = tuple(
        prefix for prefix in optional_drop
        if any(key.startswith(prefix) for key in weight_map)
    )
    # TE RMSNorm's ``_extra_state`` suffix has no counterpart in pure-PyTorch
    # arch RMSNorm modules; drop those keys before remapping.
    key_placeholders = {
        key: key for key in weight_map if not key.endswith("._extra_state")
    }
    # ``remapped`` maps target_name -> source_name.
    remapped = remap_state_dict(
        key_placeholders, rules, drop=tuple(drop) + active_optional
    )
    source_to_target = {src: dst for dst, src in remapped.items()}

    persistent_names = set(module.state_dict().keys())
    expected = {
        name: tensor
        for name, tensor in {
            **dict(module.named_parameters()),
            **dict(module.named_buffers()),
        }.items()
        if name in persistent_names
    }

    unexpected = sorted(set(remapped) - set(expected))
    missing_from_index = sorted(set(expected) - set(remapped))
    if unexpected or missing_from_index:
        raise RuntimeError(
            f"Sharded safetensors checkpoint mismatch against {type(module).__name__}: "
            f"missing={missing_from_index[:20]} (total {len(missing_from_index)}), "
            f"unexpected={unexpected[:20]} (total {len(unexpected)})"
        )

    shard_sources: Dict[str, list[str]] = defaultdict(list)
    for src, shard_name in weight_map.items():
        if src in source_to_target:
            shard_sources[shard_name].append(src)

    loaded: set[str] = set()
    shape_mismatch: list[Dict[str, Any]] = []
    with torch.no_grad():
        for shard_name, src_names in sorted(shard_sources.items()):
            shard_path = directory / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint shard listed by index is missing: {shard_path}"
                )
            with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
                for src in src_names:
                    dst = source_to_target[src]
                    target_tensor = expected[dst]
                    tensor = shard.get_tensor(src)
                    if tuple(tensor.shape) != tuple(target_tensor.shape):
                        shape_mismatch.append({
                            "source": src,
                            "target": dst,
                            "checkpoint": list(tensor.shape),
                            "model": list(target_tensor.shape),
                        })
                        del tensor
                        continue
                    target_tensor.copy_(
                        tensor.to(device=target_tensor.device,
                                  dtype=target_tensor.dtype)
                    )
                    loaded.add(dst)
                    del tensor

    missing = sorted(set(expected) - loaded)
    if missing or shape_mismatch:
        raise RuntimeError(
            f"Sharded safetensors load failed for {type(module).__name__}: "
            f"missing={missing[:20]}, shape_mismatch={shape_mismatch[:20]}"
        )
    logger.info(
        "[arch] streamed %d tensors from %s (optional_dropped=%s)",
        len(loaded), directory, list(active_optional),
    )
    return {
        "checkpoint": str(directory),
        "index": str(index_path),
        "loaded_count": len(loaded),
        "dropped_optional": list(active_optional),
    }

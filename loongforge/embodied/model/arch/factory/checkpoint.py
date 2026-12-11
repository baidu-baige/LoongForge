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

import logging
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch

__all__ = ["SplitCheckpointMixin"]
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
            self.core.load_state_dict(self.transfer(payload, target_spec=self.spec), strict=True)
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

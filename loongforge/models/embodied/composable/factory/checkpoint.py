# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``SplitCheckpointMixin``: warm start from per-stream checkpoint files.

``ArchModelBase.load_pretrained`` takes one path and runs it through
``transfer``. A model whose legacy weights are several files (one per stream)
cannot name them with one path, so this mixin adds the split branch and keeps
the single-file branch as the fallback. The model class declares the payload
layout and the config declares where the files are:

``split_sources``
    ``stream -> payload subkey``: the dict entry inside that stream's file
    that holds the state dict. It is also how a single ``path`` is recognised
    as one half of the split.
``split_transfer``
    ``fn(*states) -> core state dict``, one state per stream in
    ``split_sources`` order.
``preserved_module_paths``
    Core module prefixes no split file carries (e.g. freshly initialised
    projections). Their values come from the config's
    ``preserved_checkpoint()`` file when it names one, else from the
    constructor.

The model's ``config_cls`` implements ``SplitCheckpointConfig``: its
``split_checkpoint_paths()`` returns one path (or ``None``) per stream of
``split_sources``.

Use it in front of the family base, ``class M(SplitCheckpointMixin, Family)``,
so its ``load_pretrained`` / ``from_pretrained`` win the MRO.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Tuple

import torch

__all__ = ["SplitCheckpointConfig", "SplitCheckpointMixin"]
logger = logging.getLogger(__name__)


class SplitCheckpointConfig(Protocol):
    """What ``SplitCheckpointMixin`` reads off the model's config."""

    def split_checkpoint_paths(self) -> Mapping[str, Optional[str]]:
        """``stream -> file``, ``None`` for a stream with no file configured."""

    def preserved_checkpoint(self) -> Optional[str]:
        """File supplying the ``preserved_module_paths`` tensors, or ``None``."""


class SplitCheckpointMixin:
    """Split per-stream warm start for an ``ArchModelBase`` subclass."""

    split_sources: Mapping[str, str] = {}
    split_transfer: Optional[Callable[..., Dict[str, Any]]] = None
    preserved_module_paths: Tuple[str, ...] = ()

    @classmethod
    def from_pretrained(cls, cfg: SplitCheckpointConfig):
        """Build, then load the split pair when the config names any file."""
        model = super().from_pretrained(cfg)
        if any(model._config_paths().values()) or cfg.preserved_checkpoint():
            model.load_pretrained()
        return model

    def _config_paths(self) -> Dict[str, Optional[str]]:
        """The config's per-stream files, checked against ``split_sources``.

        Raises:
            TypeError: The config names a different set of streams.
        """
        paths = dict(self.config.split_checkpoint_paths())
        if set(paths) != set(self.split_sources):
            raise TypeError(
                f"{type(self.config).__name__}.split_checkpoint_paths() "
                f"returns streams {sorted(paths)}, but "
                f"{type(self).__name__}.split_sources declares "
                f"{sorted(self.split_sources)}")
        return paths

    def _detect_split(self, payload: Any) -> Optional[str]:
        """The stream whose split file ``payload`` is, or ``None``."""
        if not isinstance(payload, dict):
            return None
        for stream, subkey in self.split_sources.items():
            if subkey in payload:
                return stream
        return None

    def _resolve_paths(self, path: Optional[str],
                       stream: Optional[str]) -> Dict[str, str]:
        """One path per split stream: the given one, the rest from config."""
        paths = self._config_paths()
        if stream is not None:
            paths[stream] = path
        missing = sorted(s for s, p in paths.items() if not p)
        if missing:
            raise ValueError(
                f"Split initialization requires a checkpoint for every "
                f"stream; missing {missing} (see "
                f"{type(self.config).__name__}.split_checkpoint_paths)")
        return {s: paths[s] for s in self.split_sources if paths[s] is not None}

    def _preserved_state(self) -> Dict[str, Any]:
        """Tensors under ``preserved_module_paths``, from file or constructor."""
        source = self.config.preserved_checkpoint()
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
        full checkpoint   --                          ``transfer`` with target spec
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
                subkey = self.split_sources[name]
                part = payload if name == stream else torch.load(file, map_location="cpu", weights_only=True)
                states[name] = part[subkey]
            state = self.split_transfer(*states.values())
            state.update(self._preserved_state())
            self.core.load_state_dict(state, strict=True)
            logger.info("[composable] loaded split initialization: %s", {
                name: len(value) for name, value in states.items()})
            step = None
        if device is not None:
            self.to(device)
        return step if type(step) is int else None

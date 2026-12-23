# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional batch forwarding declarations for world-model hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import dtype

__all__ = ["BatchInputs", "DeclaresBatchInputs"]

BatchInputs = tuple[tuple[str, dtype | None], ...]


class DeclaresBatchInputs(ABC):
    """Opt in to forwarding extra sample keys into the encoded batch."""

    __slots__ = ()

    @property
    @abstractmethod
    def batch_inputs(self) -> BatchInputs:
        """Ordered (key, dtype) pairs. None forwards the value unchanged."""
        ...

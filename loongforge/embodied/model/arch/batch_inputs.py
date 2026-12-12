# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional batch forwarding declarations for world-model hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, ParamSpec, TypeVar

from torch import dtype

__all__ = ["BatchInputHook", "BatchInputs", "DeclaresBatchInputs"]

_P = ParamSpec("_P")
_R = TypeVar("_R")
BatchInputs = tuple[tuple[str, dtype | None], ...]


class DeclaresBatchInputs(ABC):
    """Opt in to forwarding extra sample keys into the encoded batch."""

    @property
    @abstractmethod
    def batch_inputs(self) -> BatchInputs:
        """Ordered (key, dtype) pairs. None forwards the value unchanged."""
        ...


@dataclass(frozen=True)
class BatchInputHook(DeclaresBatchInputs, Generic[_P, _R]):
    """Attach a batch input declaration to a callable."""

    hook: Callable[_P, _R]
    inputs: BatchInputs

    @property
    def batch_inputs(self) -> BatchInputs:
        return self.inputs

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self.hook(*args, **kwargs)

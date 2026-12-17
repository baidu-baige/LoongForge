# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional batch forwarding declarations for world-model hooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Generic, ParamSpec, TypeVar

from torch import dtype

__all__ = ["BatchInputHook", "BatchInputs", "DeclaresBatchInputs", "unwrap_batch_hook"]

_P = ParamSpec("_P")
_R = TypeVar("_R")
BatchInputs = tuple[tuple[str, dtype | None], ...]


class DeclaresBatchInputs(ABC):
    """Opt in to forwarding extra sample keys into the encoded batch."""

    __slots__ = ()

    @property
    @abstractmethod
    def batch_inputs(self) -> BatchInputs:
        """Ordered (key, dtype) pairs. None forwards the value unchanged."""
        ...


class BatchInputHook(DeclaresBatchInputs, Generic[_P, _R]):
    """Attach a batch input declaration to a callable."""

    __slots__ = ("_hook", "_inputs")

    def __init__(self, hook: Callable[_P, _R], inputs: Sequence[tuple[str, dtype | None]]) -> None:
        if not callable(hook):
            raise TypeError(f"BatchInputHook requires a callable, got {type(hook).__name__}")
        if isinstance(inputs, Mapping):
            raise TypeError("BatchInputHook requires ordered (key, dtype) pairs, not a mapping")
        self._hook = hook
        # Preserve duplicate declarations until the spec checks their dtype policies.
        self._inputs = tuple((key, policy) for key, policy in inputs)

    @property
    def hook(self) -> Callable[_P, _R]:
        return self._hook

    def __repr__(self) -> str:
        return f"BatchInputHook(hook={self._hook!r}, inputs={self._inputs!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BatchInputHook):
            return NotImplemented
        return self._hook == other._hook and self._inputs == other._inputs

    def __hash__(self) -> int:
        return hash((self._hook, self._inputs))

    @property
    def batch_inputs(self) -> BatchInputs:
        if isinstance(self.hook, DeclaresBatchInputs):
            return self.hook.batch_inputs + self._inputs
        return self._inputs

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        return self.hook(*args, **kwargs)


def unwrap_batch_hook(hook: Callable[_P, _R] | None) -> Callable[_P, _R] | None:
    """Expose the underlying callable for static checks without changing the batch contract."""
    while isinstance(hook, BatchInputHook):
        hook = hook.hook
    return hook

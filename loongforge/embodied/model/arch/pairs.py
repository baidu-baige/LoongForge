# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keyed fields of the frozen specs, stored as ``((key, value), ...)``.

A frozen dataclass field keyed by name (``TokenLayout.labels``,
``DiffusionSpec.timesteps``, ``WorldModelSpec.loss_masks`` and
``visibility``) is a tuple of pairs rather than a dict. A tuple is immutable as
it stands, so no read-only view has to be swapped in behind the frozen
dataclass's back, and the spec deep-copies and pickles. The pair order is the
declaration order, which is load-bearing for ``timesteps`` (the draw order).

``dict(pairs)`` turns a field back into a mapping where one is needed.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any, TypeVar

__all__ = ["check_pairs", "keys_of", "pairs", "value_of"]

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


def pairs(mapping: Mapping[K, V]) -> tuple[tuple[K, V], ...]:
    """The ``(key, value)`` pairs of ``mapping``, in its iteration order."""
    return tuple(mapping.items())


def check_pairs(owner: str, value: Any, value_type: type | None = None) -> None:
    """Check that ``value`` is a tuple of ``(key, value)`` pairs, keys unique.

    Args:
        owner: Field name used in the error, e.g. ``"TokenLayout.labels"``.
        value: The field value.
        value_type: Required type of every value, or ``None`` for any.

    Raises:
        TypeError: ``value`` is not a tuple of pairs (a dict included), or a
            value is not a ``value_type``.
        ValueError: A key appears twice.
    """
    if not isinstance(value, tuple) or not all(
            isinstance(pair, tuple) and len(pair) == 2 for pair in value):
        raise TypeError(
            f"{owner} must be a tuple of (key, value) pairs, got "
            f"{type(value).__name__}; build it with pairs({{...}})")
    keys = [key for key, _ in value]
    duplicates = sorted({str(key) for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"{owner} has duplicate keys {duplicates}")
    if value_type is not None:
        for key, item in value:
            if not isinstance(item, value_type):
                raise TypeError(
                    f"{owner}[{key!r}] must be a {value_type.__name__}, "
                    f"got {type(item).__name__}")


def keys_of(value: tuple[tuple[K, V], ...]) -> tuple[K, ...]:
    """The keys of a pair tuple, in order."""
    return tuple(key for key, _ in value)


def value_of(value: tuple[tuple[K, V], ...], key: K,
             default: V | None = None) -> V | None:
    """The value paired with ``key``, or ``default`` when there is none."""
    for candidate, item in value:
        if candidate == key:
            return item
    return default

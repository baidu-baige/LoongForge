# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Config layer: ``Spec`` / ``build`` / provider registry / ``ArchSpec``.

``core`` is the root of the dependency graph (it imports nothing from ``composable``),
so it is imported eagerly here. ``arch`` goes the other way: it depends on every
module in L0-L4, and those modules in turn import ``Spec`` from this package.
``arch`` is therefore exported lazily through PEP 562 ``__getattr__``:
``composable.spec.ArchSpec`` still resolves, but ``import composable.spec.core`` does
not drag ``arch`` in and create an import cycle.
``pairs`` and ``batch_inputs`` are leaves like ``core`` and are imported by
their submodule path; every layer may depend on them.
This is the only place in the tree that uses this trick; do not copy it into
other ``__init__`` files.
"""

from __future__ import annotations

from typing import Any

from .core import (
    Spec, build, get_provider, provider_names, register_provider,
)

__all__ = [
    "Spec", "build", "register_provider", "get_provider", "provider_names",
    "ArchSpec", "build_arch_spec",
]

_LAZY = {"ArchSpec", "build_arch_spec"}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from . import arch

        return getattr(arch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)

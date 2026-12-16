# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Typed dataset-capability descriptors for InternW0-Delta data pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class InternW0DatasetCapabilities:
    """Typed capability flags attached to InternW0-Delta datasets."""

    is_prepared: bool = False
    prefer_rank_batch_sampling: bool = False
    prefer_sequential_indices: bool = False
    mixture: Any = None


@runtime_checkable
class EpochAwareDataset(Protocol):
    """Dataset protocol supporting epoch notifications from samplers."""

    def set_epoch(self, epoch: int) -> None: ...


@runtime_checkable
class InternW0CapableDataset(Protocol):
    """Dataset protocol exposing typed InternW0 capability metadata."""

    internw0_capabilities: InternW0DatasetCapabilities


def get_internw0_capabilities(dataset: object) -> InternW0DatasetCapabilities:
    """Resolve typed InternW0 dataset capabilities (defaults when undeclared)."""
    if isinstance(dataset, InternW0CapableDataset) and isinstance(
        dataset.internw0_capabilities, InternW0DatasetCapabilities
    ):
        return dataset.internw0_capabilities
    return InternW0DatasetCapabilities()

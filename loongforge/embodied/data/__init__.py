# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Public API for LoongForge embodied data loading."""

from typing import TYPE_CHECKING

from loongforge.embodied.data.datasets.transforms.collator import (
    BasePreprocessor,
    PreparedBatch,
)

if TYPE_CHECKING:
    from loongforge.embodied.data.dataloader import build_dataloader

__all__ = [
    "build_dataloader",
    "BasePreprocessor",
    "PreparedBatch",
]


def __getattr__(name: str):
    if name == "build_dataloader":
        from loongforge.embodied.data.dataloader import build_dataloader

        return build_dataloader
    raise AttributeError(name)

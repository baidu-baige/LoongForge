# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dataset implementations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loongforge.embodied.data.datasets.lerobot_dataset import (
        LeRobotV2Dataset,
        LeRobotV3Dataset,
        MultiLeRobotV3Dataset,
        StreamingLeRobotV3Dataset,
    )

__all__ = [
    "LeRobotV2Dataset",
    "LeRobotV3Dataset",
    "MultiLeRobotV3Dataset",
    "StreamingLeRobotV3Dataset",
]


def __getattr__(name: str):
    if name in __all__:
        from . import lerobot_dataset

        return getattr(lerobot_dataset, name)
    raise AttributeError(name)

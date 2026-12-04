# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Which layouts the loop may learn from (dev) and which only judge the final program (holdout)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


def parse_layouts(text: str) -> List[int]:
    """'0-2,5' -> [0, 1, 2, 5]; '' -> []."""
    values: List[int] = []
    for part in (text or "").split(","):
        part = part.strip()
        if "-" in part:
            low, high = part.split("-")
            values.extend(range(int(low), int(high) + 1))
        elif part:
            values.append(int(part))
    return sorted(set(values))


def format_layouts(layouts: List[int]) -> str:
    """[0, 1, 2, 5] -> '0,1,2,5' (the form ``run.py --episodes`` takes)."""
    return ",".join(str(i) for i in layouts)


@dataclass(frozen=True)
class Split:
    """Layout indices of one task.

    ``dev`` results and failure material are shown to the model that rewrites
    the program; ``holdout`` layouts are never shown and only score the final
    program.
    """

    dev: List[int]
    holdout: List[int]


def make_split(dev: str, holdout: str = "") -> Split:
    """Build a split from two range strings; the two sets must not overlap."""
    split = Split(parse_layouts(dev), parse_layouts(holdout))
    if not split.dev:
        raise ValueError("the dev split is empty")
    overlap = sorted(set(split.dev) & set(split.holdout))
    if overlap:
        raise ValueError(f"layouts {overlap} are in both dev and holdout")
    return split

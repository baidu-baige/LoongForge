# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FastWAM on arch: the ``--model-name fastwam`` entry.

The legacy implementation keeps its own key, ``legacy_fastwam``. Everything else
is the shared family: the streams, visibility and loss table come from this
package's ``spec.py``, the batch path and towers from ``DualStreamWanBase``,
and the checkpoint rename table from ``transfer.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..families import DualStreamWanConfig

__all__ = ["FastwamConfig"]


@dataclass(frozen=True)
class FastwamConfig(DualStreamWanConfig):
    """``--model-name fastwam``: FastWAM's arch entry.

    Attributes:
        inference_steps: Euler steps declared for the action stream at eval
            time. A declaration only; ``WorldModel.sample`` is not implemented.
        action_width: Packed action dimension, which is both the action stream's
            entry width and the ``action_flow`` head's output width.
        proprio_dim: Raw proprioception width, or ``None`` to drop the condition
            entirely. ``None`` is meaningful and must reach the provider, which
            is why ``provider_kwargs`` is overridden below.
    """

    model_type: str = "fastwam"
    inference_steps: Optional[int] = None
    action_width: Optional[int] = None
    proprio_dim: Optional[int] = 8

    def provider_kwargs(self) -> dict:
        """Forward the three provider arguments, keeping ``proprio_dim=None``.

        ``ArchModelConfig.provider_kwargs`` drops every ``None``, which would
        turn ``proprio_dim=None`` into the provider's default 8 and build a
        proprio encoder the checkpoint has no weights for. ``inference_steps``
        and ``action_width`` follow the base rule instead: an unset one keeps
        the provider's own default as its single source.
        """
        kwargs: dict = {"proprio_dim": self.proprio_dim}
        for name in ("inference_steps", "action_width"):
            value = getattr(self, name)
            if value is not None:
                kwargs[name] = value
        return kwargs

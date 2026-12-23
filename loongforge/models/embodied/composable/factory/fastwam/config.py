# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FastWAM on composable, registered as ``fastwam_composable``.

``--model-name fastwam`` with a ``--config-file`` under a ``composable/``
directory selects it; the same name without it selects the legacy
implementation, whose key stays ``fastwam``. Everything else is the shared
family: the streams, visibility and loss table come from this
package's ``spec.py``, the batch path and towers from ``VideoStreamFamilyBase``,
and the checkpoint rename table from ``transfer.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..families import VideoStreamFamilyConfig

__all__ = ["FastwamConfig"]


@dataclass(frozen=True)
class FastwamConfig(VideoStreamFamilyConfig):
    """FastWAM's composable config (``model_type = fastwam_composable``).

    Attributes:
        inference_steps: Euler steps declared for the action stream at eval
            time. A declaration only; ``WorldModel.sample`` is not implemented.
        action_width: Packed action dimension, which is both the action stream's
            entry width and the ``action_flow`` head's output width.
        proprio_dim: Raw proprioception width, or ``None`` to drop the condition
            entirely. ``None`` is meaningful and must reach the provider, which
            is why ``provider_kwargs`` is overridden below.
    """

    model_type: str = "fastwam_composable"
    inference_steps: Optional[int] = None
    action_width: Optional[int] = None
    proprio_dim: Optional[int] = 8

    def provider_kwargs(self) -> dict:
        """Forward the three provider arguments, keeping ``proprio_dim=None``.

        Dropping ``proprio_dim=None`` would turn it into the provider's default
        8 and build a proprio encoder the checkpoint has no weights for.
        ``inference_steps`` and ``action_width`` are dropped when unset instead,
        so the provider's own default stays their single source.
        """
        optional = {"inference_steps": self.inference_steps,
                    "action_width": self.action_width}
        return {"proprio_dim": self.proprio_dim,
                **{name: value for name, value in optional.items()
                   if value is not None}}

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""``te_rms_norm``: a ``qk_norm_cls`` backed by Transformer Engine, imported on first use."""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["te_rms_norm"]


def te_rms_norm(width: int, *, eps: float) -> nn.Module:
    """Transformer Engine ``RMSNorm`` on the current default device."""
    import transformer_engine.pytorch as te

    return te.RMSNorm(width, eps=eps, device=torch.get_default_device())

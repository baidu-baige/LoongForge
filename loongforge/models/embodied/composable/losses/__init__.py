# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 losses: loss protocols, the broadcast spec, and noise-independent loss terms (Lane C).

``diffusion`` depends on this package and never the other way round at runtime.
"""

from __future__ import annotations

from .broadcast import DEFAULT_PER_SAMPLE, BroadcastSpec
from .loss import (
    ActionDimMaskedMSE, BatchGate, CosineDistance, ElementMean, FrameDeltaTarget, FrameMean, LossMaskSpec,
    LossSpec, MaskedElementMSE, MaskedMean, MeanSquaredError, PooledMaskedMean, SampleMean,
    TokenMeanSquaredError, VideoLossMask, WeightRamp,
)
from .protocols import (
    GateInputs, LossGate, LossMaskBuilder, LossObjective, ReduceInputs, Reducer, ReducerContext,
    SpecCheckable, StreamWindowMask, TargetBuilder, TimestepWeight, TypedLossMask, WeightInputs,
)

__all__ = [
    # broadcast
    "BroadcastSpec", "DEFAULT_PER_SAMPLE",
    # protocols
    "GateInputs", "LossGate", "LossMaskBuilder", "LossObjective", "ReduceInputs", "Reducer",
    "ReducerContext", "SpecCheckable", "StreamWindowMask", "TargetBuilder", "TimestepWeight",
    "TypedLossMask", "WeightInputs",
    # loss specs and implementations
    "LossSpec", "LossMaskSpec", "VideoLossMask", "WeightRamp", "BatchGate", "FrameDeltaTarget",
    "MeanSquaredError", "TokenMeanSquaredError", "CosineDistance",
    "ActionDimMaskedMSE", "MaskedElementMSE",
    "ElementMean", "MaskedMean", "PooledMaskedMean", "SampleMean", "FrameMean",
]

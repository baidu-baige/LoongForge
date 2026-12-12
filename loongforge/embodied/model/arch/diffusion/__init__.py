# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 diffusion: timesteps, noise schedules, loss terms and inference stepping (Lane C)."""

from __future__ import annotations

from .schedule import ConstantSigma, NoiseSchedule, RectifiedFlow
from .spec import DiffusionSpec, NoiseMasker, StreamNoisingSpec
from .stepping import (EulerSampler, Sampler, SteppingGate, Trajectory,
                       UniformSteps)
from .timesteps import (
    BetaDist, Constant, LogitNormal, RngPolicy, TimestepDistribution,
    TimestepSampler, UniformShift,
)
from .loss import (BatchGate, Bsmntw, CosineDistance, FrameDeltaTarget,
                   LossMaskSpec, LossSpec, MaskedMean, MeanSquaredError,
                   TimestepThresholdGate, TokenMeanSquaredError, UniformWeight,
                   VideoLossMask, WeightRamp, check_loss_mask,
                   distributed_straight_through, sum_detached_loss_statistics,
                   unfold_frame_delta)

__all__ = [
    # loss specs and implementations (protocols: arch/loss_proto.py)
    "LossSpec", "LossMaskSpec", "VideoLossMask", "WeightRamp", "BatchGate",
    "FrameDeltaTarget",
    "MeanSquaredError", "TokenMeanSquaredError", "CosineDistance",
    "UniformWeight", "Bsmntw",
    "MaskedMean", "TimestepThresholdGate", "check_loss_mask",
    "distributed_straight_through", "sum_detached_loss_statistics",
    "unfold_frame_delta",
    # spec
    "DiffusionSpec", "NoiseMasker", "StreamNoisingSpec",
    # timesteps
    "TimestepDistribution", "TimestepSampler", "RngPolicy",
    "UniformShift", "LogitNormal", "BetaDist", "Constant",
    # schedule
    "NoiseSchedule", "RectifiedFlow", "ConstantSigma",
    # stepping
    "Trajectory", "SteppingGate", "UniformSteps", "Sampler", "EulerSampler",
]

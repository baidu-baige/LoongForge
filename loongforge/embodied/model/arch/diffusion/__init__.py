# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 diffusion: timesteps, noise schedules, loss terms and inference stepping (Lane C)."""

from __future__ import annotations

from .schedule import ConstantSigma, NoiseSchedule, RectifiedFlow
from .spec import DiffusionSpec
from .stepping import (EulerSampler, Sampler, SteppingGate, Trajectory,
                       UniformSteps)
from .timesteps import (
    BetaDist, Constant, LogitNormal, RngPolicy, TimestepDistribution,
    TimestepSampler, UniformShift,
)
from .loss import (BatchGate, Bsmntw, CosineDistance, LossMaskSpec, LossSpec,
                   MeanSquaredError, TokenMeanSquaredError, UniformWeight,
                   WeightRamp)

__all__ = [
    # loss specs and implementations (protocols: arch/loss_proto.py)
    "LossSpec", "LossMaskSpec", "WeightRamp", "BatchGate",
    "MeanSquaredError", "TokenMeanSquaredError", "CosineDistance",
    "UniformWeight", "Bsmntw",
    # spec
    "DiffusionSpec",
    # timesteps
    "TimestepDistribution", "TimestepSampler", "RngPolicy",
    "UniformShift", "LogitNormal", "BetaDist", "Constant",
    # schedule
    "NoiseSchedule", "RectifiedFlow", "ConstantSigma",
    # stepping
    "Trajectory", "SteppingGate", "UniformSteps", "Sampler", "EulerSampler",
]

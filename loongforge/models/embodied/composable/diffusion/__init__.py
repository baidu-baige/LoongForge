# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 diffusion: timesteps, noise schedules, timestep-dependent loss terms and inference stepping (Lane C)."""

from __future__ import annotations

from .loss import Bsmntw, GridWeight, TimestepThresholdGate
from .schedule import ConstantSigma, NoiseSchedule, RectifiedFlow
from .spec import DiffusionSpec, NoiseMasker, StreamNoising
from .stepping import (EulerSampler, Sampler, SteppingGate, Trajectory,
                       UniformSteps)
from .timesteps import (
    BetaDist, Constant, LogitNormal, RngPolicy, TimestepDistribution,
    TimestepSampler, UniformShift,
)

__all__ = [
    # timestep-dependent loss terms (the rest: composable/losses/)
    "Bsmntw", "GridWeight", "TimestepThresholdGate",
    # spec
    "DiffusionSpec", "NoiseMasker", "StreamNoising",
    # timesteps
    "TimestepDistribution", "TimestepSampler", "RngPolicy",
    "UniformShift", "LogitNormal", "BetaDist", "Constant",
    # schedule
    "NoiseSchedule", "RectifiedFlow", "ConstantSigma",
    # stepping
    "Trajectory", "SteppingGate", "UniformSteps", "Sampler", "EulerSampler",
]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 diffusion spec ``DiffusionSpec`` (Lane C).

One ``DiffusionSpec`` describes how a model draws timesteps, adds noise and
runs iterative inference. Supervision loss terms live on
``WorldModelSpec.losses`` (``diffusion/loss.py``, protocols in
``arch/loss_proto.py``), decoupled from diffusion so
non-diffusion and hybrid models do not carry a ``DiffusionSpec`` for their
losses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

import torch
from torch import Tensor

from ..streams.spec import StreamSpec
from .schedule import NoiseSchedule, RectifiedFlow
from .stepping import Sampler, SteppingGate
from .timesteps import TimestepSampler

__all__ = ["DiffusionSpec", "NoiseMasker", "StreamNoisingSpec"]


class NoiseMasker(Protocol):
    """Per-stream validity mask hook for ``draw()`` and ``add_noise()``.

    Returns a bool tensor broadcastable onto the stream's raw tensor (or the
    window slice ``raw[:, :, frame_start:]`` when ``frame_start`` is set), or
    ``None`` when all elements are valid. On 5-D video tensors with
    ``frame_start`` set, a frame dimension of size 1 (e.g. spatial canvas
    ``[B, 1, 1, H, W]``) always broadcasts across every frame, including
    leading ``[:frame_start]`` memory frames.
    """

    def __call__(self, batch: Mapping[str, Any], raw: Tensor) -> Tensor | None:
        ...


@dataclass(frozen=True)
class StreamNoisingSpec:
    """Declarative per-stream noising policy consumed by ``WorldModel``.

    Attributes:
        frame_start: Optional leading latent-frame index where noising and
            epsilon drawing begin. Frames ``[:frame_start]`` receive zero
            epsilon and zero target and stay clean in ``x_t`` without consuming
            RNG draws. A positive start requires a declared clean prefix
            covering these frames so they are also excluded from flow loss.
        value_mask: Optional ``NoiseMasker`` returning a bool validity mask
            broadcastable onto the stream's raw tensor (or its ``frame_start:``
            window). Masked-out elements are zeroed in clean input, epsilon,
            ``x_t`` and target.
    """

    frame_start: int | None = None
    value_mask: NoiseMasker | None = None

    def __post_init__(self) -> None:
        if self.frame_start is not None:
            if isinstance(self.frame_start, bool) or not isinstance(self.frame_start, int) or self.frame_start < 0:
                raise ValueError(
                    f"StreamNoisingSpec.frame_start must be a non-negative integer, "
                    f"got {self.frame_start!r}"
                )
        if self.value_mask is not None and not callable(self.value_mask):
            raise TypeError(
                f"StreamNoisingSpec.value_mask must be callable, "
                f"got {type(self.value_mask).__name__}"
            )

    def _masks(self, raw: Tensor, valid: Tensor | None, stream: str) -> tuple[Tensor | None, Tensor | None]:
        """Return validity for the full stream and the active window.

        A singleton frame axis covers memory too. A window-only mask leaves
        memory unchanged. Other axes follow right-aligned broadcasting.
        """
        start = self.frame_start
        if start is not None and (raw.ndim != 5 or start >= raw.shape[2]):
            raise ValueError(
                f"stream {stream!r}: StreamNoisingSpec.frame_start={start} requires "
                f"a 5-D [B,C,F,H,W] tensor with F > {start}, got {tuple(raw.shape)}")
        if valid is None:
            return None, None
        if not isinstance(valid, Tensor) or valid.dtype != torch.bool:
            raise TypeError(f"stream {stream!r}: StreamNoisingSpec.value_mask must return a bool tensor or None")
        if valid.ndim > raw.ndim:
            raise ValueError(
                f"stream {stream!r}: StreamNoisingSpec.value_mask rank {valid.ndim} "
                f"exceeds raw tensor shape {tuple(raw.shape)}")
        mask = valid.to(device=raw.device).reshape((1,) * (raw.ndim - valid.ndim) + valid.shape)
        for axis, (dim, expected) in enumerate(zip(mask.shape, raw.shape)):
            if start is not None and axis == 2:
                continue
            if dim not in (1, expected):
                raise ValueError(
                    f"stream {stream!r}: StreamNoisingSpec.value_mask shape {tuple(valid.shape)} "
                    f"is not broadcastable to {tuple(raw.shape)}")
        if start is None or mask.shape[2] == 1:
            return mask, mask
        frames = raw.shape[2]
        if mask.shape[2] == frames:
            return mask, mask[:, :, start:]
        if mask.shape[2] == frames - start:
            return None, mask
        raise ValueError(
            f"stream {stream!r}: StreamNoisingSpec.value_mask frame dim {mask.shape[2]} "
            f"must be 1, {frames}, or window length {frames - start}")

    def draw_noise(self, raw: Tensor, *, stream: str, valid_mask: Tensor | None = None) -> Tensor:
        """Draw epsilon only for active frames, preserving the original strides for a full draw."""
        _, active = self._masks(raw, valid_mask, stream)
        start = self.frame_start
        window = raw[:, :, start:].contiguous() if start else raw
        noise = torch.randn_like(window)
        if active is not None:
            noise = noise.masked_fill(~active, 0.0)
        if start:
            noise = torch.cat((torch.zeros_like(raw[:, :, :start]), noise), dim=2)
        return noise

    def add_noise(
        self, raw: Tensor, noise: Tensor, sigma: Tensor, *, stream: str, schedule: NoiseSchedule,
        clean_prefix: int = 0, valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return masked clean input, noised input, applied noise and target in raw stream shape.

        Sigma is per sample. Memory before frame_start is excluded from the schedule.
        Clean conditioning frames inside the active window still consumed a draw.
        """
        if (type(clean_prefix) is not int or clean_prefix < (self.frame_start or 0)
                or (clean_prefix and (raw.ndim != 5 or clean_prefix >= raw.shape[2]))):
            raise ValueError(
                f"stream {stream!r}: invalid clean_prefix={clean_prefix!r} for "
                f"frame_start={self.frame_start} and shape {tuple(raw.shape)}")
        if sigma.ndim != 1:
            raise ValueError(f"stream {stream!r} per-sample timestep should be [B], got {tuple(sigma.shape)}")
        if sigma.shape[0] != raw.shape[0]:
            raise ValueError(
                f"stream {stream!r} timestep batch is {sigma.shape[0]}, while the raw tensor batch is {raw.shape[0]}")
        if not isinstance(noise, Tensor) or noise.shape != raw.shape:
            actual = tuple(noise.shape) if isinstance(noise, Tensor) else type(noise).__name__
            raise ValueError(
                f"stream {stream!r}: DiffusionDraw.noise must match raw shape {tuple(raw.shape)}, got {actual}")
        full, active = self._masks(raw, valid_mask, stream)
        start = self.frame_start or 0
        clean = raw if full is None else raw.masked_fill(~full, 0.0)
        window = clean[:, :, start:] if start else clean
        eps = noise[:, :, start:] if start else noise
        if active is not None:
            if full is None:
                window = window.masked_fill(~active, 0.0)
                clean = torch.cat((clean[:, :, :start], window), dim=2)
            # External draws may contain values outside the declared mask.
            eps = eps.masked_fill(~active, 0.0)
        t = sigma.to(dtype=raw.dtype).view(-1, *([1] * (raw.ndim - 1)))
        noised = schedule.add_noise(window, eps, t)
        target = schedule.target(window, eps, t)
        if active is not None:
            noised = noised.masked_fill(~active, 0.0)
            target = target.masked_fill(~active, 0.0)
        prefix = clean_prefix - start
        if prefix > 0:
            noised = torch.cat((window[:, :, :prefix], noised[:, :, prefix:]), dim=2)
        if start:
            memory = clean[:, :, :start]
            zeros = torch.zeros_like(memory)
            noised = torch.cat((memory, noised), dim=2)
            eps = torch.cat((zeros, eps), dim=2)
            target = torch.cat((zeros, target), dim=2)
        return clean, noised, eps, target


_DEFAULT_NOISING = StreamNoisingSpec()


@dataclass(frozen=True)
class DiffusionSpec:
    """The diffusion / flow-matching process configuration.

    The keys of ``timesteps`` are **stream names**: only streams with
    ``StreamSpec.needs_timestep=True`` need an entry, and both a missing and an
    extra entry are construction-time errors (V5).

    Attributes:
        timesteps: Stream name -> timestep sampler; frozen to a read-only
            mapping at construction time.
        schedule: The forward noising process; rectified flow by default.
        sampling_gate: Which stream steps when during iterative sampling, or None.
        solver: The per-step numerical update rule, or None.
        noise_levels: Discrete noise levels, if any.
        stream_noising: Optional per-stream ``StreamNoisingSpec`` mapping;
            frozen to a read-only mapping at construction time.
    """

    timesteps: Mapping[str, TimestepSampler]
    schedule: NoiseSchedule = field(default_factory=RectifiedFlow)
    sampling_gate: SteppingGate | None = None
    solver: Sampler | None = None
    noise_levels: tuple[float, ...] = ()
    stream_noising: Mapping[str, StreamNoisingSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.sampling_gate is None) != (self.solver is None):
            raise ValueError(
                "DiffusionSpec.sampling_gate and solver must both be given or both be "
                f"omitted: got sampling_gate={self.sampling_gate!r}, solver={self.solver!r}"
            )
        if len(set(self.noise_levels)) != len(self.noise_levels):
            raise ValueError(
                f"DiffusionSpec.noise_levels has duplicate levels: "
                f"{self.noise_levels}"
            )
        if any(level < 0 for level in self.noise_levels):
            raise ValueError(
                f"DiffusionSpec.noise_levels must be non-negative: "
                f"{self.noise_levels}"
            )
        samplers = dict(self.timesteps)
        policies = dict(self.stream_noising)
        for stream, sampler in samplers.items():
            if not isinstance(sampler, TimestepSampler):
                raise TypeError(
                    f"DiffusionSpec.timesteps[{stream!r}] must be a "
                    f"TimestepSampler, got {type(sampler).__name__}"
                )
        for stream, policy in policies.items():
            if not isinstance(policy, StreamNoisingSpec):
                raise TypeError(
                    f"DiffusionSpec.stream_noising[{stream!r}] must be a "
                    f"StreamNoisingSpec, got {type(policy).__name__}"
                )
        object.__setattr__(self, "timesteps", MappingProxyType(samplers))
        object.__setattr__(self, "stream_noising", MappingProxyType(policies))

    @property
    def is_iterative(self) -> bool:
        """Whether iterative sampling is used."""
        return self.sampling_gate is not None

    @property
    def supports_noise_gate(self) -> bool:
        """Whether discrete noise levels are declared."""
        return bool(self.noise_levels)

    def noising_for(self, stream: str) -> StreamNoisingSpec:
        """Use full-stream noising for a stream without an explicit policy."""
        return self.stream_noising.get(stream, _DEFAULT_NOISING)

    def sampler_for(self, stream: str) -> TimestepSampler:
        """Return one stream's timestep sampler."""
        try:
            return self.timesteps[stream]
        except KeyError:
            raise KeyError(
                f"DiffusionSpec.timesteps has no entry for stream {stream!r}; "
                f"configured: {sorted(self.timesteps)}"
            ) from None

    def validate_against(self, streams: Sequence[StreamSpec], *, latent_frames: int | None = None) -> None:
        """Check that ``timesteps`` matches ``StreamSpec.needs_timestep`` (V5)."""
        needs = {spec.name for spec in streams if spec.needs_timestep}
        configured = set(self.timesteps)
        missing = sorted(needs - configured)
        if missing:
            raise ValueError(
                f"streams {missing} declare needs_timestep=True but have no "
                "entry in DiffusionSpec.timesteps (L3/V5). A missing entry "
                "does not degrade to zero noise, that would be a silent "
                "noise-free training run"
            )
        extra = sorted(configured - needs)
        if extra:
            raise ValueError(
                f"DiffusionSpec.timesteps configures streams {extra}, but "
                "their needs_timestep=False or they are not streams of this "
                "model at all (L3/V5)"
            )
        extra_noising = sorted(set(self.stream_noising) - configured)
        if extra_noising:
            raise ValueError(
                f"DiffusionSpec.stream_noising configures streams {extra_noising} "
                "that are not in DiffusionSpec.timesteps (L3/V5)"
            )
        streams_by_name = {spec.name: spec for spec in streams}
        for name, policy in self.stream_noising.items():
            if policy.frame_start is None:
                continue
            stream = streams_by_name[name]
            if stream.raw_ndim not in (None, 5):
                raise ValueError(
                    f"DiffusionSpec.stream_noising[{name!r}].frame_start requires a 5-D stream, "
                    f"got raw_ndim={stream.raw_ndim} (L3/V5)"
                )
            if latent_frames is not None and policy.frame_start >= latent_frames:
                raise ValueError(
                    f"DiffusionSpec.stream_noising[{name!r}].frame_start={policy.frame_start} "
                    f"must leave at least one of {latent_frames} latent frames (L3/V5)"
                )
            scope = stream.token_timestep
            if policy.frame_start and scope is None:
                raise ValueError(
                    f"DiffusionSpec.stream_noising[{name!r}].frame_start={policy.frame_start} "
                    "requires TokenTimestep.clean_prefix to exclude the clean frames from flow loss (L3/V5)")
            if scope is not None and policy.frame_start > scope.clean_prefix:
                raise ValueError(
                    f"DiffusionSpec.stream_noising[{name!r}].frame_start={policy.frame_start} "
                    f"exceeds TokenTimestep.clean_prefix={scope.clean_prefix} (L3/V5)"
                )

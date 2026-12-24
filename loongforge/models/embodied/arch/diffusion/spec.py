# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 diffusion spec ``DiffusionSpec`` (Lane C).

One ``DiffusionSpec`` describes how a model draws timesteps, adds noise and
runs iterative inference. Supervision loss terms live on
``WorldModelSpec.losses`` (the ``arch/losses/`` package), decoupled from
diffusion so
non-diffusion and hybrid models do not carry a ``DiffusionSpec`` for their
losses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch
from torch import Tensor

from ..spec.pairs import check_pairs, keys_of, value_of
from ..streams.spec import StreamSpec
from .schedule import NoiseSchedule, RectifiedFlow
from .stepping import Sampler, SteppingGate
from .timesteps import TimestepSampler

if TYPE_CHECKING:
    from ..spec.world import WorldModelSpec
    from .runtime import DiffusionDraw, DiffusionRuntime

__all__ = ["ConditionCopy", "DiffusionSpec", "JointNoising", "NoiseMasker", "StreamNoising"]


class JointNoising(Protocol):
    """A joint draw runs after sampling all streams' timesteps, before deterministic packing."""

    def validate(self, spec: WorldModelSpec, batch: Mapping[str, Any], *, training: bool) -> None: ...

    def draw(self, spec: WorldModelSpec, raw: Mapping[str, Tensor], sigma: dict[str, Tensor],
             times: dict[str, Tensor], *, training: bool, step: int) -> DiffusionDraw: ...

    def pack(self, spec: WorldModelSpec, batch: Mapping[str, Any], draw: DiffusionDraw,
             index: Tensor) -> tuple[DiffusionRuntime, Mapping[str, Any], Mapping[str, Tensor]]: ...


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
class ConditionCopy:
    """A clean-side copy of a stream fed next to its noised copy, itself noised with probability ``prob``.

    The coin is a host draw made on every step, also when ``prob`` is 0, so
    the random sequence does not depend on ``prob``. On a hit the copy's
    timesteps come from ``sampler`` and its noise is a full draw like the
    stream's; on a miss the copy is the clean stream at timestep 0.
    """

    prob: float
    sampler: TimestepSampler

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"ConditionCopy.prob must lie in [0, 1], got {self.prob}")

    def draw(self, raw: Tensor, *, axis_sizes: tuple[int, ...],
             num_train_timesteps: int) -> tuple[Tensor, Tensor, Tensor] | None:
        """Draw the coin and, on a hit, the copy's sigma, model timesteps and noise.

        Args:
            raw: The stream's raw tensor.
            axis_sizes: Sizes of the sampler's broadcast axes.
            num_train_timesteps: Schedule step count for the model timesteps.

        Returns:
            ``(sigma, model_timesteps, noise)`` on ``raw.device``, or None on a miss.
        """
        if not torch.rand(1).item() < self.prob:
            return None
        rng = self.sampler.rng
        device = torch.device("cpu") if rng.timestep_device == "cpu" else raw.device
        drawn = self.sampler.sample(int(raw.shape[0]), device=device, dtype=torch.float32, axis_sizes=axis_sizes)
        sigma, t = rng.quantize(drawn, num_train_timesteps=num_train_timesteps, sample_dtype=raw.dtype)
        return sigma.to(raw.device), t.to(raw.device), torch.randn_like(raw)


@dataclass(frozen=True)
class StreamNoising:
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
    frame_dim: int | None = None
    # Raw-tensor dim of a one-axis timestep broadcast ([B, F] sigma); None means per-sample
    condition_copy: ConditionCopy | None = None

    def __post_init__(self) -> None:
        if self.frame_dim is not None and (type(self.frame_dim) is not int or self.frame_dim < 1
                                           or self.frame_start is not None):
            raise ValueError(
                f"StreamNoising.frame_dim must be a positive dim and excludes frame_start, got "
                f"frame_dim={self.frame_dim!r} frame_start={self.frame_start!r}")
        if self.frame_start is not None:
            if isinstance(self.frame_start, bool) or not isinstance(self.frame_start, int) or self.frame_start < 0:
                raise ValueError(
                    f"StreamNoising.frame_start must be a non-negative integer, "
                    f"got {self.frame_start!r}"
                )
        if self.value_mask is not None and not callable(self.value_mask):
            raise TypeError(
                f"StreamNoising.value_mask must be callable, "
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
                f"stream {stream!r}: StreamNoising.frame_start={start} requires "
                f"a 5-D [B,C,F,H,W] tensor with F > {start}, got {tuple(raw.shape)}")
        if valid is None:
            return None, None
        if not isinstance(valid, Tensor) or valid.dtype != torch.bool:
            raise TypeError(f"stream {stream!r}: StreamNoising.value_mask must return a bool tensor or None")
        if valid.ndim > raw.ndim:
            raise ValueError(
                f"stream {stream!r}: StreamNoising.value_mask rank {valid.ndim} "
                f"exceeds raw tensor shape {tuple(raw.shape)}")
        mask = valid.to(device=raw.device).reshape((1,) * (raw.ndim - valid.ndim) + valid.shape)
        for axis, (dim, expected) in enumerate(zip(mask.shape, raw.shape)):
            if start is not None and axis == 2:
                continue
            if dim not in (1, expected):
                raise ValueError(
                    f"stream {stream!r}: StreamNoising.value_mask shape {tuple(valid.shape)} "
                    f"is not broadcastable to {tuple(raw.shape)}")
        if start is None or mask.shape[2] == 1:
            return mask, mask
        frames = raw.shape[2]
        if mask.shape[2] == frames:
            return mask, mask[:, :, start:]
        if mask.shape[2] == frames - start:
            return None, mask
        raise ValueError(
            f"stream {stream!r}: StreamNoising.value_mask frame dim {mask.shape[2]} "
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
        frames = 1 if self.frame_dim is None else raw.shape[self.frame_dim]
        if sigma.shape != ((raw.shape[0],) if self.frame_dim is None else (raw.shape[0], frames)):
            raise ValueError(
                f"stream {stream!r} timestep should be [B] or, with frame_dim, [B, F]; got {tuple(sigma.shape)} "
                f"for raw {tuple(raw.shape)}")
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
        t = self._expand_sigma(sigma, raw)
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

    def condition_latent(self, clean: Tensor, draw: tuple[Tensor, Tensor, Tensor] | None, *,
                         schedule: NoiseSchedule, stream: str, valid_mask: Tensor | None = None) -> Tensor:
        """The ``condition_copy`` input: ``clean`` noised by a ``ConditionCopy.draw`` hit, else ``clean``.

        Args:
            clean: The clean stream returned by :meth:`add_noise`.
            draw: ``(sigma, model_timesteps, noise)`` of a hit, or None.
            schedule: Noise schedule.
            stream: Stream name, for error messages.
            valid_mask: The ``value_mask`` result; masked values stay zero.

        Returns:
            The condition copy, shaped like ``clean``.
        """
        if draw is None:
            return clean
        sigma, _, noise = draw
        copy = schedule.add_noise(clean, noise, self._expand_sigma(sigma, clean))
        _, active = self._masks(clean, valid_mask, stream)
        return copy if active is None else copy.masked_fill(~active, 0.0)

    def _expand_sigma(self, sigma: Tensor, raw: Tensor) -> Tensor:
        shape = [raw.shape[0]] + [1] * (raw.ndim - 1)
        if self.frame_dim is not None:
            shape[self.frame_dim] = raw.shape[self.frame_dim]
        return sigma.to(dtype=raw.dtype).reshape(shape)


_DEFAULT_NOISING = StreamNoising()


@dataclass(frozen=True)
class DiffusionSpec:
    """The diffusion / flow-matching process configuration.

    The keys of ``timesteps`` are **stream names**: only streams with
    ``StreamSpec.needs_timestep=True`` need an entry, and both a missing and an
    extra entry are construction-time errors (V5).

    Attributes:
        timesteps: ``(stream name, timestep sampler)`` pairs. The pair order
            is the draw order; read one stream through ``sampler_for``.
        schedule: The forward noising process; rectified flow by default.
        sampling_gate: Which stream steps when during iterative sampling, or None.
        solver: The per-step numerical update rule, or None.
        noise_levels: Discrete noise levels, if any.
        stream_noising: Ordered (stream name, noising policy) pairs.
            Streams without a policy use full-stream noising.
    """

    timesteps: tuple[tuple[str, TimestepSampler], ...]
    schedule: NoiseSchedule = field(default_factory=RectifiedFlow)
    sampling_gate: SteppingGate | None = None
    solver: Sampler | None = None
    noise_levels: tuple[float, ...] = ()
    stream_noising: tuple[tuple[str, StreamNoising], ...] = ()
    joint_noising: JointNoising | None = None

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
        check_pairs("DiffusionSpec.timesteps", self.timesteps, TimestepSampler)
        check_pairs("DiffusionSpec.stream_noising", self.stream_noising, StreamNoising)
        if self.joint_noising is not None:
            if self.stream_noising:
                raise ValueError("Joint noising cannot also declare stream_noising")
            axes = {sampler.broadcast.axes for _, sampler in self.timesteps}
            if len(axes) != 1 or () in axes or any(sampler.rng.order != "t_first" for _, sampler in self.timesteps):
                raise ValueError("Joint noising needs paired chunk axes and timestep-first draws")
        if not all(isinstance(name, str) for name, _ in self.stream_noising):
            raise TypeError("DiffusionSpec.stream_noising requires string stream names")

    @property
    def is_iterative(self) -> bool:
        """Whether iterative sampling is used."""
        return self.sampling_gate is not None

    @property
    def supports_noise_gate(self) -> bool:
        """Whether discrete noise levels are declared."""
        return bool(self.noise_levels)

    def noising_for(self, stream: str) -> StreamNoising:
        """Use full-stream noising for a stream without an explicit policy."""
        return value_of(self.stream_noising, stream, _DEFAULT_NOISING)

    @property
    def timestep_streams(self) -> tuple[str, ...]:
        """The streams that draw a timestep, in draw order."""
        return keys_of(self.timesteps)

    def sampler_for(self, stream: str) -> TimestepSampler:
        """Return one stream's timestep sampler."""
        if stream not in self.timestep_streams:
            raise KeyError(
                f"DiffusionSpec.timesteps has no entry for stream {stream!r}; "
                f"configured: {sorted(self.timestep_streams)}"
            )
        return value_of(self.timesteps, stream)

    def validate_against(self, streams: Sequence[StreamSpec], *, latent_frames: int | None = None) -> None:
        """Check that ``timesteps`` matches ``StreamSpec.needs_timestep`` (V5)."""
        needs = {spec.name for spec in streams if spec.needs_timestep}
        configured = set(self.timestep_streams)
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
        extra_noising = sorted({name for name, _ in self.stream_noising} - configured)
        if extra_noising:
            raise ValueError(
                f"DiffusionSpec.stream_noising configures streams {extra_noising} "
                "that are not in DiffusionSpec.timesteps (L3/V5)"
            )
        streams_by_name = {spec.name: spec for spec in streams}
        for name, policy in self.stream_noising:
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

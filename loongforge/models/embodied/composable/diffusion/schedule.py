# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 noise schedules ``NoiseSchedule`` / ``ConstantSigma`` (Lane C).

The signatures follow ``docs/design/mot_layer_interfaces.zh-CN.md`` §5.3.

Division of labour with ``timesteps.py``: the distribution decides **which t is
drawn**, the schedule decides **how much noise t corresponds to**. The direct
reason for keeping them apart is that under rectified flow
``x_t = (1-t)*x_0 + t*eps`` the same t is both the sample from the distribution
and the interpolation coefficient; written together, swapping the distribution
would also swap the interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from torch import Tensor

__all__ = ["NoiseSchedule", "ConstantSigma", "RectifiedFlow"]


class NoiseSchedule(Protocol):
    """t -> (noising coefficients, regression target).

    These three methods are the whole of a forward process. The ``t`` they take
    is the noising coefficient sigma in [0, 1]; ``num_train_timesteps`` is the
    scale to the training timestep ``sigma * num_train_timesteps`` that the
    time embeddings and the sigma-dimension loss weights read (Wan: 1000).
    """

    num_train_timesteps: int

    def add_noise(self, clean: Tensor, noise: Tensor,
                  t: Tensor) -> Tensor:
        """Produce ``x_t``. ``t`` is already broadcast to a multipliable shape
        by ``BroadcastSpec.expand``."""
        ...

    def target(self, clean: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """Regression target. Under rectified flow this is ``noise - clean``
        (the velocity).

        It is a **method** rather than a constant string: enumerations like
        "v_prediction" force a separate ``if`` in three places today.
        """
        ...

    def sigma(self, t: Tensor) -> Tensor:
        """Noise scale for t. ``visibility.rules.noise_gate`` converts its
        discrete levels through this."""
        ...


def _check_num_train_timesteps(owner: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{owner}.num_train_timesteps must be a positive int, got {value!r}")


@dataclass(frozen=True)
class RectifiedFlow:
    """Rectified flow. **12 of the 13 models use it**, so it is the default.

    ``x_t = (1-t)*clean + t*noise``, with target ``noise - clean``.

    Attributes:
        num_train_timesteps: Training-timestep scale. 1 keeps the training
            timestep equal to sigma; the Wan family uses 1000 (master
            ``WanContinuousFlowMatchScheduler``), so its time embeddings read
            t in [0, 1000].
        velocity_sign: ``1`` (default): ``t`` is the noise weight and the target
            is ``noise - clean``. ``-1``: ``t`` is the clean weight (gr00t:
            ``noisy = (1-t)*noise + t*actions``, ``velocity = actions - noise``,
            ``t = (1 - Beta) * 0.999``), so ``x_t = t*clean + (1-t)*noise``,
            the target flips to ``clean - noise`` and ``sigma(t)`` is ``1 - t``.
    """

    num_train_timesteps: int = 1
    velocity_sign: Literal[1, -1] = 1

    def __post_init__(self) -> None:
        _check_num_train_timesteps("RectifiedFlow", self.num_train_timesteps)
        if isinstance(self.velocity_sign, bool) or self.velocity_sign not in (1, -1):
            raise ValueError(
                f"RectifiedFlow.velocity_sign must be 1 or -1, got {self.velocity_sign!r}")

    def add_noise(self, clean: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        if self.velocity_sign < 0:
            return t * clean + (1.0 - t) * noise
        return (1.0 - t) * clean + t * noise

    def target(self, clean: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """The velocity ``noise - clean`` (``clean - noise`` when reversed); independent of ``t``."""
        if self.velocity_sign < 0:
            return clean - noise
        return noise - clean

    def sigma(self, t: Tensor) -> Tensor:
        if self.velocity_sign < 0:
            return 1.0 - t
        return t


@dataclass(frozen=True)
class ConstantSigma:
    """Fixed noise scale. With ``timesteps.Constant`` it expresses "this stream
    is not noised".

    When ``sigma=0.0``, ``add_noise`` returns ``clean`` unchanged, which lets a
    clean conditioning stream and a noised stream take the **same code path**
    instead of branching on ``if is_condition``.

    Attributes:
        sigma_value: Constant noise scale; 0.0 makes ``add_noise`` the identity.
        num_train_timesteps: Training-timestep scale, as in ``RectifiedFlow``.
    """

    sigma_value: float = 0.0
    num_train_timesteps: int = 1

    def __post_init__(self) -> None:
        if self.sigma_value < 0:
            raise ValueError(
                f"ConstantSigma.sigma_value must be non-negative, "
                f"got {self.sigma_value}"
            )
        _check_num_train_timesteps("ConstantSigma", self.num_train_timesteps)

    def add_noise(self, clean: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """``clean + sigma_value * noise``; ``t`` is unused, the scale is fixed."""
        if self.sigma_value == 0.0:
            return clean
        return clean + self.sigma_value * noise

    def target(self, clean: Tensor, noise: Tensor, t: Tensor) -> Tensor:
        """The noise itself; ``clean`` and ``t`` are unused."""
        return noise

    def sigma(self, t: Tensor) -> Tensor:
        return t.new_full(t.shape, self.sigma_value)

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L3 per-step diffusion state: the random draws of one step and the intermediates built from them (Lane C).

``StreamCore.draw`` produces a ``DiffusionDraw``; ``StreamCore.add_noise``
turns it into a ``DiffusionRuntime`` that the engine, heads and losses read.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from ..geometry.layout import TokenLayout
    from ..visibility.mask import AttentionPlan

__all__ = ["DiffusionDraw", "DiffusionRuntime"]


@dataclass
class DiffusionRuntime:
    """Diffusion intermediates of one forward pass, collected into one object.

    Why it exists: the current ``training_loss`` passes values between its
    seven steps through a dozen local variables, three of which (``t``,
    ``t_expanded``, ``timestep_input``) have different shapes but similar
    meanings, so a call site easily picks the wrong one. Inside a class,
    picking the wrong one becomes an AttributeError.

    Attributes:
        timesteps: Stream name to [B, *axes], the noising coefficient sigma
            in [0, 1] (dtype per ``RngPolicy.sigma_dtype``).
        noised: Stream name to x_t.
        noise: Stream name to epsilon, needed to compute the target.
        targets: Stream name to the regression target.
        model_timesteps: Stream name to the training timestep
            ``sigma * num_train_timesteps`` after the ``RngPolicy`` cast. The
            engine hands it to the time embeddings and ``LossSpec.weight_of``
            reads it (Lane C v2 ``NoisedStream.t``).
        loss_valid_mask: Stream name to a bool validity mask of positions that count
            in that stream's flow losses (True counts), over the units left
            after the clean prefix frames. ``add_noise`` fills it from
            ``ArchSpec.loss_masks``; a stream without an entry counts
            everything.
        key_valid: Optional ``[B, total]`` bool key-validity mask overlaid onto
            each attention group's ``AttentionPlan``.
        query_valid: Optional per-stream ``[B, L]`` bool residual-zeroing masks
            passed to ``StreamEngine.run`` for the corresponding streams.
        keys_all_valid: Optional host-side report that ``key_valid`` is all
            True, read from the ``attention_keys_valid`` batch key.
        derived_targets: Loss name to supervision tensor produced by
            ``LossSpec.target_fn`` during noising or captured via ``LossSpec.target_ref`` after the engine runs.
        condition_latents: Stream name to its ``StreamNoising.condition_copy``
            input, fed after the noised copy along the batch dim.
        condition_timesteps: Stream name to the condition copy's model timesteps.
        layout: This step's layout from ``ArchSpec.step_layout``, or None.
        plans: This step's per-group attention plans, empty without ``step_layout``.
        raw: Stream name to its clean batch tensor for streams that carry no
            timestep (``StreamSpec.needs_timestep=False``) and are not in
            ``noised``. ``StreamCore.add_noise`` fills it; the default
            ``StreamCore.stream_inputs`` merges it into the per-stream inputs.
        sample: The whole batch of this step, forwarded to every stream's
            ``prepare``. None when no batch is available.
    """

    timesteps: dict[str, Tensor]
    noised: dict[str, Tensor]
    noise: dict[str, Tensor]
    targets: dict[str, Tensor]
    model_timesteps: dict[str, Tensor] = field(default_factory=dict)
    loss_valid_mask: dict[str, Tensor] = field(default_factory=dict)
    key_valid: Tensor | None = None
    query_valid: dict[str, Tensor] = field(default_factory=dict)
    keys_all_valid: bool | None = None
    derived_targets: dict[str, Tensor] = field(default_factory=dict)
    condition_latents: dict[str, Tensor] = field(default_factory=dict)
    condition_timesteps: dict[str, Tensor] = field(default_factory=dict)
    layout: TokenLayout | None = None
    plans: tuple[AttentionPlan, ...] = ()
    raw: dict[str, Tensor] = field(default_factory=dict)
    sample: Mapping[str, Any] | None = field(default=None, repr=False, compare=False)

    def require(self, stream: str) -> tuple[Tensor, Tensor, Tensor]:
        """Return (x_t, target, timestep) for one stream.

        Raises ``KeyError`` listing the streams that do exist when the
        requested one is absent.
        """
        try:
            return (self.noised[stream], self.targets[stream],
                    self.timesteps[stream])
        except KeyError:
            raise KeyError(
                f"DiffusionRuntime has no stream {stream!r}; present: "
                f"{sorted(self.noised)}"
            ) from None


@dataclass(frozen=True)
class DiffusionDraw:
    """Every random number of one training step, drawn before any noising.

    Produced by ``StreamCore.draw`` and consumed by ``StreamCore.add_noise``,
    which draws nothing itself. Keeping the draws in one object is what makes
    their order a declaration (``TimestepSampler.rng``) instead of a side
    effect of which method happens to call ``torch.rand`` first.

    Attributes:
        noise: Stream name to full-size epsilon, including any leading
            memory frames. Only the active window contributes to noising.
        sigma: Stream name to [B, *axes] noising coefficients in [0, 1].
        model_timesteps: Stream name to the training timesteps
            ``sigma * num_train_timesteps`` (see ``RngPolicy.quantize``).
        value_masks: Optional cached results of ``StreamNoising.value_mask``
            evaluated once during ``draw()`` and reused by ``add_noise()``.
        condition_copies: Stream name to its ``ConditionCopy.draw`` result
            (None on a miss), for streams with a condition copy.
        layout: This step's layout from ``ArchSpec.step_layout``, or None.
        plans: This step's per-group attention plans, empty without ``step_layout``.
    """

    noise: dict[str, Tensor]
    sigma: dict[str, Tensor]
    model_timesteps: dict[str, Tensor]
    value_masks: dict[str, Tensor | None] = field(default_factory=dict)
    condition_copies: dict[str, tuple[Tensor, Tensor, Tensor] | None] = field(default_factory=dict)
    layout: TokenLayout | None = None
    plans: tuple[AttentionPlan, ...] = ()

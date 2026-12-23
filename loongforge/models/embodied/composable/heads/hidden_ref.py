# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L4 hidden-state reference ``HiddenStateRef`` (Lane C).

The signature follows ``docs/design/mot_layer_interfaces.zh-CN.md`` §5.6.

This module fixes the second of the two gaps shared by all three surveyed
frameworks: **"the N-th conditioning input" and "the N-th output head" are
conflated**. Conditions go through ``streams/conditions.py``; a head reaching
for a hidden state goes through here.

``HiddenStateRef`` turns "which layer of which stream does this head read" into
a checkable declaration, instead of today's hooks plus globals plus layer
indices scattered around.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from ..streams.engine import EngineOutput

__all__ = ["HiddenStateRef", "captures_from_refs"]


@dataclass(frozen=True)
class HiddenStateRef:
    """Pointer to the hidden state of one layer of one stream.

    ``layer`` = None means the stream's final output, after ``finalize`` (the
    common case). An integer means the intermediate hidden state at that
    **joint** layer index, in which case the engine must have been asked to
    capture it (``captures``); V8 reconciles that at construction time.

    Why the index is a joint layer index and not a per-stream local one: the
    person writing this reference (the author of L4) thinks in terms of
    "layer 12" at the model level, while local indices are L2's internal
    numbering. ``StreamSpec.resolve_layer_index_map`` does the conversion.

    Attributes:
        stream: Name of the stream to read.
        layer: Joint layer index, or None for the stream's final output.
        token_range: Optional ``(start, stop)`` slice along axis 1 of the
            resolved tensor.
        phase: Optional ``phase`` label selecting the slice from the layout
            instead; ``WorldModelSpec.resolve_ref`` turns it into
            ``token_range``. Mutually exclusive with ``token_range``.
        detach: When True, detach the resolved tensor from autograd (for
            online self-distillation teacher targets).
    """

    stream: str
    layer: int | None = None
    token_range: tuple[int, int] | None = None
    detach: bool = False
    phase: int | None = None

    def __post_init__(self) -> None:
        if self.layer is not None and (type(self.layer) is not int or self.layer < 0):
            raise ValueError(
                f"HiddenStateRef({self.stream!r}).layer must be a non-negative integer "
                f"or None, got {self.layer!r}"
            )
        if self.token_range is not None and (
            not isinstance(self.token_range, tuple) or len(self.token_range) != 2
            or any(type(index) is not int for index in self.token_range)
            or not 0 <= self.token_range[0] < self.token_range[1]
        ):
            raise ValueError(
                f"HiddenStateRef({self.stream!r}).token_range must be a tuple "
                f"(start, stop) with 0 <= start < stop, got {self.token_range!r}"
            )
        if self.phase is not None and self.token_range is not None:
            raise ValueError(f"HiddenStateRef({self.stream!r}) takes token_range or phase, not both")

    @property
    def is_final(self) -> bool:
        """Whether this points at the final output rather than some mid layer."""
        return self.layer is None

    @property
    def capture_key(self) -> tuple[str, int] | None:
        """Key the engine needs in order to capture this state.

        The key is built in this one place only: it defines the key format of
        ``EngineOutput.captured``.

        Returns:
            ``(stream, layer)``, or None when the final output is wanted.
        """
        if self.layer is None:
            return None
        return (self.stream, self.layer)

    def resolve(self, output: EngineOutput) -> Tensor:
        """Pull this hidden state out of the engine's output.

        Intermediate layers go through ``require_capture``, which raises on a
        miss and lists the keys that were captured. "Requested but not
        captured" is something V8 should have blocked at construction time;
        this is the second net.

        Args:
            output: The engine output to read from.

        Returns:
            The referenced hidden-state tensor.

        Raises:
            KeyError: If the stream or the requested capture is missing.
        """
        if self.phase is not None:
            raise ValueError(f"HiddenStateRef({self.stream!r}).phase must be resolved by WorldModelSpec.resolve_ref")
        tensor = (output.require(self.stream).hidden if self.layer is None
                  else output.require_capture(self.stream, self.layer))
        if self.token_range is not None:
            start, stop = self.token_range
            if tensor.ndim < 2 or tensor.shape[1] < stop:
                raise ValueError(
                    f"HiddenStateRef({self.stream!r}, layer={self.layer}).token_range="
                    f"{self.token_range} exceeds tensor shape {tuple(tensor.shape)}"
                )
            tensor = tensor[:, start:stop]
        return tensor.detach() if self.detach else tensor


def captures_from_refs(
        refs: tuple[HiddenStateRef, ...]) -> dict[str, tuple[int, ...]]:
    """Turn a set of refs into the engine's ``captures`` request (request side of I3).

    Heads and loss targets can read different slices of the same capture.
    Each reference resolves its own slice and gradient policy.

    Args:
        refs: Hidden-state references collected from heads and loss targets.

    Returns:
        Mapping from stream name to the sorted, deduplicated joint layer
        indices to capture. Refs pointing at final outputs are skipped.
    """
    wanted: dict[str, list[int]] = {}
    for ref in refs:
        if ref.layer is None:
            continue
        wanted.setdefault(ref.stream, []).append(ref.layer)
    return {stream: tuple(sorted(set(layers)))
            for stream, layers in wanted.items()}

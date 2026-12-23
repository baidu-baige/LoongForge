# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L1 visibility expressions and the four combinators (Lane A).

The signature follows ``docs/design/mot_layer_interfaces.zh-CN.md`` §3.3.

The set of combinators is closed at four, and each implementation **must be an
elementwise operation on bool tensors**. That is the precondition for
materializing the same predicate onto both the dense backend and FlexAttention's
score_mod. Any non-elementwise operator (sort, cumsum, scatter) kills the
score_mod path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..geometry.layout import LabelView, TokenLayout

if TYPE_CHECKING:  # avoid a combine <-> mask import cycle
    from .mask import CompiledMask

__all__ = ["Predicate", "Visibility", "from_predicate", "ALWAYS_VISIBLE",
           "join_stream_visibility", "query_in_stream"]


# Type of a predicate function: given the label views of the query side and the
# key side, return an [Lq, Lk] bool tensor.
# Key design point: it is a **predicate over per-token labels**, not interval
# arithmetic. The whole reason for choosing label composition over an interval
# algebra: an interval algebra has no slot to put "noise level" in.
Predicate = Callable[[LabelView, LabelView], Tensor]


@dataclass(frozen=True)
class Visibility:
    """A visibility expression. Holds no tensor; materializes only in ``compile``.

    ``expr`` exists only for error messages and test readability: a composed
    expression has to be able to tell a human **which rule** made a backend
    unable to express it, when V9 negotiation fails.

    Attributes:
        predicate: The elementwise predicate over label views.
        expr: Human-readable rendering of the expression.
    """

    predicate: Predicate = field(repr=False)
    expr: str = "<anonymous>"

    # ---- the four combinators, all elementwise ----

    def __and__(self, other: Visibility) -> Visibility:
        """Visible only where both rules hold."""
        return Visibility(
            lambda q, k: self.predicate(q, k) & other.predicate(q, k),
            f"({self.expr} & {other.expr})",
        )

    def __or__(self, other: Visibility) -> Visibility:
        """Visible where either rule holds."""
        return Visibility(
            lambda q, k: self.predicate(q, k) | other.predicate(q, k),
            f"({self.expr} | {other.expr})",
        )

    def __invert__(self) -> Visibility:
        """Negation."""
        return Visibility(
            lambda q, k: ~self.predicate(q, k),
            f"~{self.expr}",
        )

    def restrict(self, *, where: Visibility) -> Visibility:
        """Apply this rule only on the (q, kv) region ``where`` selects.

        Outside that region the result is **left as it was**. Difference from
        ``& where``: ``&`` turns the unselected region invisible, ``restrict``
        does not change it. This semantics is what the T7 composition-law test
        checks.

        Args:
            where: Region selector; the rule applies only where it holds.

        Returns:
            A new ``Visibility``.
        """
        return Visibility(
            lambda q, k: (~where.predicate(q, k)) | self.predicate(q, k),
            f"{self.expr}.restrict({where.expr})",
        )

    # ---- materialization ----

    def evaluate(self, layout: TokenLayout) -> Tensor:
        """Evaluate on a layout, giving a ``[total, total]`` bool tensor.

        This is where "composition is closed" is implemented: ``&`` / ``|`` /
        ``~`` / ``restrict`` only compose two predicates into one predicate, and
        evaluation runs the whole thing in one pass without materializing any
        intermediate tensor.

        Hard invariant (master plan INV-1): the result is exactly 2-D and
        carries no batch dimension. Per-sample valid bits travel on the separate
        ``AttentionPlan.key_valid`` channel.

        Args:
            layout: The token layout to evaluate against.

        Returns:
            ``[total, total]`` bool tensor.

        Raises:
            ValueError: If the predicate returns a non-bool dtype or a shape
                other than ``(total, total)``.
        """
        q_view, k_view = layout.label_views()
        out = self.predicate(q_view, k_view)
        expected = (layout.total, layout.total)
        if out.dtype != torch.bool:
            raise ValueError(
                f"visibility {self.expr} evaluated to dtype={out.dtype}, "
                "must be bool"
            )
        if tuple(out.shape) != expected:
            raise ValueError(
                f"visibility {self.expr} evaluated to shape {tuple(out.shape)} "
                f"!= {expected} (structural carries no batch dim, INV-1)"
            )
        return out

    def compile(self, layout: TokenLayout, *, backend: str) -> CompiledMask:
        """Materialize on a layout. ``backend`` picks the materialization path.

        Args:
            layout: The token layout to evaluate against.
            backend: Target attention backend name.

        Returns:
            A ``CompiledMask`` holding the evaluated structural channel.
        """
        from .mask import CompiledMask

        return CompiledMask(structural=self.evaluate(layout),
                            layout=layout, backend=backend)


def from_predicate(expr: str) -> Callable[[Predicate], Visibility]:
    """Wrap a predicate function into a ``Visibility``.

    Used by the nine rules in ``rules.py``.

    Args:
        expr: Human-readable rendering of the rule.

    Returns:
        A decorator turning a ``Predicate`` into a ``Visibility``.
    """

    def wrap(predicate: Predicate) -> Visibility:
        return Visibility(predicate, expr)

    return wrap


ALWAYS_VISIBLE = Visibility(
    lambda q, k: torch.ones((q.layout.total, k.layout.total), dtype=torch.bool),
    "always_visible",
)
"""Fully visible. Rules degrade to this when a label is absent, rather than
raising (the default semantics of §3.2)."""


def query_in_stream(name: str) -> Visibility:
    """Select queries that fall on stream ``name``; a ``restrict`` where-clause.

    Deliberately not one of the nine atomic rules in ``visibility/rules.py``:
    those nine describe a relation between two tokens, while this one looks at
    the query side only. It is a **scope selector**, used to confine a rule to
    the rows belonging to its own stream.

    Args:
        name: Stream name the query must belong to.

    Returns:
        A ``Visibility`` that is True on rows of that stream, False elsewhere.
    """

    @from_predicate(f"query_in_stream({name!r})")
    def rule(q: LabelView, k: LabelView) -> Tensor:
        names = q.layout.stream_names
        if name not in names:
            raise KeyError(
                f"query_in_stream: layout has no stream {name!r}; existing "
                f"streams {list(names)}"
            )
        if not q.has("stream_id"):  # A single-stream layout has no stream label
            return torch.ones((q.layout.total, k.layout.total),
                              dtype=torch.bool)
        return (q.get("stream_id") == names.index(name)).expand(
            q.layout.total, k.layout.total)

    return rule


def join_stream_visibility(declared: Mapping[str, Visibility]
                           ) -> Visibility | None:
    """Combine "stream name to that stream's query-side rule" into one mask.

    Each rule is first ``restrict``-ed to the query rows of its own stream,
    then all of them are ANDed together. ``restrict`` keeps everything visible
    outside the region it matches, so after the AND each stream's rows are
    governed only by its own rule, and rows of streams with no declared rule
    stay fully visible.

    A plain ``&`` would be wrong: it would also mask out the query rows of the
    other streams according to this rule. The symptom is cross-stream edges
    disappearing silently, with unchanged shapes and a loss that still goes
    down.

    Args:
        declared: Stream name to the visibility rule for that stream's queries.

    Returns:
        The joint visibility, or None when nothing was declared.
    """
    if not declared:
        return None
    joint: Visibility | None = None
    for name in sorted(declared):
        scoped = declared[name].restrict(where=query_in_stream(name))
        joint = scoped if joint is None else joint & scoped
    return joint

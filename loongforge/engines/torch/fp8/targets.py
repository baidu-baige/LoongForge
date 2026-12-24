# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Resolve FP8 policy into Linear-conversion target subtrees.

The framework owns how ``nn.Linear`` becomes ``te.Linear`` and which validated
targets each embodied family uses (``model_policy``). Models may still provide
``default_fp8_targets()``; models with neither fall back to every eligible
standard Linear, so enabling FP8 never requires editing model source. CLI
options override all defaults for experiments and bisection.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch.nn as nn

from .model_policy import auto_fp8_module_patterns, policy_for_model

logger = logging.getLogger(__name__)


def get_default_fp8_targets(model: nn.Module) -> Optional[dict[str, Any]]:
    """Return the default FP8 target specification for ``model``, if any.

    A framework policy with explicit patterns wins over the model's own
    ``default_fp8_targets()``. Defaults normally select large Transformer/DiT
    block subtrees and leave numerically sensitive input/output heads,
    explicitly fp32 modules, frozen backbones, and custom Linear
    implementations untouched.

    Expected keys:
        ``module_patterns``: Qualified subtree-root patterns. Every standard
            ``nn.Linear`` descendant becomes a conversion candidate.
        ``skip_modules``: Optional patterns excluded from the positive
            selection, typically used when a broad target contains fp32-critical
            projections.
    """
    policy = policy_for_model(model)
    if policy is not None and policy.module_patterns is not None:
        return {
            "module_patterns": list(policy.module_patterns),
            "skip_modules": list(policy.skip_modules),
        }
    provider = getattr(model, "default_fp8_targets", None)
    return provider() if callable(provider) else None


def _unsupported_reason(model: nn.Module, backend: str) -> str | None:
    policy = policy_for_model(model)
    if policy is not None and policy.supported:
        return None
    unsupported = getattr(model, "fp8_unsupported_reason", None)
    if not callable(unsupported):
        return unsupported
    try:
        return unsupported(backend)
    except TypeError:
        # Keep compatibility with model providers that implement the
        # original zero-argument hook.
        return unsupported()


def resolve_fp8_targets(model: nn.Module, training_args) -> tuple[Any, Any]:
    """Resolve ``(module_patterns, skip_modules)`` for the FP8 conversion pass.

    Resolution order:

    1. Reject a model/configuration that reports ``fp8_unsupported_reason``
       unless a framework policy marks the family as supported. This is used
       for lifecycle incompatibilities such as post-FSDP materialization.
    2. Resolve module and skip patterns independently. A CLI value wins when
       explicitly set; otherwise that field falls back to the defaults from
       ``get_default_fp8_targets``.
    3. Without any default, select every top-level subtree that contains a
       standard Linear. Size and alignment filters still apply later.

    The returned patterns are intentionally still raw here. ``linear`` parses
    them and validates that every positive and skip pattern matches a real
    standard Linear in the instantiated model.
    """
    # Check incompatibility before honoring CLI patterns: a different target
    # cannot fix a model lifecycle that makes every pre-wrap TE replacement
    # unsafe (for example, weights that remain on meta until after FSDP).
    reason = _unsupported_reason(model, getattr(training_args, "fp8_backend", "te"))
    if reason:
        raise ValueError(
            f"--fp8 is not supported by {type(model).__name__}: {reason}"
        )

    defaults = dict(get_default_fp8_targets(model) or {})

    module_patterns = training_args.fp8_module_patterns
    if module_patterns is None:
        module_patterns = defaults.get("module_patterns")
    skip_modules = training_args.fp8_skip_modules
    if skip_modules is None:
        skip_modules = defaults.get("skip_modules")

    if not module_patterns:
        module_patterns = auto_fp8_module_patterns(model)
        logger.warning(
            "%s declares no FP8 targets; converting every eligible nn.Linear under %s. "
            "Pass --fp8-module-patterns or add an FP8ModelPolicy to narrow the selection.",
            type(model).__name__,
            module_patterns,
        )
    if not module_patterns:
        raise ValueError(
            f"--fp8 is enabled but {type(model).__name__} contains no standard nn.Linear."
        )
    return module_patterns, skip_modules

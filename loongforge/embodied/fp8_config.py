# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free resolution of canonical and legacy FP8 options."""

FP8_RECIPE_CHOICES = ("blockwise", "tensorwise", "delayed", "mxfp8")


def normalize_fp8_recipe(value):
    """Accept the legacy TE spelling while returning the public recipe name."""
    if value == "current":
        value = "tensorwise"
    if value not in FP8_RECIPE_CHOICES:
        raise ValueError(f"Unknown FP8 recipe {value!r}")
    return value


def fp8_recipe_name(args):
    """An explicitly supplied canonical option overrides the legacy option."""
    value = getattr(args, "fp8_recipe", None)
    if value is None:
        if getattr(args, "fp8_backend", "te") == "torchao":
            value = getattr(args, "fp8_torchao_recipe", "tensorwise")
        else:
            value = getattr(args, "fp8_te_recipe", "blockwise")
    if getattr(args, "fp8_backend", "te") == "torchao":
        if value != "tensorwise":
            raise ValueError(
                "--fp8-backend torchao supports only --fp8-recipe tensorwise; "
                f"got {value!r}."
            )
    return normalize_fp8_recipe(value)


def fp8_weight_enabled(args):
    """Resolve primary storage independently of FP8 compute, including zero."""
    value = getattr(args, "fp8_param", None)
    if value is None:
        value = getattr(args, "fp8_weight", 0)
    if value not in (0, 1):
        raise ValueError(f"FP8 primary weight must be 0 or 1; got {value!r}")
    return bool(value)

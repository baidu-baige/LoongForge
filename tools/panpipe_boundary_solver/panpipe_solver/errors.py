# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

class ConfigError(ValueError):
    """Raised when the input cannot define a valid static problem."""


class InfeasibleError(ValueError):
    """Raised when no boundary vector satisfies the configured constraints."""


class SolverError(RuntimeError):
    """Raised when a solver cannot produce a certified result."""

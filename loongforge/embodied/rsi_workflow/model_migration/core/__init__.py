# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-migration RSI: skill invocation parsing, scheduling and gates.

The package is deliberately dependency-free (stdlib only) so the scheduler can
run before torch, TransformerEngine or the training stack are importable.
"""

from .config import RunConfig
from .invocation import Invocation, InvocationError, parse_invocation, parse_invocations
from .pipeline import Pipeline, RunReport
from .runner import AgentBackend, AgentResult, CommandBackend, NullBackend, resolve_backend

__all__ = [
    "AgentBackend",
    "AgentResult",
    "CommandBackend",
    "Invocation",
    "InvocationError",
    "NullBackend",
    "Pipeline",
    "RunConfig",
    "RunReport",
    "parse_invocation",
    "parse_invocations",
    "resolve_backend",
]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Job-local hand geometry may use the calibrated source dimensions until first raster access."""

from contextvars import ContextVar
from contextlib import contextmanager
from time import perf_counter

_gate = ContextVar("hand_front_gate", default=None)


@contextmanager
def hand_scope(shape, join):
    token = _gate.set((shape, join))
    try:
        yield
    finally:
        _gate.reset(token)


def input_shape():
    current = _gate.get()
    return current[0] if current else None


def wait_for_front():
    current = _gate.get()
    if current is None:
        return
    started = perf_counter()
    current[1]()
    from steps.hands.perf import add

    add("frontend_wait", perf_counter() - started)
    _gate.set(None)

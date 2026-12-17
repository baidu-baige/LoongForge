# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate independent MuJoCo frame blocks in order."""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import wraps
import multiprocessing as mp
import os

import numpy as np

_executor = ContextVar("sharpa_frame_executor", default=None)
_evaluator = None


def _init_worker(evaluate):
    global _evaluator
    _evaluator = evaluate


def _evaluate_block(args):
    return _evaluator(*args)


class FrameBlocks:
    def __init__(self, cleanup):
        self.cleanup = cleanup
        self.pool = None
        self.workers = max(1, int(os.getenv("EGO2ROBOT_SHARPA_FRAME_WORKERS", "1")))

    def run(self, evaluate, q, midpoint):
        samples = 2 * len(q) - 1 if midpoint else len(q)
        # Small hand placement sequences usually cost less than gathering worker results.
        workers = min(self.workers, max(1, len(q) // 24))
        if workers <= 1 or mp.current_process().daemon:
            return [evaluate(q, midpoint, 0, samples)]
        if self.pool is None:
            self.pool = self.cleanup.enter_context(
                mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(evaluate,))
            )
        chunks = [(q, midpoint, i * samples // workers, (i + 1) * samples // workers) for i in range(workers)]
        return self.pool.map(_evaluate_block, chunks)


def with_frame_workers(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        with ExitStack() as cleanup:
            token = _executor.set(FrameBlocks(cleanup))
            try:
                return fn(*args, **kwargs)
            finally:
                _executor.reset(token)

    return wrapped


def frame_blocks(evaluate, q, midpoint):
    return _executor.get().run(evaluate, q, midpoint)


def reuse_physical_check(fn):
    last = None

    @wraps(fn)
    def wrapped(v, label):
        nonlocal last
        if last is not None and np.array_equal(last[0], v):
            print("SHARPA_PHYSICAL_REUSED", dict(label=label, previous=last[1], passed=last[2]), flush=True)
            return last[2]
        passed = fn(v, label)
        last = (v.copy(), label, passed)
        return passed

    return wrapped

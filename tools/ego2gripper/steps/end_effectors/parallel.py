# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only native evaluations. Workers inherit independent MuJoCo scratch state."""

from collections import deque
from contextlib import contextmanager
from itertools import islice
import multiprocessing as mp
import os

_active = None


def worker_count(variable, default, tasks):
    if mp.current_process().daemon:
        return 1
    return min(tasks, max(1, int(os.environ.get(variable, default))), len(os.sched_getaffinity(0)))


def _initialize(fn):
    global _active
    _active = fn


def _run(args):
    return _active(args)


@contextmanager
def cpu_pool(fn, count):
    if count <= 1:
        yield None
        return
    with mp.get_context("fork").Pool(count, initializer=_initialize, initargs=(fn,)) as pool:
        yield pool


def ordered_results(pool, fn, tasks, count):
    """Consume a bounded window in submission order, including tied candidates."""
    if pool is None:
        yield from map(fn, tasks)
        return
    remaining = iter(tasks)
    pending = deque(pool.apply_async(_run, (t,)) for t in islice(remaining, count))
    workers = tuple(pool._pool)
    while pending:
        result = pending.popleft()
        while not result.ready():
            if any(p.exitcode is not None for p in workers):
                raise RuntimeError("Native evaluation worker exited before returning a result")
            result.wait(0.1)
        yield result.get()
        for task in islice(remaining, 1):
            pending.append(pool.apply_async(_run, (task,)))

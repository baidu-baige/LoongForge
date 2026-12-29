# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ordered CPU candidate evaluation for the Linux retarget runtime."""

from collections import deque
from contextlib import contextmanager
from itertools import islice
import multiprocessing
import os


# The callable captures native model/solver objects. Inherit it via fork,
# never pickle it or share mutable MuJoCo data between processes.
_worker = None


def _init_worker(evaluate):
    global _worker
    _worker = evaluate
    os.environ["EGO2ROBOT_ELASTIC_WORKERS"] = "1"


def _evaluate(task):
    return _worker(task)


def _worker_count(tasks, worker_env):
    default = os.environ.get("EGO2ROBOT_CANDIDATE_WORKERS", "1")
    return min(len(tasks), max(1, int(os.environ.get(worker_env, default))))


@contextmanager
def bounded_candidates(evaluate, tasks, worker_env="EGO2ROBOT_CANDIDATE_WORKERS"):
    """Yield results in order, with at most one unconsumed task per worker.

    Breaking out of the context terminates speculative work. Refill only
    after the consumer requests another result, including in the serial path.
    """
    workers = _worker_count(tasks, worker_env)
    if workers <= 1:
        yield map(evaluate, tasks)
        return
    with multiprocessing.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(evaluate,)) as pool:
        remaining = iter(tasks)
        pending = deque(pool.apply_async(_evaluate, (task,)) for task in islice(remaining, workers))

        def results():
            for task in remaining:
                yield pending.popleft().get()
                pending.append(pool.apply_async(_evaluate, (task,)))
            while pending:
                yield pending.popleft().get()

        yield results()


def ordered_candidates(evaluate, tasks, worker_env):
    workers = _worker_count(tasks, worker_env)
    if workers <= 1:
        return list(map(evaluate, tasks))
    with multiprocessing.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(evaluate,)) as pool:
        # Pool.map returns submission order even when costs or scores tie.
        return pool.map(_evaluate, tasks, chunksize=1)

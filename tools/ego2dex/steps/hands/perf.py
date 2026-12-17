# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-episode inclusive timers. Nested spans must not be added together."""

from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import time
import json

_active = ContextVar("hand_profile", default=None)


def profile_episode(fn):
    @wraps(fn)
    def profiled(cache, reference, result, **kwargs):
        target = Path(result) / "hand_timings.json"
        data = {"inclusive_s": {}, "calls": {}}
        token = _active.set(data)
        start = time.perf_counter()
        try:
            return fn(cache, reference, result, **kwargs)
        finally:
            data["elapsed_s"] = time.perf_counter() - start
            _active.reset(token)
            if target.parent.is_dir():
                target.write_text(json.dumps(data, indent=2))

    return profiled


def add(name, seconds):
    d = _active.get()
    if d is not None:
        d["inclusive_s"][name] = d["inclusive_s"].get(name, 0.0) + seconds
        d["calls"][name] = d["calls"].get(name, 0) + 1


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def wrap(*args, **kwargs):
            if _active.get() is None:
                return fn(*args, **kwargs)
            key = name
            if name == "elastic":
                key = "elastic/" + str(Path(args[3]).name)
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                add(key, time.perf_counter() - start)

        return wrap

    return decorate

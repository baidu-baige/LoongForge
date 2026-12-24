# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keep CPU training checks independent of the host and test order."""

from collections.abc import Iterator
import gc
import random

import numpy as np
import pytest
import torch

from loongforge.engines.torch.distributed import checkpoint
from loongforge.engines.torch.utils import global_vars


@pytest.fixture(autouse=True)
def isolated_cpu_training(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Checkpoint helpers should not capture or mutate an unrelated CUDA stream."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.delenv("RANK", raising=False)
    # Register a teardown even if TOKENIZER_PATH did not exist when the parser ran.
    monkeypatch.setenv("TOKENIZER_PATH", "")
    monkeypatch.delenv("TOKENIZER_PATH")
    for attr in ("_EMBODIED_TRAINING_ARGS", "_EMBODIED_MODEL_CONFIG", "_EMBODIED_DATA_CONFIG"):
        monkeypatch.setattr(global_vars, attr, None)
    monkeypatch.setattr(checkpoint, "_pending_async_save", None)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    gc_enabled, thresholds = gc.isenabled(), gc.get_threshold()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(42)
            np.random.seed(42)
            torch.random.default_generator.manual_seed(42)
            yield
        finally:
            gc.set_threshold(*thresholds)
            (gc.enable if gc_enabled else gc.disable)()
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            checkpoint.flush_pending_save()

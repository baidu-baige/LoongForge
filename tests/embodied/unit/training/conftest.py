# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keep CPU training checks independent of the host and test order."""

from collections.abc import Iterator
import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def isolated_cpu_rng(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Checkpoint helpers should not capture or mutate an unrelated CUDA stream."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    monkeypatch.delenv("LINGBOT_SAMPLE_ORDER_EXPORT_DIR", raising=False)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(42)
            np.random.seed(42)
            torch.random.default_generator.manual_seed(42)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

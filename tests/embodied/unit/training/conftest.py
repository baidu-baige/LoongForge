# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Keep CPU training checks independent of the host and test order."""

from collections.abc import Iterator
import gc
import random

import numpy as np
import pytest
import torch

from loongforge.data.embodied.fastwam import samplers
from loongforge.engines.torch import base_trainer
from loongforge.engines.torch.distributed import checkpoint
from loongforge.engines.torch.utils import global_vars


@pytest.fixture(autouse=True)
def isolated_cpu_training(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Checkpoint helpers should not capture or mutate an unrelated CUDA stream."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    # Register a teardown even if TOKENIZER_PATH did not exist when the parser ran.
    monkeypatch.setenv("TOKENIZER_PATH", "")
    monkeypatch.delenv("TOKENIZER_PATH")
    for attr in ("_EMBODIED_TRAINING_ARGS", "_EMBODIED_MODEL_CONFIG", "_EMBODIED_DATA_CONFIG"):
        monkeypatch.setattr(global_vars, attr, None)
    monkeypatch.setattr(checkpoint, "_pending_async_save", None)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    # setup_logging(force=True) closes pytest's own capture handlers.
    monkeypatch.setattr(base_trainer, "setup_logging", lambda *args: None)
    optimize_ddp = torch._dynamo.config.optimize_ddp
    for attr in ("_ANNOUNCED", "_FINGERPRINTS"):
        monkeypatch.setattr(samplers, attr, set())
    matmul = torch.backends.cuda.matmul
    flags = {f"allow_{dtype}_reduced_precision_reduction" for dtype in ("bf16", "fp16")}
    precision = {key: getattr(matmul, key) for key in flags}
    gc_enabled, thresholds = gc.isenabled(), gc.get_threshold()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    prev_hydra = None
    global_hydra_cls = None
    try:
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf.basecontainer import BaseContainer
    except ImportError:
        pass
    else:
        global_hydra_cls = GlobalHydra
        prev_hydra = GlobalHydra.instance().hydra
        GlobalHydra.instance().clear()
        monkeypatch.setattr(BaseContainer, "_resolvers", BaseContainer._resolvers.copy())
    with torch.random.fork_rng(devices=[]):
        try:
            random.seed(42)
            np.random.seed(42)
            torch.random.default_generator.manual_seed(42)
            yield
        finally:
            torch._dynamo.config.optimize_ddp = optimize_ddp
            for key, value in precision.items():
                setattr(matmul, key, value)
            gc.set_threshold(*thresholds)
            (gc.enable if gc_enabled else gc.disable)()
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            checkpoint.flush_pending_save()
            if global_hydra_cls is not None:
                global_hydra_cls.instance().hydra = prev_hydra

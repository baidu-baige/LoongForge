# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the batch_probe CLI argument contract."""

from __future__ import annotations

from typing import Any

import pytest

from loongforge.evaluation.embodied.orchestrator import batch_probe


def test_equivalence_rejects_batches(monkeypatch: Any) -> None:
    """``--batches`` drives the scaling path only; silently ignoring it here made
    ``--equivalence --batches 1,2,4,8`` look like a sweep over four batch sizes
    while only one B was measured."""

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the model must not be built when the arguments conflict")

    monkeypatch.setattr(batch_probe, "_build_model", fail)
    monkeypatch.setattr(
        "sys.argv", ["batch_probe", "--config", "x.yaml", "--equivalence", "--batches", "2,4,8"]
    )
    with pytest.raises(SystemExit):
        batch_probe.main()

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Check fused DSA dispatch without loading the Megatron training stack."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.ci_test_utils import load_module

bk = load_module(
    "dsa_kernel_backend",
    Path(__file__).resolve().parents[1] / "loongforge/models/common/experimental_attention_variant/dsa_kernel_backend.py",
)


@pytest.mark.parametrize("capability", [(8, 9), (9, 0)])
def test_auto_preserves_fp8_indexer_and_tilelang_backward(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    backend = bk.DSAKernelBackend(bk.resolve_backend_name(SimpleNamespace(dsa_kernel_backend="auto")))
    assert backend.indexer_is_fp8
    assert backend.has_sparse_mla_fwd_kernel

    expected = object()
    monkeypatch.setattr(bk, "_tilelang_sparse_mla_bwd", lambda *args: expected)
    assert backend.sparse_mla_bwd(None, None, None, None, None, None, sm_scale=1.0) is expected

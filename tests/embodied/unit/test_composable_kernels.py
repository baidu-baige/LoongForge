# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The fused kernels in ``composable/streams/kernels`` against the upstream LingBot-VA copies they were ported from."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from loongforge.models.embodied.composable.streams.kernels import block64_flex, flex, triton_rope_pair

_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_tile_config_is_the_upstream_one():
    from loongforge.models.embodied.lingbot_va import features

    assert flex.FWD_TILE == features.SELF_FLEX_OPTIMIZED_FWD_CONFIG
    assert flex.BWD_TILE == features.SELF_FLEX_BWD_CONFIG
    pytest.importorskip("diffusers")
    from loongforge.models.embodied.lingbot_va.modules import wan_model

    assert flex._KERNEL_OPTIONS == wan_model._self_flex_kernel_options()


def test_building_the_spec_loads_neither_the_triton_kernel_nor_transformer_engine():
    # ``torch._dynamo`` probes for the triton package on import, so the check names the kernel module instead.
    code = ("import sys, loongforge.models.embodied.composable.factory.lingbot_va as m; "
            "m.LingBotVAConfig().build_spec(); "
            "print(sorted(n for n in ('loongforge.models.embodied.composable.streams.kernels.rope_triton', "
            "'transformer_engine') if n in sys.modules))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True)
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_block64_flex_rejects_unaligned_lengths():
    q = torch.zeros(1, 1, 100, 8)
    with pytest.raises(ValueError, match="divisible by 128"):
        block64_flex(q, q, q, block_mask=None)


@_cuda
@pytest.mark.parametrize("rotary_half", [16, 12])
def test_triton_rope_pair_is_bit_exact(rotary_half):
    pytest.importorskip("triton")
    from loongforge.models.embodied.lingbot_va.modules.rope import apply_triton_rope_pair

    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (2, 37, 3, 32)
    q, k = (torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(2))
    angles = torch.rand(40, 1, rotary_half, device="cuda", generator=generator) * 6.0
    freqs = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
    grads = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(2)]

    def run(fn):
        leaves = [q.clone().requires_grad_(), k.clone().requires_grad_()]
        out = fn(*leaves)
        torch.autograd.backward(out, grads)
        return [*out, *(leaf.grad for leaf in leaves)]

    ours = run(lambda a, b: triton_rope_pair(a, b, freqs))
    theirs = run(lambda a, b: apply_triton_rope_pair(a, b, freqs[None]))
    assert all(torch.equal(x, y) for x, y in zip(ours, theirs))


@_cuda
def test_block64_flex_is_the_upstream_compiled_kernel():
    pytest.importorskip("diffusers")
    from torch.nn.attention.flex_attention import create_block_mask

    from loongforge.models.embodied.lingbot_va.modules import wan_model

    total = 256
    mask = create_block_mask(lambda b, h, q_idx, kv_idx: kv_idx // 64 <= q_idx // 64, B=None, H=None,
                             Q_LEN=total, KV_LEN=total, device="cuda", BLOCK_SIZE=64)
    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (2, 2, total, 64)
    qkv = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) for _ in range(3)]
    grad = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    def upstream(q, k, v, *, block_mask):
        wan_model._self_flex_block64_install_patch()
        return wan_model._run_compiled_self_flex_attention(q, k, v, block_mask)

    def run(fn):
        leaves = [x.clone().requires_grad_() for x in qkv]
        out = fn(*leaves, block_mask=mask)
        out.backward(grad)
        return [out, *(leaf.grad for leaf in leaves)]

    ours, theirs = run(block64_flex), run(upstream)
    assert all(torch.equal(x, y) for x, y in zip(ours, theirs))

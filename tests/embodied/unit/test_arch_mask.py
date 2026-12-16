# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""L1 materialisation: two channels, four backends, capability negotiation (I1).

An ``AttentionPlan`` splits visibility into two channels: ``structural``, a
``[total, total]`` batch-shared bool matrix, and ``key_valid``, a ``[B, total]``
per-sample validity row. ``AttentionPlan`` plus ``CompiledMask`` form interface
I1, the only way Lane B may ask about visibility.

The central assertion is **flex == dense elementwise**: the BlockMask and the
dense bool materialised from one ``structural`` must select the same set of
(q, kv) pairs. If they diverge, training still converges while the equivalence
test sees tokens it should not, and the loss curve shows nothing.
"""

from __future__ import annotations

import math

import pytest
import torch

from loongforge.embodied.input_masks import MaskInputs, fold_causal_frame_padding, mask_columns, mask_scope
from loongforge.embodied.model.arch.diffusion.loss import LossMaskSpec
from loongforge.embodied.model.arch.geometry import GeometrySpec
from loongforge.embodied.model.arch.layout import SegmentRange, TokenLayout
from loongforge.embodied.model.arch.pairs import pairs
from loongforge.embodied.model.arch.visibility.mask import (
    KNOWN_BACKENDS, AttentionPlan, Capability, CompiledMask,
    Scenario, pack_key_masks)
from loongforge.embodied.model.arch.factory.internw0_delta.preprocess import _video_token_masks
from loongforge.embodied.model.arch.visibility.rules import (
    frame_causal, same_stream, stream_edge)

HAS_FLEX = torch.cuda.is_available()
try:  # flex needs torch>=2.5 and CUDA
    from torch.nn.attention.flex_attention import (  # noqa: F401
        create_block_mask, flex_attention)
except ImportError:  # pragma: no cover - depends on the torch version
    HAS_FLEX = False
needs_flex = pytest.mark.skipif(
    not HAS_FLEX, reason="FlexAttention needs CUDA and torch>=2.5")


@pytest.fixture
def exact_matmul():
    """Disable TF32 so the equivalence comparison runs at one precision.

    With TF32 on, the numeric difference between the two matmul paths is large
    enough to hide the semantic difference being looked for.
    """
    prior = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = prior


TOTAL = 128      # A multiple of block_size, so BlockMask has no tail block
VIDEO = 96       # Video tokens; the remaining 32 are action tokens


def layout(total: int = TOTAL) -> TokenLayout:
    """Two segments, 96 video tokens then 32 action ones, 32 tokens per frame."""
    frame = torch.arange(total, dtype=torch.long) // 32
    stream = (torch.arange(total, dtype=torch.long) >= VIDEO).long()
    return TokenLayout(
        segments=(SegmentRange("video", 0, VIDEO),
                  SegmentRange("action", VIDEO, total)),
        labels=pairs({"stream_id": stream, "frame": frame}))


def plan(**extra) -> AttentionPlan:
    """A plan for "within a stream, plus video to action under frame causality"."""
    lay = layout()
    vis = same_stream() | (stream_edge("video", "action") & frame_causal(2))
    return AttentionPlan.from_visibility(vis, lay, **extra)


def test_structural_must_not_carry_batch_dim():
    """``structural`` is exactly 2-D and square, and matches ``layout.total``.

    INV-1: a batch dimension on the structural channel would make the whole
    mask per-sample, which kills BlockMask reuse and forces every backend down
    to dense.
    """
    lay = layout()
    with pytest.raises(ValueError, match="INV-1"):
        AttentionPlan(structural=torch.ones((2, TOTAL, TOTAL),
                                            dtype=torch.bool), layout=lay)
    with pytest.raises(ValueError, match="must be square"):
        AttentionPlan(structural=torch.ones((TOTAL, TOTAL - 1),
                                            dtype=torch.bool))
    with pytest.raises(ValueError, match="disagrees with layout.total"):
        AttentionPlan(structural=torch.ones((8, 8), dtype=torch.bool),
                      layout=lay)


def test_key_valid_must_be_two_dims():
    """``key_valid`` is ``[B, total]``, the per-sample channel.

    A 1-D tensor would be ambiguous between a batch row and a token row, and a
    wrong second dimension would broadcast padding onto the wrong tokens.
    """
    lay = layout()
    with pytest.raises(ValueError, match=r"\[B, total\]"):
        AttentionPlan(key_valid=torch.ones(TOTAL, dtype=torch.bool),
                      layout=lay)
    with pytest.raises(ValueError, match="!= layout.total"):
        AttentionPlan(key_valid=torch.ones((2, 8), dtype=torch.bool),
                      layout=lay)


def test_structural_none_is_the_single_stream_norm():
    """One stream with no causality means ``structural is None``, not all-True.

    Materialising a ``[L, L]`` all-True matrix would waste memory and block the
    attention kernels' unmasked fast path, so None is the normal case for a
    single-stream model.
    """
    lay = layout()
    empty = AttentionPlan.from_visibility(None, lay)
    assert empty.structural is None
    assert empty.materialize("dense") is None
    assert empty.total == lay.total


def test_dense_bool_broadcasts_when_key_valid_absent():
    """Without ``key_valid``, ``dense_bool`` is ``[1, 1, L, L]`` and broadcasts.

    Keeping the batch and head axes at size 1 means one allocation is shared by
    the whole batch instead of being expanded per sample.
    """
    dense = plan().dense_bool()
    assert dense.shape == (1, 1, TOTAL, TOTAL)
    assert dense.dtype == torch.bool


def test_two_channels_combine_without_touching_structural():
    """Combining the channels yields ``[B, 1, L, L]`` and leaves the first alone.

    The structural channel is the batch-shared, cacheable half; an in-place
    ``&`` with ``key_valid`` would poison it for every later sample.
    """
    lay = layout()
    key_valid = torch.ones((2, TOTAL), dtype=torch.bool)
    key_valid[1, -4:] = False
    both = plan(key_valid=key_valid)
    dense = both.dense_bool()
    assert dense.shape == (2, 1, TOTAL, TOTAL)
    structural = both.structural
    assert torch.equal(dense[0, 0], structural)
    assert not bool(dense[1, 0, :, -4:].any())
    # The structural channel was not modified in place: it is the batch-shared,
    # cacheable half
    assert torch.equal(both.structural, structural)


def test_sdpa_bias_is_additive_minus_inf():
    """The sdpa form is an additive float bias: 0.0 where visible, -inf elsewhere.

    ``scaled_dot_product_attention`` adds this to the scores, so the zero set
    must coincide exactly with the dense bool mask.
    """
    p = plan()
    bias = p.materialize("sdpa")
    dense = p.dense_bool()
    assert bias.dtype == torch.float32
    assert bias.shape == dense.shape
    assert torch.equal(bias == 0.0, dense)
    assert torch.isinf(bias[~dense]).all()


def test_unknown_backend_lists_registered_ones():
    """An unregistered backend name fails at materialisation time.

    ``KNOWN_BACKENDS`` is the closed set ``("dense", "sdpa", "flex",
    "varlen")``; a typo like "flash" must not fall through to a default.
    """
    with pytest.raises(ValueError, match="unknown backend"):
        plan().materialize("flash")
    assert KNOWN_BACKENDS == ("dense", "sdpa", "flex", "varlen")


def test_flex_requires_block_size_and_structural():
    """The flex path needs both a positive ``block_size`` and a structural mask.

    A BlockMask is defined in terms of blocks, and the per-sample channel alone
    carries no (q, kv) structure to build one from.
    """
    p = plan()
    with pytest.raises(ValueError, match="requires block_size"):
        p.materialize("flex")
    only_valid = AttentionPlan(key_valid=torch.ones((2, TOTAL),
                                                    dtype=torch.bool),
                               layout=layout())
    with pytest.raises(ValueError, match="structural channel is None"):
        only_valid.materialize("flex", block_size=64)


@needs_flex
def test_flex_block_mask_equals_dense_attention(exact_matmul):
    """flex and dense must select the same (q, kv) pairs for one visibility.

    The comparison is on the **attention output**, not on the BlockMask's
    block-level ``to_dense()``: the block-level form is all-ones inside a
    block, so an elementwise difference only shows once the mask is used by
    the kernel.
    """
    device = torch.device("cuda")
    lay = layout()
    vis = same_stream() | (stream_edge("video", "action") & frame_causal(2))
    structural = vis.evaluate(lay).to(device)
    p = AttentionPlan(structural=structural, layout=lay)
    got = _flex_out(p.materialize("flex", block_size=64), device)
    want = _dense_out(p.dense_bool(), device)
    assert torch.allclose(got, want, atol=1e-6), \
        float((got - want).abs().max())


@needs_flex
def test_flex_block_mask_carries_key_valid(exact_matmul):
    """The per-sample channel survives into the BlockMask, giving ``[B, 1, L, L]``.

    The two channels are combined inside one ``mask_mod`` rather than ANDed
    into a ``[B, Q, K]`` tensor, so block-level skipping still works; this
    checks that the combination is also numerically right.
    """
    device = torch.device("cuda")
    lay = layout()
    structural = same_stream().evaluate(lay).to(device)
    key_valid = torch.ones((2, TOTAL), dtype=torch.bool, device=device)
    key_valid[1, -8:] = False
    p = AttentionPlan(structural=structural, key_valid=key_valid, layout=lay)
    block = p.materialize("flex", block_size=64)
    assert tuple(block.shape) == (2, 1, TOTAL, TOTAL)
    got = _flex_out(block, device, batch=2)
    want = _dense_out(p.dense_bool(), device, batch=2)
    assert torch.allclose(got, want, atol=1e-6), \
        float((got - want).abs().max())


def _qkv(device: torch.device, batch: int = 1):
    """A seeded ``[B, H, L, D]`` triple; both paths consume the same input."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    shape = (batch, 2, TOTAL, 16)
    return tuple(torch.randn(shape, generator=gen).to(device)
                 for _ in range(3))


def _flex_out(block_mask, device: torch.device, batch: int = 1):
    """Attention output of the FlexAttention path under ``block_mask``."""
    from torch.nn.attention.flex_attention import flex_attention
    q, k, v = _qkv(device, batch)
    return flex_attention(q, k, v, block_mask=block_mask)


def _dense_out(dense: torch.Tensor, device: torch.device, batch: int = 1):
    """Hand-written masked softmax reference.

    ``scaled_dot_product_attention`` is deliberately not the reference: on CUDA
    it uses TF32 matmuls, which differ from flex's triton kernel by about 5e-4
    and would hide the difference actually under test, "the two paths selected
    different (q, kv) pairs", whose magnitude is around 1e-1.
    """
    q, k, v = _qkv(device, batch)
    mask = dense.to(device)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def test_as_segments_requires_block_diagonal():
    """``as_segments`` only succeeds when the mask is block diagonal per segment.

    varlen attention can express nothing but per-segment blocks, so a mask with
    a cross-stream edge has to raise rather than return a segment table that
    silently drops that edge.
    """
    lay = layout()
    # same_stream() happens to be exactly block diagonal per segment, so varlen
    # can express it
    diag = same_stream().compile(lay, backend="varlen")
    assert diag.as_segments() == lay.segments
    # One cross-stream edge breaks that, and must raise instead of returning a
    # segment table
    crossed = (same_stream() | stream_edge("video", "action")).compile(
        lay, backend="varlen")
    with pytest.raises(ValueError, match="not block-diagonal by segment"):
        crossed.as_segments()


def test_compiled_mask_block_size_guard():
    """``as_block_mask`` rejects a non-positive ``block_size``.

    A zero block size would otherwise reach ``create_block_mask`` and fail deep
    inside the kernel launch.
    """
    compiled = same_stream().compile(layout(), backend="flex")
    with pytest.raises(ValueError, match="block_size must be positive"):
        compiled.as_block_mask(block_size=0)


def test_scenario_rejects_auto_backend():
    """A ``Scenario`` carries a resolved backend, never ``"auto"``.

    ``auto`` has to be resolved at build time; negotiating against it would
    make the capability answer depend on something only known at run time.
    """
    with pytest.raises(ValueError, match="must already have resolved it to a concrete backend"):
        Scenario(phase="train", backend="auto")


def test_supports_negotiation_table():
    """``CompiledMask.negotiate_capability`` grades each backend EXACT/DEGRADED/UNSUPPORTED.

    The grading is what lets the engine pick a backend without trying it:
    dense, sdpa and blocked flex are exact; flex without a block size or with a
    KV cache falls back to dense, which is a degradation rather than a refusal;
    varlen errs strict and refuses any cross-stream edge.
    """
    vis = same_stream() | stream_edge("video", "action")

    def cap(**kwargs) -> Capability:
        return CompiledMask.negotiate_capability(
            vis, Scenario(phase="train", **kwargs))

    assert cap(backend="dense") is Capability.EXACT
    assert cap(backend="sdpa") is Capability.EXACT
    assert cap(backend="flex", block_size=64) is Capability.EXACT
    # No block size, or a KV cache present, means falling back to dense: a
    # degradation, not a refusal
    assert cap(backend="flex") is Capability.DEGRADED
    assert cap(backend="flex", block_size=64,
               has_kv_cache=True) is Capability.DEGRADED
    # varlen errs on the strict side: an expression with a cross-stream edge is
    # reported unsupported
    assert cap(backend="varlen") is Capability.UNSUPPORTED
    assert CompiledMask.negotiate_capability(
        same_stream(), Scenario(phase="train",
                                backend="varlen")) is Capability.EXACT
    assert cap(backend="flash") is Capability.UNSUPPORTED


def test_loss_mask_combines_cells_steps_and_features_without_modifying_inputs():
    rule = LossMaskSpec("pad", keep_key="keep", valid_key="cells", dim_pad_key="features")
    assert rule.batch_keys == ("pad", "keep", "cells", "features")
    raw = torch.zeros(1, 3, 2)
    batch = {
        "pad": torch.tensor([[False, True, True]]),
        "keep": torch.tensor([[False, True, False]]),
        "cells": torch.tensor([[[True, True, True], [True, False, True]]]).transpose(1, 2),
        "features": torch.tensor([[True, False]]),
    }
    original = batch["cells"].clone()
    assert rule.padded(batch, raw, stream="sensor", temporal_stride=1).tolist() == [[False, False, True]]
    valid = rule.valid(batch, raw, stream="sensor")
    assert valid.tolist() == [[[False, True], [False, False], [False, False]]]
    torch.testing.assert_close(batch["cells"], original)
    assert rule.valid({}, raw, stream="sensor") is None


@pytest.mark.parametrize("key", ["", 3, []])
def test_loss_mask_rejects_invalid_field_names(key):
    with pytest.raises(ValueError, match="nonempty"):
        LossMaskSpec("pad", valid_key=key)


def test_canvas_validity_projection_helpers():
    """Latent and patch masks require full-cell coverage."""
    video = torch.zeros(2, 4, 3, 4, 4)
    pixel = torch.ones(2, 8, 8, dtype=torch.bool)
    pixel[0, 6:, :] = False
    pixel[1, 7, 7] = False
    masks = MaskInputs({"canvas": pixel})
    spatial = masks.canvas("canvas", video, spatial_size=(4, 4))
    assert spatial is not None
    assert spatial.shape == (2, 4, 4)
    assert spatial[0, :3].all() and not spatial[0, 3].any()
    assert spatial[1, 3, 3].item() is False
    for scale in (1, 255):
        integer = MaskInputs({"canvas": pixel.to(torch.uint8) * scale})
        assert torch.equal(integer.canvas("canvas", video, spatial_size=(4, 4)), spatial)
    with pytest.raises(ValueError, match="canvas"):
        masks.canvas("canvas", video, spatial_size=(0, 4))
    with pytest.raises(ValueError, match="canvas"):
        MaskInputs({"canvas": pixel[:, :0]}).canvas("canvas", video, spatial_size=(4, 4))
    tokens = masks.canvas("canvas", video, spatial_size=(4, 4), patch_size=(2, 2))
    assert tokens.tolist() == [
        [True, True, False, False],
        [True, True, True, False],
    ]
    assert masks.canvas("canvas", video, spatial_size=(4, 4)) is spatial
    assert masks.canvas("canvas", video, spatial_size=(4, 4), patch_size=(2, 2)) is tokens
    assert masks.canvas("missing", video, spatial_size=(4, 4)) is None
    with pytest.raises(ValueError, match="canvas"):
        MaskInputs({"canvas": torch.ones(2, 8)}).canvas("canvas", video, spatial_size=(4, 4))


@pytest.mark.parametrize("patch_size", [(2, 2), (3, 4), (0, 2)])
def test_patch_validity_rejects_partial_tiles(patch_size):
    with pytest.raises(ValueError, match="must tile"):
        pixels = torch.ones(2, 3, 6, dtype=torch.bool)
        MaskInputs({"canvas": pixels}).canvas("canvas", pixels, spatial_size=(3, 6), patch_size=patch_size)


def test_mask_columns_folding_video_tokens_and_from_stream_masks():
    """Fold causal padding and assemble layout-ordered InternW0 masks."""
    video = torch.zeros(2, 4, 3, 4, 4)
    assert fold_causal_frame_padding(
        None, video, key="image_is_pad", stream="video", latent_frames=3, temporal_stride=4,
    ) is None
    pixel_pad = torch.tensor([
        [False, True, True, True, True, False, True, True, True],
        [True, False, False, False, False, True, True, True, True],
    ])
    folded = fold_causal_frame_padding(
        pixel_pad, video, key="image_is_pad", stream="video", latent_frames=3, temporal_stride=4,
    )
    assert folded is not None and folded.tolist() == [[False, True, False], [True, False, True]]
    with pytest.raises(ValueError, match="image_is_pad"):
        fold_causal_frame_padding(
            torch.zeros(2, 5, dtype=torch.bool), video,
            key="image_is_pad", stream="video", latent_frames=3, temporal_stride=4,
        )
    with pytest.raises(ValueError, match="action_is_pad"):
        mask_columns("not-a-tensor", video, key="action_is_pad", stream="action")

    geo = GeometrySpec(
        frame_height=32, frame_width=32, num_frames=9, num_views=1,
        vae_spatial_stride=8, vae_temporal_stride=4, patch_size=(1, 2, 2),
        latent_channels=4, align_to=8, action_horizon=4,
        action_video_freq_ratio=2, action_dim=3,
    )
    # latent_grid=(3,4,4), tokens_per_frame=4, video_seq_len=12, padded_seq_len=16
    frame_valid = torch.tensor([[True, False, True], [True, True, False]])
    token_valid = torch.tensor([[True, True, False, False], [True, False, True, True]])
    v_keys, v_queries = _video_token_masks(geo, frame_valid, token_valid=token_valid)
    assert v_keys.shape == (2, 20) and v_queries is not None and v_queries.shape == (2, 20)
    assert not v_keys[:, 12:16].any() and not v_queries[:, 12:16].any()
    assert torch.equal(v_keys[:, 16:], token_valid)
    assert torch.equal(v_queries[:, 16:], token_valid)
    v_keys_only, v_queries_none = _video_token_masks(geo, frame_valid)
    assert v_queries_none is None and v_keys_only[:, 16:].all()
    with pytest.raises(ValueError, match="frame_valid"):
        _video_token_masks(geo, torch.ones(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="token_valid"):
        _video_token_masks(geo, frame_valid, token_valid=torch.ones(2, 3, dtype=torch.bool))

    layout = TokenLayout(
        segments=(SegmentRange("video", 0, 20), SegmentRange("action", 20, 24)),
        labels=pairs({"stream_id": torch.zeros(24, dtype=torch.long)}),
    )
    action_keys = torch.ones(2, 4, dtype=torch.bool)
    assembled = pack_key_masks(layout, {"action": action_keys, "video": v_keys})
    assert torch.equal(assembled, torch.cat((v_keys, action_keys), dim=1))

    with pytest.raises(ValueError, match="unknown streams"):
        pack_key_masks(layout, {"video": v_keys, "action": action_keys, "extra": action_keys})
    with pytest.raises(KeyError, match="missing stream 'action'"):
        pack_key_masks(layout, {"video": v_keys})
    with pytest.raises(ValueError, match="must be bool"):
        pack_key_masks(layout, {"video": v_keys.float(), "action": action_keys})
    with pytest.raises(ValueError, match="must have shape"):
        pack_key_masks(layout, {"video": v_keys[:, :-1], "action": action_keys})
    with pytest.raises(ValueError, match="batch size mismatch"):
        pack_key_masks(layout, {"video": v_keys, "action": action_keys[:1]})


def test_append_stream_tokens_rejects_unknown_label_overrides_and_require_mask():
    """``append_stream_tokens`` rejects typos and ``ConditionSpec.materialize`` enforces ``require_mask``."""
    from loongforge.embodied.model.arch.streams.conditions import ConditionSpec, InjectionKind
    from test_arch_blocks import tiny_spec

    layout = tiny_spec("vpp2").build_layout()
    with pytest.raises(KeyError, match="unknown label_overrides"):
        layout.append_stream_tokens("video", 1, label_overrides={"typo_label": 0})

    cond = ConditionSpec(
        name="vlm", kind=InjectionKind.CROSS_ATTENTION, targets=("action",),
        width=8, source_key="vlm", mask_key="vlm_mask", require_mask=True,
    )
    with pytest.raises(ValueError, match="require_mask=True"):
        cond.materialize(torch.zeros(2, 3, 8), key_valid=None)


def test_input_masks_separate_fields_windows_and_patch_sizes():
    pixel = torch.ones(2, 8, 8, dtype=torch.bool)
    raw = torch.empty(2, 4, 3, 4, 4)
    pad = torch.tensor([[False, True, True, False, False], [True, False, False, True, True]])
    masks = MaskInputs({"a": pixel, "b": ~pixel, "pad": pad})
    assert masks.canvas("a", raw, spatial_size=(4, 4)).all()
    assert not masks.canvas("b", raw, spatial_size=(4, 4)).any()
    assert masks.canvas("a", raw, spatial_size=(2, 2)).shape == (2, 2, 2)
    assert masks.canvas("a", raw, spatial_size=(4, 4), patch_size=(2, 2)).shape == (2, 4)
    assert masks.canvas("a", raw, spatial_size=(4, 4), patch_size=(1, 2)).shape == (2, 8)
    frame = masks.frame_padding("pad", raw, stream="video", latent_frames=3, temporal_stride=2)
    assert frame is masks.frame_padding("pad", raw, stream="video", latent_frames=3, temporal_stride=2)
    assert frame.tolist() == [[False, True, False], [True, False, True]]
    assert masks.frame_padding("pad", raw, stream="video", latent_frames=2, temporal_stride=4).shape == (2, 2)
    with pytest.raises(ValueError, match="pad"):
        masks.frame_padding("pad", raw[:1], stream="video", latent_frames=3, temporal_stride=2)


def test_input_mask_reuse_preserves_terminal_steps_and_rejects_bad_shapes():
    raw = torch.zeros(2, 3, 4)
    pad = torch.tensor([[False, True, False], [False, False, True]])
    cells = torch.ones_like(raw, dtype=torch.bool)
    batch = {"cells": cells, "pad": pad, "keep": pad}
    ordinary = LossMaskSpec("pad", valid_key="cells")
    keep = LossMaskSpec("pad", keep_key="keep", valid_key="cells")
    with mask_scope(batch):
        result = ordinary.valid(batch, raw, stream="s")
        assert result is ordinary.valid(batch, raw, stream="s")
        assert torch.equal(result, (~pad).unsqueeze(-1).expand_as(cells))
        assert keep.valid(batch, raw, stream="s").all()
        assert cells.all()
        with pytest.raises(ValueError, match="cell"):
            ordinary.valid(batch, raw[:, :, :-1], stream="s")


def test_mask_scope_restores_nested_calls_and_expires_in_copied_contexts():
    from contextvars import copy_context

    batch = {"canvas": torch.ones(1, 4, 4, dtype=torch.bool)}
    raw = torch.ones(1, 1, 2, 2)
    with mask_scope(batch):
        outer = MaskInputs.for_batch(batch)
        assert outer.canvas("canvas", raw, spatial_size=(2, 2)).all()
        child = copy_context()
        with pytest.raises(RuntimeError, match="aborted"):
            with mask_scope(batch):
                assert MaskInputs.for_batch(batch) is not outer
                raise RuntimeError("aborted")
        assert MaskInputs.for_batch(batch) is outer
        assert MaskInputs.for_batch(dict(batch)) is not outer
    batch["canvas"].zero_()
    late = child.run(MaskInputs.for_batch, batch)
    assert late is not outer
    assert not late.canvas("canvas", raw, spatial_size=(2, 2)).any()


def test_compiled_mask_scope_handles_changing_input_values():
    def project(batch):
        with mask_scope(batch):
            masks = MaskInputs.for_batch(batch)
            return masks.canvas("canvas", batch["raw"], spatial_size=(2, 2))

    compiled = torch.compile(project, backend="eager", fullgraph=True)
    batch = {"raw": torch.zeros(1, 2, 2), "canvas": torch.ones(1, 4, 4, dtype=torch.bool)}
    assert compiled(batch).all()
    batch["canvas"].zero_()
    assert not compiled(batch).any()

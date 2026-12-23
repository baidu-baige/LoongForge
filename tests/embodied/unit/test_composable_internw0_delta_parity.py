# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FP32 parity against the original InternW0 implementation on CPU and, when available, CUDA.

Compare entry, RoPE, attention, heads and the actual model visibility plan. Source-only cases skip
when INTERNW0_DELTA_SOURCE_ROOT is unavailable.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import torch

from loongforge.models.embodied.composable.factory import internw0_delta_to_arch
from loongforge.models.embodied.composable.factory.world_model import WorldModel
from loongforge.models.embodied.composable.spec.world import WorldModelSpec
from loongforge.models.embodied.composable.streams.conditions import materialize_conditions
from loongforge.models.embodied.composable.streams.engine import EngineOutput

from tests.embodied.unit.internw0_delta_fixtures import Legacy, build_legacy

from composable_parity import (assert_identical, assert_same_mask,
                         condition_frames, deviation)
from test_composable_blocks import BATCH, tiny_spec
from test_composable_world_model import world


def _source_root() -> Path:
    """Return the directory that should hold the ``wam`` package."""
    env = os.environ.get("INTERNW0_DELTA_SOURCE_ROOT")
    if env:
        return Path(env)
    return (Path(__file__).resolve().parents[3].parent / "projects"
            / "InternW0-Delta" / "src")


_ROOT = _source_root()
if not (_ROOT / "wam").is_dir():
    pytest.skip(f"no wam package under {_ROOT}; point "
                "$INTERNW0_DELTA_SOURCE_ROOT at the directory holding it to "
                "enable the parity comparison", allow_module_level=True)
sys.path.insert(0, str(_ROOT))

# ``wam.model.__init__`` imports the model factory, which reaches a tokenizer,
# so transformers and omegaconf are paid for by any ``wam.model.*`` import
# even though nothing here builds a text encoder. flash_attn is **not** in the
# chain: the ``flash_attention`` at ``wan_video_dit.py:14`` is an SDPA wrapper.
pytest.importorskip("einops", reason="the DiT modules import einops")
pytest.importorskip("transformers",
                    reason="wam.model.__init__ reaches AutoTokenizer")
_video_dit = pytest.importorskip("wam.model.backbones.wan22.wan_video_dit")
_action_dit = pytest.importorskip("wam.model.modules.experts.action_dit")
_mot = pytest.importorskip("wam.model.modules.mot.mixture_of_transformers")
_proprio = pytest.importorskip("wam.model.modules.memory.proprio_encoder")
# The mask builder is a free function in its own module and imports nothing
# but torch, so it is cheap; it is listed separately because it is the only
# import here that the numerical comparison does not use.
_frame_attention = pytest.importorskip(
    "wam.model.modules.conditioning.frame_attention")

# Length of the fake text context. Only "more than one token, and not equal to
# any other length in the fixture" matters.
TEXT_LEN = 5
DEVICES = ("cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for device parity")))


def parity_spec() -> WorldModelSpec:
    """Use the full video stream including future-delta queries."""
    return tiny_spec("internw0_delta")


@dataclass(frozen=True)
class Sides:
    """Both implementations, holding one set of weights, and their input."""

    spec: WorldModelSpec
    model: WorldModel
    legacy: Legacy
    batch: dict[str, torch.Tensor]
    timesteps: dict[str, torch.Tensor]
    device: torch.device


def build_sides(device: str = "cpu") -> Sides:
    """Build both sides, move the weights across, and draw one batch.

    Both sides are built on CPU and then moved, so every device compares the
    same weights and inputs.
    """
    torch.manual_seed(0)
    spec = parity_spec()
    geo = spec.geometry
    video_stream, action_stream = spec.streams
    model = world(spec).eval()
    legacy = build_legacy(spec)
    model.load_state_dict(internw0_delta_to_arch(legacy.payload()),
                          strict=True)

    frames, rows, cols = geo.latent_grid
    text = spec.condition("text")
    proprio = spec.condition("proprio")
    batch = {
        video_stream.batch_key: torch.randn(BATCH, geo.latent_channels,
                                            frames, rows, cols),
        action_stream.batch_key: torch.randn(BATCH, geo.action_horizon,
                                             geo.action_dim),
        text.source_key: torch.randn(BATCH, TEXT_LEN, text.width),
        proprio.source_key: torch.randn(BATCH, proprio.source_width),
    }
    timesteps = {"video": torch.rand(BATCH), "action": torch.rand(BATCH)}
    target = torch.device(device)
    for module in (model, legacy.mot, legacy.video, legacy.action, legacy.proprio):
        module.to(target)
    return Sides(spec=spec, model=model, legacy=legacy,
                 batch={key: value.to(target) for key, value in batch.items()},
                 timesteps={key: value.to(target) for key, value in timesteps.items()},
                 device=target)


def padded_text_mask(valid: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return a ``[B, TEXT_LEN]`` key mask whose tail positions are padding."""
    mask = torch.zeros(BATCH, TEXT_LEN, dtype=torch.bool, device=device)
    mask[:, :valid] = True
    return mask


@dataclass(frozen=True)
class Run:
    """One forward pass of each side, with every intermediate kept."""

    engine: EngineOutput
    states: dict[str, Any]
    heads: dict[str, torch.Tensor]
    tokens: dict[str, torch.Tensor]
    captured: dict[str, dict[int, torch.Tensor]]
    legacy_heads: dict[str, torch.Tensor]
    pre: dict[str, dict[str, Any]]


def _legacy_context(sides: Sides,
                    text_valid: torch.Tensor) -> tuple[torch.Tensor,
                                                       torch.Tensor]:
    """Build the source-side cross-attention context and its key mask."""
    spec = sides.spec
    raw = sides.batch[spec.condition("text").source_key]
    source = sides.batch[spec.condition("proprio").source_key]
    token = sides.legacy.proprio(source.unsqueeze(1))
    context = torch.cat([raw, token], dim=1)
    mask = torch.cat([text_valid, text_valid.new_ones(BATCH, 1)], dim=1)
    return context, mask


def _run_new(sides: Sides, text_valid: torch.Tensor) -> tuple[Any, ...]:
    """Run this architecture: the bus, both ``prepare``s, engine, heads."""
    spec, model = sides.spec, sides.model
    group = spec.attention_groups[0]
    inputs = {stream.name: sides.batch[stream.batch_key]
              for stream in spec.streams}
    bus = materialize_conditions(spec.conditions, sides.batch, training=False,
                                 encoders=model.condition_encoders)
    bus.conditions["text"] = replace(bus.conditions["text"],
                                     key_valid=text_valid)
    layers = tuple(range(group.num_layers))
    engine = model.engine.run(
        group, inputs,
        {name: model.blocks[name] for name in group.stream_names},
        model.plans[0], model.layout, conditions=bus,
        timesteps=sides.timesteps,
        captures={name: layers for name in group.stream_names})
    states = {name: model.blocks[name].prepare(
        inputs[name], timestep=sides.timesteps[name], conditions=bus)
        for name in group.stream_names}
    return engine, model._run_heads(engine, bus), states


def _frame_timestep(sides: Sides) -> torch.Tensor:
    """Expand the ``[B]`` video draw the way the source's caller does."""
    frames = sides.spec.geometry.latent_grid[0]
    clean = sides.spec.streams[0].token_timestep.clean_prefix
    draw = sides.timesteps["video"]
    return torch.cat([draw.new_zeros(BATCH, clean - 1),
                      draw[:, None].expand(BATCH, frames - clean)], dim=1)


def _run_legacy(sides: Sides, text_valid: torch.Tensor) -> tuple[Any, ...]:
    """Run the source entry, delta queries, joint driver and projections."""
    spec, legacy = sides.spec, sides.legacy
    video_stream, action_stream = spec.streams
    group = spec.attention_groups[0]
    context, mask = _legacy_context(sides, text_valid)
    video_pre = legacy.video.pre_dit(
        x=sides.batch[video_stream.batch_key],
        timestep=_frame_timestep(sides), context=context, context_mask=mask,
        fuse_vae_embedding_in_latents=True)
    legacy.video.append_future_delta_queries(
        video_pre, current_frame_index=video_stream.token_timestep.clean_prefix - 1)
    action_pre = legacy.action.pre_dit(
        action_tokens=sides.batch[action_stream.batch_key],
        timestep=sides.timesteps["action"], context=context,
        context_mask=mask)
    pre = {"video": video_pre, "action": action_pre}
    layers = set(range(group.num_layers))
    tokens, captured = legacy.mot(
        {name: pre[name]["tokens"] for name in pre},
        legacy_structural(spec).to(sides.device),
        {name: pre[name]["freqs"] for name in pre},
        {name: {"context": pre[name]["context"],
                "mask": pre[name]["context_mask"]} for name in pre},
        {name: pre[name]["t_mod"] for name in pre},
        capture_layers={name: layers for name in pre})
    heads = {
        "video_flow": legacy.video.post_dit(tokens["video"], video_pre),
        "action_flow": legacy.action.head(tokens["action"]),
        "future_delta": legacy.video.predict_future_delta(tokens["video"], video_pre),
    }
    return tokens, captured, heads, pre


def run_both(sides: Sides, text_valid: torch.Tensor) -> Run:
    """Run both sides on one batch under one text key mask."""
    with torch.no_grad():
        engine, heads, states = _run_new(sides, text_valid)
        tokens, captured, legacy_heads, pre = _run_legacy(sides, text_valid)
    return Run(engine=engine, states=states, heads=heads, tokens=tokens,
               captured=captured, legacy_heads=legacy_heads, pre=pre)


@pytest.fixture(scope="module", params=DEVICES)
def sides(request) -> Sides:
    """Share one pair of reference and native models per device across parity checks."""
    return build_sides(request.param)


@pytest.fixture(scope="module")
def run(sides: Sides) -> Run:
    """The padded-text run that most cases compare."""
    return run_both(sides, padded_text_mask(TEXT_LEN - 2, sides.device))


def test_entry_matches_source(run, sides):
    for stream in sides.spec.streams:
        state = run.states[stream.name]
        entry = run.pre[stream.name]
        assert_identical(state.hidden, entry["tokens"],
                         f"{stream.name} entry tokens")
        assert_identical(state.modulation, entry["t_mod"],
                         f"{stream.name} modulation")
        assert_identical(state.extras["t_embed"], entry["t"],
                         f"{stream.name} timestep embedding")
    assert run.states["video"].modulation.dim() == 4
    assert run.states["action"].modulation.dim() == 3

    stream = sides.spec.stream("video")
    clean = stream.token_timestep.clean_prefix
    frames, rows, cols = sides.spec.geometry.patch_grid
    per_frame = rows * cols
    caller = _frame_timestep(sides)
    assert tuple(caller.shape) == (BATCH, frames - 1)
    assert int((caller[0] == 0).sum()) == clean - 1

    prefix = clean * per_frame
    embed = run.states[stream.name].extras["t_embed"]
    assert tuple(embed.shape[:2]) == (BATCH, frames * per_frame)
    assert torch.equal(embed[:, :prefix],
                       embed[:, :1].expand(BATCH, prefix, -1))
    tail = embed.shape[1] - prefix
    assert torch.equal(embed[:, prefix:],
                       embed[:, prefix:prefix + 1].expand(BATCH, tail, -1))
    assert not torch.equal(embed[:, 0], embed[:, prefix])


def test_the_rope_tables_are_identical(run, sides):
    """The 3-D video table and the 1-D action table, sliced to the token count.

    The source builds the video table on the input device. A CPU table moved to
    CUDA differs from it in the last bits, so the video stream must rebuild its
    table there; the action table is the same either way.
    """
    for stream in sides.spec.streams:
        length = run.states[stream.name].hidden.shape[1]
        table = sides.model.blocks[stream.name]._freqs
        legacy = run.pre[stream.name]["freqs"]
        assert table.dtype is torch.complex128
        assert_identical(table[:length].to(legacy.device), legacy,
                         f"{stream.name} rope table")
        assert_identical(run.states[stream.name].extras["freqs"], legacy,
                         f"{stream.name} rope table fed to the layers")
    assert sides.model.blocks["video"]._freqs.device == run.states["video"].hidden.device


def test_projected_context_and_padding_match_source(run, sides):
    for stream in sides.spec.streams:
        assert stream.cross_kv_slots == ("text",)
        context = run.states[stream.name].extras["cross_kv"]["text"]
        assert context.shape[1] == TEXT_LEN + 1
        assert_identical(context, run.pre[stream.name]["context"],
                         f"{stream.name} projected context")

        legacy_mask = run.pre[stream.name]["context_mask"]
        mask = run.states[stream.name].extras["cross_kv_mask"]["text"]
        assert set(run.states[stream.name].extras["cross_kv_mask"]) == {"text"}
        assert mask.shape == (BATCH, run.states[stream.name].num_tokens, TEXT_LEN + 1)
        assert_identical(mask.int(), legacy_mask.int(), f"{stream.name} text slot mask")
        assert not mask[..., TEXT_LEN - 2:TEXT_LEN].any()
        assert mask[..., -1].all()


# ---- every joint layer, then the exit ----


def test_all_joint_layers_exit_and_heads_match_source(run, sides):
    layers = range(sides.spec.attention_groups[0].num_layers)
    for stream in sides.spec.streams:
        captured = run.captured[stream.name]
        assert set(captured) == set(layers)
        bad = [index for index in layers
               if not torch.equal(
                   captured[index],
                   run.engine.captured[(stream.name, index)])]
        if bad:
            first = bad[0]
            worst = deviation(run.engine.captured[(stream.name, first)],
                              captured[first])
            raise AssertionError(
                f"{stream.name}: first mismatching joint layer {first} of "
                f"{len(list(layers))}, max abs {worst:.3e}; "
                f"{len(bad)} layers differ")

    for stream in sides.spec.streams:
        assert_identical(run.engine.states[stream.name].hidden,
                         run.tokens[stream.name],
                         f"{stream.name} exit hidden state")

    for name in ("video_flow", "action_flow", "future_delta"):
        assert_identical(run.heads[name], run.legacy_heads[name],
                         f"head {name}")
    geometry = sides.spec.geometry
    assert tuple(run.heads["video_flow"].shape) == (
        BATCH, geometry.latent_channels, *geometry.latent_grid)
    assert tuple(run.heads["action_flow"].shape) == (
        BATCH, geometry.action_horizon, geometry.action_dim)


# ---- the inputs that would make all of the above vacuous ----


def test_an_all_valid_text_mask_also_matches_and_gives_a_different_answer(
        sides, run):
    """Parity holds under a second mask, and the mask is not decoration."""
    unmasked = run_both(sides, torch.ones(BATCH, TEXT_LEN, dtype=torch.bool, device=sides.device))
    for stream in sides.spec.streams:
        assert_identical(unmasked.engine.states[stream.name].hidden,
                         unmasked.tokens[stream.name],
                         f"{stream.name} exit hidden state, no padding")
        assert not torch.equal(unmasked.engine.states[stream.name].hidden,
                               run.engine.states[stream.name].hidden)


# ---- the visibility matrix, against the builder the source uses ----


def legacy_structural(spec: WorldModelSpec) -> torch.Tensor:
    """Build the ``[S, S]`` matrix the source itself would attend under."""
    geo = spec.geometry
    return _frame_attention.build_frame_memory_attention_mask(
        video_seq_len=geo.video_seq_len + geo.tokens_per_frame,
        action_seq_len=geo.action_horizon,
        video_tokens_per_frame=geo.tokens_per_frame,
        num_condition_frames=condition_frames(spec),
        num_future_delta_tokens=geo.tokens_per_frame,
        num_anchor_condition_frames=1,
        device=torch.device("cpu"))


def test_model_visibility_plan_matches_source(sides):
    """Check that the stored plan has the same mask as the source builder."""
    structural = sides.model.plans[0].structural
    total = sides.model.layout.total
    assert tuple(structural.shape) == (total, total)
    assert structural.dtype is torch.bool
    assert not structural.all()
    assert structural.any()
    assert_same_mask(structural, legacy_structural(sides.spec),
                     "plans[0] against the source")


def test_the_proprio_type_embedding_matches_through_an_optimizer_step():
    """The two affine parameters each receive a gradient and an AdamW update."""
    sides = build_sides()
    mask = padded_text_mask(TEXT_LEN - 2)
    before = run_both(sides, mask)
    with torch.no_grad():
        embedding = sides.legacy.proprio.type_embedding
        assert not embedding.any(), "the shipped initializer is zeros"
        embedding.copy_(torch.randn_like(embedding))
    report = sides.model.load_state_dict(
        internw0_delta_to_arch(sides.legacy.payload()), strict=True)
    assert not report.missing_keys and not report.unexpected_keys
    after = run_both(sides, mask)
    for stream in sides.spec.streams:
        assert_identical(after.engine.states[stream.name].hidden,
                         after.tokens[stream.name],
                         f"{stream.name} exit, nonzero type embedding")
        assert not torch.equal(after.tokens[stream.name],
                               before.tokens[stream.name])

    new = sides.model.condition_encoders["proprio"]
    source = sides.legacy.proprio
    state = sides.batch[sides.spec.condition("proprio").source_key]
    new_token, source_token = new(state), source(state[:, None])
    assert_identical(new_token, source_token, "proprio token")
    readout = torch.randn_like(source_token)
    (new_token * readout).sum().backward()
    (source_token * readout).sum().backward()
    for name in ("weight", "bias", "type_embedding"):
        expected = source.get_parameter(name).grad
        assert expected is not None and expected.any()
        assert_identical(new.get_parameter(name).grad, expected, f"{name} gradient")
    for encoder in (new, source):
        torch.optim.AdamW(encoder.parameters(), lr=1e-3, foreach=False).step()
    for name, expected in source.named_parameters():
        assert_identical(new.get_parameter(name), expected, f"{name} updated")
    assert_identical(new(state), source(state[:, None]), "updated proprio token")

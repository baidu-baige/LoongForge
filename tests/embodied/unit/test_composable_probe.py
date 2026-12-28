# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The diagnostic probes still run, on every provider.

``tools/embodied/composable_probe.py`` reaches into the architecture the way a
debugging session does: provider registry, shrunken geometry, entry stage,
``state_dict`` keys. That makes it the first thing to break when any of those
move, and a broken diagnostic is worse than none, because it gets reached for
exactly when something else is already wrong.

These cases are deliberately thin. They assert that each probe runs and prints
the one line a reader would look for; what the numbers *mean* is the parity
harnesses' job.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from tools.embodied import composable_probe

MODEL_TYPES = ("vpp2_composable", "fastwam_composable", "internw0_delta")
REPO = Path(__file__).resolve().parents[3]


def run(capsys, probe: str, model_type: str, *options: str) -> str:
    """Invoke the CLI the way a shell would and return what it printed.

    Args:
        capsys: Pytest capture fixture.
        probe: Subcommand name.
        model_type: Provider name.
        options: Additional CLI flags.

    Returns:
        Captured stdout.
    """
    assert composable_probe.main([probe, model_type, *options]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("model_type", (*MODEL_TYPES, "wall_wm_2_0_vap"))
def test_the_keys_probe_prints_the_geometry_and_the_state_dict(capsys,
                                                               model_type):
    """Every stream, condition and head is named, and keys carry shapes."""
    spec = composable_probe.tiny_spec(model_type)
    out = run(capsys, "keys", model_type)
    assert "latent_grid=" in out
    for condition in spec.conditions:
        assert f"condition {condition.name}:" in out
    for head in spec.heads:
        assert f"head {head.name}:" in out
    for stream in spec.streams:
        assert f"stream {stream.name}:" in out
        assert f"blocks.{stream.name}." in out
    assert out.count("\n") > 100


def test_keys_probe_respects_paired_stream_names_and_recipe_depth(capsys):
    recipe = REPO / "configs/models/wall_wm_2_0_vap/composable/wall_wm_2_0_vap.yaml"
    out = run(capsys, "keys", "wall_wm_2_0_vap", "--config-file", str(recipe))
    assert "action_dim=20 action_horizon=64" in out
    assert "condition text: kind=CONCAT_TOKENS width=4096" in out
    assert "blocks.video_text.blocks.29.pre_attn_module.main.q.weight" in out
    assert "blocks.action.blocks.29.post_attn_module.main.weight" in out


def test_paired_entry_and_joint_timesteps_follow_the_recipe(capsys):
    recipe = REPO / "configs/models/wall_wm_2_0_vap/composable/wall_wm_2_0_vap.yaml"
    flags = ("--config-file", str(recipe))
    entry = run(capsys, "entry", "wall_wm_2_0_vap", *flags)
    assert "video_text: hidden=(2, 3184," in entry
    assert "action: hidden=(2, 128," in entry
    assert entry.count("rope=") == 2
    out = run(capsys, "timestep", "wall_wm_2_0_vap", *flags)
    assert out.count("matches_layout=True") == 2
    assert "video_text: axes=('ptf_chunk',) shape=(2, 3120)" in out
    assert "action: axes=('ptf_chunk',) shape=(2, 128)" in out


def test_keys_probe_uses_the_recipe_action_vlm_slot_and_depth(capsys):
    recipe = REPO / "configs/models/internw0_delta/composable/internw0_delta.yaml"
    out = run(capsys, "keys", "internw0_delta", "--config-file", str(recipe))
    assert "condition vlm: kind=CROSS_ATTENTION width=2048" in out
    assert "condition action_proprio:" in out
    assert "blocks.action.blocks.29.cross_attn.kv.vlm.k.weight" in out
    assert "blocks.action.blocks.0.cross_attn.kv.text.k.weight" not in out


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_the_entry_probe_prints_one_line_per_stream_and_slot(capsys,
                                                             model_type):
    """Hidden, modulation and RoPE for each stream, plus the context slots."""
    spec = composable_probe.tiny_spec(model_type)
    out = run(capsys, "entry", model_type)
    for stream in spec.streams:
        assert f"{stream.name}: hidden=" in out
    assert out.count("rope=") == len(spec.streams)
    assert "slot text:" in out
    assert "layout=[('video', 0," in out


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_the_timestep_probe_follows_the_streams_own_declaration(capsys,
                                                                model_type):
    """Two outcomes, and which one appears is the spec's decision.

    A provider whose video stream declares no ``token_timestep`` has nothing
    to expand, and the probe has to say so rather than fail; vpp2 is that
    case today. For the other two the probe's whole point is the agreement
    with both legacy formulas, so a ``False`` there is a finding even though
    the probe exits 0.
    """
    scope = composable_probe.tiny_spec(model_type).stream("video").token_timestep
    out = run(capsys, "timestep", model_type)
    if scope is None:
        assert "declares no token_timestep" in out
        return
    assert f"clean_prefix={scope.clean_prefix} " in out
    assert "matches_fastwam=True" in out
    assert "matches_internw0_delta=True" in out
    assert "per-frame input agrees with per-sample input=True" in out


def test_timestep_probe_labels_the_last_video_frame_and_delta_queries(capsys):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        out = run(capsys, "timestep", "internw0_delta")
    rows = dict(line.strip().split("=", 1) for line in out.splitlines() if line.startswith("  "))
    assert all(value > 0 for value in ast.literal_eval(rows["last video frame"]))
    assert rows["delta query count"] == "4"
    assert rows["query modulation matches zero timestep"] == "True"


def test_recipe_probes_materialize_the_required_vlm_mask(capsys):
    recipe = REPO / "configs/models/internw0_delta/composable/internw0_delta.yaml"
    entry = run(capsys, "entry", "internw0_delta", "--config-file", str(recipe))
    assert "slot vlm:" in entry and "mask=(2, 32, 6)" in entry
    out = run(capsys, "timestep", "internw0_delta", "--config-file", str(recipe))
    assert "query modulation matches zero timestep=True" in out


def test_timestep_probe_detects_incorrect_query_modulation(capsys, monkeypatch):
    from loongforge.models.embodied.composable.streams.blocks import WanVideoStream

    original = WanVideoStream._append_delta_queries

    def corrupt_query(self, tokens, t_embed, modulation):
        tokens, result = original(self, tokens, t_embed, modulation)
        result[:, modulation.shape[1]:] += 1
        return tokens, result

    monkeypatch.setattr(WanVideoStream, "_append_delta_queries", corrupt_query)
    output = run(capsys, "timestep", "internw0_delta")
    assert "query modulation matches zero timestep=False" in output


@pytest.mark.parametrize("model_type", ("fastwam_composable", "vpp2_composable"))
def test_video_streams_without_a_delta_segment_own_no_queries(model_type):
    from loongforge.models.embodied.composable.streams.blocks import WanVideoStream

    model = composable_probe.world(composable_probe.tiny_spec(model_type))
    videos = [block for block in model.blocks.values() if isinstance(block, WanVideoStream)]
    assert videos and all(block.future_delta_queries is None for block in videos)
    assert not any("future_delta_queries" in key for key in model.state_dict())

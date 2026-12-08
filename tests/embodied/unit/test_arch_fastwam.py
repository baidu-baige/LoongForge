# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FastWAM's arch entry (``fastwam``): the four seams that make it trainable.

``fastwam`` selects the arch model; the legacy ``FastWAMPolicy`` answers to
``legacy_fastwam``. This file pins that split and that every seam the trainer
reads -- schema, model registry, provider registry and the three data routes --
answers to both keys.
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.embodied.model.arch.factory import (FastwamConfig,
                                                    FastwamModel)
from loongforge.embodied.model.arch.factory.fastwam.spec import _fastwam
from loongforge.embodied.model.arch.spec.core import get_provider
from loongforge.embodied.model.registry import MODEL_REGISTRY
from loongforge.embodied.train.config_map import get_config_path, get_model_schema


def load_config(model_name: str):
    """Reproduce the parser's merge for one model name."""
    schema = get_model_schema(model_name)
    yaml_cfg = OmegaConf.load(get_config_path(model_name))
    merged = OmegaConf.merge(OmegaConf.structured(schema.model_config_cls),
                             yaml_cfg.get("model", {}))
    return OmegaConf.to_object(merged)


def test_arch_owns_fastwam_and_the_legacy_policy_keeps_its_own_key():
    """``fastwam`` is the arch model; ``FastWAMPolicy`` answers to ``legacy_fastwam``."""
    from loongforge.embodied.model.fastwam.modeling_fastwam import FastWAMPolicy

    assert MODEL_REGISTRY["fastwam"] is FastwamModel
    assert MODEL_REGISTRY["legacy_fastwam"] is FastWAMPolicy


def test_schema_row_binds_the_arch_config_and_fastwam_data_config():
    """The schema selects the arch config, and reuses FastWAM's pixel batch."""
    from loongforge.embodied.data.datasets.fastwam.transforms.data_configuration_fastwam \
        import FastWAMDataConfig

    schema = get_model_schema("fastwam")
    assert schema.model_config_cls is FastwamConfig
    assert schema.data_config_cls is FastWAMDataConfig


def test_yaml_merges_and_names_the_model_only_through_the_key():
    """Identity comes from ``--model-name``; the YAML writes no model_type."""
    section = OmegaConf.load(get_config_path("fastwam")).model
    assert "model_type" not in section
    assert "_target_" not in section
    cfg = load_config("fastwam")
    assert cfg.model_type == "fastwam"
    assert cfg.build_spec().model_type == "fastwam"


def test_the_provider_registered_for_fastwam_is_the_family_baseline():
    """No alias is needed any more: ``_fastwam`` already names itself ``fastwam``."""
    from loongforge.embodied.model.arch.spec.core import provider_names

    assert get_provider("fastwam") is _fastwam
    assert "fastwam_arch" not in provider_names()
    spec = get_provider("fastwam")()
    assert spec.model_type == "fastwam"


def test_provider_kwargs_keeps_a_none_proprio_dim():
    """``proprio_dim=None`` is a real value: it drops the condition entirely."""
    cfg = FastwamConfig(proprio_dim=None)
    assert cfg.provider_kwargs()["proprio_dim"] is None
    spec = get_provider("fastwam")(**cfg.provider_kwargs())
    assert [cond.name for cond in spec.conditions] == ["text"]


def test_shipped_yaml_builds_the_libero_geometry():
    """9 pixel frames at ratio 4 over two cameras give 3x14x28 latents."""
    spec = load_config("fastwam").build_spec()
    geometry = spec.geometry
    assert geometry.num_frames == 9
    assert geometry.num_views == 2
    assert geometry.latent_channels == 48
    assert geometry.latent_grid == (3, 14, 28)
    assert geometry.tokens_per_frame == 98
    assert geometry.video_seq_len == 294


def test_shell_trains_both_streams_and_freezes_nothing():
    """FastWAM trains video and action jointly, so no stream is frozen."""
    assert FastwamModel.frozen_streams is None
    assert FastwamModel.active_streams is None
    assert FastwamModel.condition_clips is None
    assert FastwamModel.target_latents is None
    assert FastwamModel.transfer is not None
    assert FastwamModel.config_cls is FastwamConfig


@pytest.mark.parametrize("model_type", ["fastwam", "legacy_fastwam"])
def test_data_routes_resolve_for_both_keys(model_type):
    """Transforms, preprocessor and sampler all key off ``model_cfg.model_type``."""
    import loongforge.embodied.data.datasets.fastwam.transforms  # noqa: F401
    import loongforge.embodied.data.datasets.fastwam.samplers  # noqa: F401
    from loongforge.embodied.data.datasets.fastwam.transforms.fastwam_collator \
        import FastWAMPreprocessor
    from loongforge.embodied.data.datasets.sampler_builder import (
        _SAMPLER_BUILDER_REGISTRY, get_sampler_builder)
    from loongforge.embodied.data.datasets.transforms.collator import (
        _PREPROCESSOR_REGISTRY)
    from loongforge.embodied.data.datasets.transforms.registry import (
        get_transform_builder)

    assert _PREPROCESSOR_REGISTRY[model_type] is FastWAMPreprocessor
    assert get_transform_builder(model_type) is not None
    assert model_type in _SAMPLER_BUILDER_REGISTRY
    assert get_sampler_builder(model_type) is not None


def test_preprocessor_reads_what_the_arch_config_exposes():
    """The collator's four attributes exist on ``FastwamConfig``."""
    from loongforge.embodied.data.datasets.fastwam.transforms.data_configuration_fastwam \
        import FastWAMDataConfig
    from loongforge.embodied.data.datasets.fastwam.transforms.fastwam_collator \
        import FastWAMPreprocessor

    cfg = load_config("fastwam")
    spec = cfg.build_spec()
    assert cfg.action_horizon == spec.geometry.action_horizon
    assert cfg.video_dit_config["text_dim"] == spec.condition("text").width
    data_cfg = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(FastWAMDataConfig),
        OmegaConf.load(get_config_path("fastwam")).data))
    preprocessor = FastWAMPreprocessor.from_config(cfg, data_cfg)
    assert preprocessor.num_video_frames == 9
    assert preprocessor.text_dim == 4096


def test_shell_turns_a_pixel_batch_into_a_joint_loss():
    """End to end on stub towers: a pixel batch in, ``(loss, metrics)`` out."""
    from test_arch_gate import StubVAE

    cfg = FastwamConfig(
        dtype="float32",
        geometry=dict(num_frames=5, frame_height=32, frame_width=32,
                      num_views=1, action_horizon=4,
                      action_video_freq_ratio=2, action_dim=6),
        streams={"video": {"residual_width": 32, "num_heads": 2, "head_dim": 8,
                           "num_layers": 2, "ffn_width": 32},
                 "action": {"residual_width": 16, "num_heads": 2, "head_dim": 8,
                            "num_layers": 2, "ffn_width": 16}})
    spec = cfg.build_spec()
    core = FastwamModel.build_core(spec)
    shell = FastwamModel(cfg, core, vae=StubVAE(spec), image_encoder=None)
    geo = spec.geometry
    batch = {
        "video": torch.rand(2, 3, geo.num_frames, geo.frame_height,
                            geo.frame_width) * 2 - 1,
        "action": torch.randn(2, geo.action_horizon, geo.action_dim),
        "context": torch.randn(2, 5, spec.condition("text").width),
        "proprio": torch.randn(2, geo.action_horizon,
                               spec.condition("proprio").source_width),
        "image_is_pad": torch.zeros(2, geo.num_frames, dtype=torch.bool),
        "action_is_pad": torch.zeros(2, geo.action_horizon, dtype=torch.bool),
    }
    loss, metrics = shell(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert {"loss_video_flow", "loss_action_flow"} <= set(metrics)
    loss.backward()
    for name, parameter in shell.core.named_parameters():
        assert parameter.requires_grad, name
        assert parameter.grad is not None, name

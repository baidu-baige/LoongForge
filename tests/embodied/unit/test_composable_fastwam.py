# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FastWAM's composable entry (``fastwam_composable``): the four seams that make it trainable.

``fastwam_composable`` selects the composable model; the legacy ``FastWAMPolicy`` keeps
``fastwam``. This file pins that split and that every seam the trainer
reads -- catalog entry, model registry, provider registry and the three data
routes -- answers to both keys.
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from loongforge.models.embodied.composable.factory import (FastwamConfig,
                                                    FastwamModel)
from loongforge.models.embodied.composable.factory.fastwam.spec import _fastwam
from loongforge.models.embodied.composable.spec.core import get_provider
from loongforge.models.embodied.composable.streams.sources import ActionChunk, VideoLatents
from loongforge.models.embodied.registry import MODEL_REGISTRY
from loongforge.models.catalog import get_config_path
from loongforge.training.torch_args import _import_catalog_ref

from test_composable_blocks import composable_model_spec


def load_config(model_type: str):
    """Reproduce the parser's merge for one composable model."""
    model_spec = composable_model_spec(model_type)
    yaml_cfg = OmegaConf.load(get_config_path(model_spec))
    merged = OmegaConf.merge(OmegaConf.structured(_import_catalog_ref(model_spec.model_config_cls)),
                             yaml_cfg.get("model", {}))
    return OmegaConf.to_object(merged)


def test_composable_owns_fastwam_and_the_legacy_policy_keeps_its_own_key():
    """``fastwam_composable`` is the composable model; ``FastWAMPolicy`` keeps ``fastwam``."""
    from loongforge.models.embodied.fastwam.modeling_fastwam import FastWAMPolicy

    assert MODEL_REGISTRY["fastwam_composable"] is FastwamModel
    assert MODEL_REGISTRY["fastwam"] is FastWAMPolicy


def test_catalog_entry_binds_the_arch_config_and_fastwam_data_config():
    """The catalog entry selects the composable config, and reuses FastWAM's pixel batch."""
    from loongforge.data.embodied.fastwam.transforms.data_configuration_fastwam \
        import FastWAMDataConfig

    model_spec = composable_model_spec("fastwam_composable")
    assert _import_catalog_ref(model_spec.model_config_cls) is FastwamConfig
    assert _import_catalog_ref(model_spec.data_config_cls) is FastWAMDataConfig


def test_yaml_merges_and_names_the_model_only_through_the_key():
    """Identity comes from ``--model-name``; the YAML writes no model_type."""
    section = OmegaConf.load(get_config_path(composable_model_spec("fastwam_composable"))).model
    assert "model_type" not in section
    assert "_target_" not in section
    cfg = load_config("fastwam_composable")
    assert cfg.model_type == "fastwam_composable"
    assert cfg.build_spec().model_type == "fastwam_composable"


def test_the_provider_registered_for_fastwam_is_the_family_baseline():
    """``_fastwam`` names itself ``fastwam_composable``; the legacy key is not a provider."""
    from loongforge.models.embodied.composable.spec.core import provider_names

    assert get_provider("fastwam_composable") is _fastwam
    assert "fastwam" not in provider_names()
    spec = get_provider("fastwam_composable")()
    assert spec.model_type == "fastwam_composable"


def test_provider_kwargs_keeps_a_none_proprio_dim():
    """``proprio_dim=None`` is a real value: it drops the condition entirely."""
    cfg = FastwamConfig(proprio_dim=None)
    assert cfg.provider_kwargs()["proprio_dim"] is None
    spec = get_provider("fastwam_composable")(**cfg.provider_kwargs())
    assert [cond.name for cond in spec.conditions] == ["text"]


def test_shipped_yaml_builds_the_libero_geometry():
    """9 pixel frames at ratio 4 over two cameras give 3x14x28 latents."""
    spec = load_config("fastwam_composable").build_spec()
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
    spec = load_config("fastwam_composable").build_spec()
    assert isinstance(spec.stream("video").source, VideoLatents)
    assert isinstance(spec.stream("action").source, ActionChunk)
    assert FastwamModel.transfer is not None
    assert FastwamModel.config_cls is FastwamConfig


@pytest.mark.parametrize("model_type", ["fastwam_composable", "fastwam"])
def test_data_routes_resolve_for_both_keys(model_type):
    """Transforms, preprocessor and sampler all key off ``model_cfg.model_type``."""
    import loongforge.data.embodied.fastwam.transforms  # noqa: F401
    import loongforge.data.embodied.fastwam.samplers  # noqa: F401
    from loongforge.data.embodied.fastwam.transforms.fastwam_collator \
        import FastWAMPreprocessor
    from loongforge.data.embodied.sampler_builder import (
        _SAMPLER_BUILDER_REGISTRY, get_sampler_builder)
    from loongforge.data.embodied.transforms.collator import (
        _PREPROCESSOR_REGISTRY)
    from loongforge.data.embodied.transforms.registry import (
        get_transform_builder)
    from loongforge.models.embodied.registry import _auto_import_model_modules

    # Transform discovery imports every data package; the trainer builds the
    # model first, which breaks the gr00t_n1_7 data/model import cycle.
    _auto_import_model_modules()
    assert _PREPROCESSOR_REGISTRY[model_type] is FastWAMPreprocessor
    assert get_transform_builder(model_type) is not None
    assert model_type in _SAMPLER_BUILDER_REGISTRY
    assert get_sampler_builder(model_type) is not None


def test_preprocessor_reads_what_the_arch_config_exposes():
    """The collator's four attributes exist on ``FastwamConfig``."""
    from loongforge.data.embodied.fastwam.transforms.data_configuration_fastwam \
        import FastWAMDataConfig
    from loongforge.data.embodied.fastwam.transforms.fastwam_collator \
        import FastWAMPreprocessor

    cfg = load_config("fastwam_composable")
    spec = cfg.build_spec()
    assert cfg.action_horizon == spec.geometry.action_horizon
    assert cfg.video_dit_config["text_dim"] == spec.condition("text").width
    data_cfg = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(FastWAMDataConfig),
        OmegaConf.load(get_config_path(composable_model_spec("fastwam_composable"))).data))
    preprocessor = FastWAMPreprocessor.from_config(cfg, data_cfg)
    assert preprocessor.num_video_frames == 9
    assert preprocessor.text_dim == 4096


def test_shell_turns_a_pixel_batch_into_a_joint_loss():
    """End to end on stub towers: a pixel batch in, ``(loss, metrics)`` out."""
    from test_composable_gate import StubVAE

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

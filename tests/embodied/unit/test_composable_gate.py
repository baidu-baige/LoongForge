# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The gate: ``--model-name`` → YAML → typed config → composable model.

Everything the other ``test_composable_*`` files check lives inside the ``composable``
package. This file checks the five seams that connect it to the trainer, each of
which fails silently rather than loudly when it breaks:

1. Catalog entries resolve to YAML files that exist and merge cleanly into
   the typed config classes.
2. Data sampling and model geometry agree for each family. VPP2 samples 17
   frames from a 65-frame window; InternW0 encodes a nine-frame window and
   two separate memory frames into a five-frame latent sequence.
3. The model registry maps both composable names onto the one shell, and does *not*
   steal the legacy ``fastwam`` key from ``FastWAMPolicy``.
4. The shell really converts a pixel batch into ``(loss, metrics)`` — with stub
   encoders, because the real VAE allocates its normalisation buffers on CUDA.
5. Each ``diffusion:`` key is one the provider lists for ``resolve_diffusion``
   before it builds the object; any other key raises when the spec is built.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import re
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from omegaconf import OmegaConf
from safetensors.torch import save_file

from loongforge.models.embodied.composable.factory.base import resolve_dtype
from loongforge.models.embodied.composable.factory.fastwam.config import FastwamConfig
from loongforge.models.embodied.composable.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.models.embodied.composable.factory.world_model import WorldModel
from loongforge.models.embodied.composable.heads.flow import NormLinearHead, build_flow_head
from loongforge.models.embodied.composable.losses.protocols import WeightInputs
from loongforge.models.embodied.composable.streams import towers
from loongforge.models.embodied.composable.streams.blocks import (
    QwenVLEncoder,
    QwenVLEncoderConfig,
    qwen_vl_encoder as qwen_vl_encoder_module,
)
from loongforge.data.embodied.internw0_delta.transforms.internw0_delta_transform import (
    build_internw0_transforms,
)
from loongforge.data.embodied.transforms.registry import TransformBuilderContext
from loongforge.training import torch_args as train_parser
from loongforge.training.torch_args import TrainingArgs
from loongforge.data.embodied.vpp2.transforms.data_configuration_vpp2 \
    import VPP2DataConfig
from loongforge.data.embodied.vpp2.transforms.vpp2_collator \
    import VPP2Preprocessor
from loongforge.models.embodied.composable.diffusion.timesteps import UniformShift
from loongforge.models.embodied.composable.factory import (ArchModelConfig,
                                                    VideoStreamFamilyBase,
                                                    VideoStreamFamilyConfig,
                                                    InternW0DeltaArchModel,
                                                    Vpp2ArchModel, Vpp2Config)
from loongforge.models.embodied.composable.losses.loss import WeightRamp
from loongforge.models.embodied.composable.spec.core import Spec
from loongforge.models.embodied.composable.spec.overrides import StreamShift, resolve_diffusion
from loongforge.models.embodied.composable.spec.world import WorldModelSpec
from loongforge.models.embodied.composable.streams.source_cache import CachedSourceRows
from loongforge.models.embodied.composable.streams.sources import (ImageFeatures, LatentClips, SourceContext,
                                                             VideoLatents, encode_latents)
from loongforge.models.embodied.registry import MODEL_REGISTRY
from loongforge.models.catalog import get_config_path
from loongforge.data.embodied.internw0_delta.transforms.data_configuration_internw0_delta import (
    InternW0DataConfig,
)
from loongforge.training.embodied.sft import FinetuneTrainer

from test_composable_blocks import (BATCH, COMPOSABLE_RECIPES, CONTEXT_LEN, TINY_SCALARS, composable_model_spec,
                                    tiny_spec)

ARCH_MODELS = ("vpp2_composable", "internw0_delta")


def catalog_entry(model_name: str) -> SimpleNamespace:
    """The catalog entry for ``model_name`` with its class references imported."""
    spec = composable_model_spec(model_name)
    hook = spec.resolve_model_config
    return SimpleNamespace(
        model_config_cls=train_parser._import_catalog_ref(spec.model_config_cls),
        data_config_cls=train_parser._import_catalog_ref(spec.data_config_cls),
        resolve_model_config=None if hook is None else train_parser._import_catalog_ref(hook),
    )
INTERNW0_OBJECTIVES = ("video_flow", "action_flow", "future_delta", "semantic_future")
INTERNW0_WEIGHTS = (0.5, 1.0, 0.5, 0.1)


def load_config(model_name: str):
    """Reproduce the parser's merge for one model name.

    Mirrors ``training/torch_args.py``: a structured default built from the schema's
    config class, with the YAML ``model:`` section merged on top.

    Args:
        model_name: A composable ``model_type``.

    Returns:
        The materialised model config instance.
    """
    schema = catalog_entry(model_name)
    yaml_cfg = OmegaConf.load(get_config_path(composable_model_spec(model_name)))
    merged = OmegaConf.merge(OmegaConf.structured(schema.model_config_cls),
                             yaml_cfg.get("model", {}))
    return OmegaConf.to_object(merged)


# ---- 1. catalog entries and the YAML merge ----


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_yaml_merges_into_the_typed_config(model_name):
    """The YAML is a set of overrides on the dataclass, not a free-form dict.

    ``OmegaConf.to_object`` on a structured merge rejects unknown keys and wrong
    types, so this one call covers every field name in the file.
    """
    cfg = load_config(model_name)
    assert cfg.model_type == model_name
    assert cfg.build_spec().model_type == model_name


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_model_identity_is_not_written_in_the_yaml(model_name):
    """Rule R5: no YAML line names the model, a class path or a topology.

    ``model_type`` comes from the config subclass default, which the
    ``--model-name`` argument selected through catalog. A file that also
    wrote it would let the two disagree, and the loser would be silent.
    """
    section = OmegaConf.load(get_config_path(composable_model_spec(model_name))).model
    assert "model_type" not in section
    assert "_target_" not in section
    # Trainable DiT weights arrive via ``--pretrained-checkpoint``; ``model_id``
    # is the encoder stack and is a different fact.
    assert "pretrained" not in section


@pytest.mark.parametrize("model_name", ("fastwam_composable", "vpp2_composable", "internw0_delta",
                                        "lingbot_va_composable"))
def test_recipe_geometry_is_hashable(model_name):
    """A YAML list such as ``patch_size: [1, 2, 2]`` reaches the geometry as a tuple.

    Step layouts cache plans keyed on the geometry, and a list field would make
    that key unhashable and the geometry unequal to the provider default.
    """
    geometry = load_config(model_name).build_spec().geometry
    hash(geometry)
    assert isinstance(geometry.patch_size, tuple)


def test_geometry_override_list_becomes_a_tuple():
    from loongforge.models.embodied.composable.spec.overrides import resolve_geometry

    defaults = dict(frame_height=64, frame_width=64, num_frames=5)
    assert resolve_geometry("probe", defaults, {"patch_size": [1, 2, 2]}) == resolve_geometry("probe", defaults, None)


# ---- 2. the frame count the dataset and the VAE have to agree on ----


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_geometry_frame_count_matches_the_dataloader(model_name):
    """Check each family's data-to-geometry frame contract from typed configs."""
    yaml_cfg = OmegaConf.load(get_config_path(composable_model_spec(model_name)))
    schema = catalog_entry(model_name)
    data_cfg = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(schema.data_config_cls), yaml_cfg.data))
    geometry = load_config(model_name).build_spec().geometry
    if model_name == "vpp2_composable":
        assert schema.data_config_cls is VPP2DataConfig
        assert isinstance(data_cfg, VPP2DataConfig)
        assert data_cfg.num_frames == 65
        assert data_cfg.observation_delta_indices == list(range(0, 65, 4))
        assert geometry.num_frames == len(data_cfg.observation_delta_indices) == 17
        assert geometry.latent_grid[0] == 5
        assert geometry.action_video_freq_ratio == data_cfg.action_video_freq_ratio
    else:
        assert isinstance(data_cfg, InternW0DataConfig)
        assert "action_video_freq_ratio" not in yaml_cfg.data
        assert (data_cfg.num_video_frames - 1) * geometry.action_video_freq_ratio == geometry.action_horizon
        assert geometry.num_frames == data_cfg.num_video_frames == 9
        assert (geometry.prefix_latent_frames, geometry.window_latent_frames) == (2, 3)
        assert geometry.latent_grid == (5, 24, 16)


# ---- 3. the registries ----


ARCH_SUBCLASSES = {"vpp2_composable": Vpp2ArchModel,
                   "internw0_delta": InternW0DeltaArchModel}


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_registry_key_resolves_to_its_subclass(model_name):
    """Each composable model owns its registry key, and the key picks that class.

    The two subclasses differ only in ``config_cls`` and ``transfer``, which is
    exactly what a wrong row here would silently swap: the model would build
    and train, then load a checkpoint through the other model's rename table.
    """
    assert MODEL_REGISTRY[model_name] is ARCH_SUBCLASSES[model_name]


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_every_arch_subclass_has_a_transfer(model_name):
    """A registered composable model can warm-start, i.e. ``transfer`` is not None.

    ``load_pretrained`` raises ``NotImplementedError`` when the attribute is
    missing, and the failure arrives at warm-start time on a real checkpoint —
    long after the class was registered and the config was written.
    """
    cls = ARCH_SUBCLASSES[model_name]
    assert cls.transfer is not None
    assert cls.config_cls is not VideoStreamFamilyBase.config_cls


def test_gate_does_not_take_over_the_legacy_fastwam_key():
    """The legacy ``fastwam`` key keeps its own policy class.

    ``@register_model`` decorators stack, so claiming one name too many is a
    one-character mistake that would silently reroute an existing model.
    """
    from loongforge.models.embodied.fastwam.modeling_fastwam import FastWAMPolicy

    assert MODEL_REGISTRY["fastwam"] is FastWAMPolicy


def test_composable_models_take_their_data_packages_preprocessor():
    """Preprocessor lookup is by ``model_type``; each model owns its contract."""
    import loongforge.data.embodied.fastwam.transforms  # noqa: F401
    import loongforge.data.embodied.internw0_delta.transforms  # noqa: F401
    import loongforge.data.embodied.vpp2.transforms  # noqa: F401
    from loongforge.data.embodied.fastwam.transforms.fastwam_collator \
        import FastWAMPreprocessor
    from loongforge.data.embodied.transforms.collator import (
        _PREPROCESSOR_REGISTRY)
    from loongforge.data.embodied.internw0_delta.transforms.internw0_delta_collator \
        import InternW0DeltaPreprocessor
    assert _PREPROCESSOR_REGISTRY["fastwam_composable"] is FastWAMPreprocessor
    assert _PREPROCESSOR_REGISTRY["internw0_delta"] is InternW0DeltaPreprocessor
    assert _PREPROCESSOR_REGISTRY["vpp2_composable"] is VPP2Preprocessor
    assert type(VPP2Preprocessor.from_config(load_config("vpp2_composable"), VPP2DataConfig())) is VPP2Preprocessor
    assert catalog_entry("internw0_delta").data_config_cls is InternW0DataConfig


def test_internw0_uses_a_registered_native_dataset_strategy():
    """Resolve the native reader through the lazy strategy registry."""
    from loongforge.data.embodied.registry import (
        _DATASET_STRATEGY_LOADERS,
        _internw0_delta_strategy_builder,
    )

    assert _DATASET_STRATEGY_LOADERS["internw0_delta"] is _internw0_delta_strategy_builder
    assert _internw0_delta_strategy_builder().__name__ == "build_internw0_delta_dataset"


@pytest.mark.parametrize(
    ("model_name", "strategy", "expected"),
    [
        ("internw0_delta", None, "default"),
        ("internw0_delta", "internw0_delta", "internw0_delta"),
        ("vpp2_composable", None, "default"),
        ("vpp2_composable", "unregistered", "default"),
        ("internw0_delta", "default", "default"),
        ("internw0_delta", "fastwam", "fastwam"),
    ],
)
def test_dataset_strategy_uses_cli_default_or_explicit_value(monkeypatch, model_name, strategy, expected):
    from loongforge.data.embodied import registry
    from loongforge.data.embodied.registry import (
        _DATASET_STRATEGY_LOADERS,
        build_dataset_by_strategy,
    )
    from loongforge.training.torch_args import TrainingArgs, build_arg_parser

    cli = ["--model-name", model_name]
    if strategy is not None:
        cli.extend(("--dataset-strategy", strategy))
    parsed = vars(build_arg_parser().parse_args(cli))
    parsed.pop("overrides")
    args = TrainingArgs(**parsed)

    for name in ("internw0_delta", "default", "fastwam"):
        monkeypatch.setitem(_DATASET_STRATEGY_LOADERS, name, lambda name=name: lambda *_: name)
    monkeypatch.setattr(registry, "_default_strategy_builder", _DATASET_STRATEGY_LOADERS["default"])

    assert build_dataset_by_strategy(load_config(args.model_name), None, args) == expected


def test_internw0_real_yaml_declares_the_frozen_action_vlm_contract():
    """The production YAML selects VLM K/V input and the published width."""
    spec = load_config("internw0_delta").build_spec()

    assert spec.stream("action").cross_kv_slots == ("vlm",)
    assert spec.stream("video").cross_kv_slots == ("text",)
    assert spec.condition("text").mask_key == "context_mask"
    assert spec.condition("vlm").mask_key == "vlm_mask_cache"
    assert spec.condition("vlm").width == 2048
    assert spec.condition("vlm").source_encoder is None
    online = dataclasses.replace(load_config("internw0_delta"),
                                 action_vlm_encoder=QwenVLEncoderConfig(model_path="org/model")).build_spec()
    assert online.condition("vlm").source_encoder.impl is QwenVLEncoder
    assert replace(online.condition("vlm"), source_encoder=None) == spec.condition("vlm")
    assert spec.condition("action_proprio").width == 2048
    assert spec.condition("action_proprio").source_width == 80


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_config_exposes_what_the_collator_reads(model_name):
    """The shared model-derived fields remain available to each data adapter.

    Two of them are properties read back off the built spec rather than fields:
    restating the action horizon or the text width in YAML would let the data
    pipeline and the model disagree by one edit.
    """
    cfg = load_config(model_name)
    assert cfg.action_horizon == cfg.build_spec().geometry.action_horizon
    assert cfg.video_dit_config["text_dim"] == cfg.build_spec().condition("text").width
    assert cfg.tokenizer_max_len > 0
    assert cfg.model_id


# ---- 4. the shell, end to end on stub encoders ----


class StubVAE(torch.nn.Module):
    """Stand-in for the Wan VAE: pixels in, a latent grid of the right shape out.

    The real encoder allocates its mean/std buffers on CUDA at construction
    time, which is why the composable shell takes both encoders by injection.
    """

    def __init__(self, spec: WorldModelSpec) -> None:
        super().__init__()
        self.channels = spec.geometry.latent_channels
        self.grid = spec.geometry.latent_grid
        self.temporal_stride = spec.geometry.vae_temporal_stride
        self.temporal_offset = 0
        self.calls = []

    def encode(self, video: torch.Tensor, tiled: bool = False) -> torch.Tensor:
        """Derive latent time from decoded pixels, including first-frame input."""
        assert video.ndim == 5
        assert (video.shape[2] - 1) % self.temporal_stride == 0
        self.calls.append((tuple(video.shape), video.dtype,
                           torch.is_grad_enabled()))
        frames = ((video.shape[2] - 1) // self.temporal_stride + 1
                  + self.temporal_offset)
        value = video.mean(dim=(1, 2, 3, 4), keepdim=True)
        return value.expand(video.shape[0], self.channels,
                            frames, *self.grid[1:]).clone()

    def forward(self, video: torch.Tensor, *, tiled: bool = False) -> torch.Tensor:
        return self.encode(video, tiled=tiled)


class StubImageEncoder(torch.nn.Module):
    """Stand-in for the CLIP image encoder: one frame in, a token grid out."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width

    def encode_image(self, frames: torch.Tensor) -> torch.Tensor:
        """Return ``[B, CONTEXT_LEN, width]`` for a ``[B, 1, 3, H, W]`` input."""
        assert frames.ndim == 5 and frames.shape[1] == 1
        assert frames.dtype == torch.float16
        assert not torch.is_grad_enabled()
        return torch.randn(frames.shape[0], CONTEXT_LEN, self.width)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.encode_image(frames)


def make_shell(spec: WorldModelSpec) -> Vpp2ArchModel:
    """A shell around ``spec``, wired to stub encoders."""
    from loongforge.models.embodied.composable.factory import Vpp2Config

    core = Vpp2ArchModel.build_core(spec)
    return Vpp2ArchModel(
        Vpp2Config(dtype="float32"), core,
        vae=StubVAE(spec),
        image_encoder=StubImageEncoder(spec.condition("clip_image").width))


@pytest.fixture
def shell() -> Vpp2ArchModel:
    """A vpp2 shell at test width, wired to stub encoders.

    The spec comes from the real provider (so the condition table, visibility
    and loss terms are the production ones) with the widths and geometry shrunk
    — the shell's job is tensor plumbing, which is width-independent.
    """
    cfg = Vpp2Config(
        dtype="float32",
        geometry=dict(num_frames=17, frame_height=32, frame_width=32,
                      num_views=1, action_horizon=4,
                      action_video_freq_ratio=2, action_dim=6),
        streams={
            name: {key.removeprefix(f"{name}_"): value
                   for key, value in TINY_SCALARS.items()
                   if key.startswith(f"{name}_")}
            for name in ("video", "action")
        })
    spec = cfg.build_spec()
    core = Vpp2ArchModel.build_core(spec)
    return Vpp2ArchModel(
        cfg, core,
        vae=StubVAE(spec),
        image_encoder=StubImageEncoder(spec.condition("clip_image").width))


def pixel_batch(shell: Vpp2ArchModel, decoded_frames: int | None = None) -> dict:
    """Build a sample through the current VPP2 collator's to_sample contract."""
    geo = shell.spec.geometry
    text = shell.spec.condition("text")
    frames = geo.num_frames if decoded_frames is None else decoded_frames
    batch = {
        "video": torch.rand(BATCH, 3, frames, geo.frame_height,
                            geo.frame_width * geo.num_views) * 2 - 1,
        "action": torch.randn(BATCH, geo.action_horizon, geo.action_dim),
        "context": torch.randn(BATCH, CONTEXT_LEN, text.width),
        "context_mask": torch.ones(BATCH, CONTEXT_LEN, dtype=torch.bool),
        "proprio": torch.randn(BATCH, geo.action_horizon,
                               shell.spec.condition("proprio").source_width),
        "video_num_frames": torch.full((BATCH,), geo.num_frames),
        "image_is_pad": torch.zeros(BATCH, frames, dtype=torch.bool),
        "action_is_pad": torch.zeros(BATCH, geo.action_horizon,
                                    dtype=torch.bool),
        "proprio_is_pad": torch.zeros(BATCH, geo.action_horizon,
                                     dtype=torch.bool),
    }
    examples = [{key: value[index] for key, value in batch.items()}
                for index in range(BATCH)]
    prepared = VPP2Preprocessor()(examples)
    sample = prepared.to_sample()
    for key, value in batch.items():
        assert torch.equal(sample[key], value), key
    return sample


@pytest.mark.parametrize("decoded_frames", [1, 17])
def test_shell_turns_a_pixel_batch_into_a_scalar_loss(shell, decoded_frames):
    """The trainer-facing contract: a pixel batch in, ``(loss, metrics)`` out."""
    loss, metrics = shell(pixel_batch(shell, decoded_frames=decoded_frames))
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    for term in shell.spec.losses:
        assert metrics[f"loss_{term.name}"].ndim == 0
    assert shell.core.forward.__func__ is WorldModel.forward
    assert {h.source_stream for h in shell.spec.heads} == {"action"}
    assert {"loss", "loss_action", "loss_video"} <= set(metrics)
    assert torch.equal(metrics["loss_action"], loss.detach())
    assert metrics["loss_video"].item() == 0
    assert tuple(term.head for term in shell.spec.losses) == (
        "action_flow",)
    for metric in metrics.values():
        metric = torch.as_tensor(metric)
        assert metric.ndim == 0
        assert torch.isfinite(metric)
    loss.backward()
    for name, parameter in shell.core.named_parameters():
        if name.startswith(("blocks.video.", "heads.video_flow.")):
            assert not parameter.requires_grad, name
            assert parameter.grad is None, name
        else:
            assert parameter.requires_grad, name
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    assert not shell.core.blocks["video"].training
    assert not shell.core.heads["video_flow"].training


def test_shell_fills_one_batch_key_per_stream_and_condition(shell):
    """``encode_batch`` is driven by the spec, not by a per-model key list.

    Stream keys come from ``StreamSpec.batch_key`` and condition keys from
    ``ConditionSpec.source_key``, so adding a condition to a provider cannot
    leave the shell behind.
    """
    encoded = shell.encode_batch(pixel_batch(shell))
    for stream in shell.spec.streams:
        assert stream.batch_key in encoded
    for cond in shell.spec.conditions:
        if cond.enabled:
            assert cond.source_key in encoded


def test_shell_passes_the_declared_masks_through(shell):
    """Mask keys come off the spec (``WorldModelSpec.loss_masks``), arrive as
    bool, and stay absent when the sample has none."""
    horizon = shell.spec.geometry.action_horizon
    sample = pixel_batch(shell)
    sample.pop("action_is_pad")
    assert "action_is_pad" not in shell.encode_batch(sample)
    sample["action_is_pad"] = torch.zeros(BATCH, horizon, dtype=torch.uint8)
    encoded = shell.encode_batch(sample)
    assert encoded["action_is_pad"].dtype is torch.bool
    assert "action_terminal_mask" not in encoded


_FAMILY_DEFAULT_CONDITIONS = {"cond_latent": LatentClips(), "clip_image": ImageFeatures()}


def family_default_shell(shell: Vpp2ArchModel) -> Vpp2ArchModel:
    """The same shell with the family's default sources in place of VPP2's."""
    spec = replace_video_stream(shell.spec, source=VideoLatents())
    spec = dataclasses.replace(spec, conditions=tuple(
        dataclasses.replace(c, source=_FAMILY_DEFAULT_CONDITIONS[c.name]) if c.name in _FAMILY_DEFAULT_CONDITIONS
        else c for c in spec.conditions))
    return Vpp2ArchModel(shell.config, Vpp2ArchModel.build_core(spec),
                         vae=shell.vae, image_encoder=shell.image_encoder)


def stream_source_context(shell, sample: dict, stream: str = "video") -> SourceContext:
    """The context the shell hands ``stream``'s source for ``sample``."""
    entry = shell.spec.stream(stream)
    return shell._source_context(
        sample, key=entry.batch_key, label=f"stream {stream!r}", anchor=None,
        tower=shell._stream_towers.get(stream), declares_tower=entry.source_encoder is not None, pixel_cache={})


@pytest.mark.parametrize("use_family_default", [True, False])
def test_history_pixels_keep_model_rounding_before_vae(
        shell, use_family_default):
    """Every VAE input is rounded to the model dtype first, on both paths.

    The family default encodes the whole target video and then its first
    frame; VPP2's sources encode only the history and observation clips.
    """
    if use_family_default:
        shell = family_default_shell(shell)
    shell._dtype = torch.bfloat16
    sample = pixel_batch(shell)
    history = sample["video"][:, :, :1].clone()
    observed = history + 0.00123
    sample["condition_video"] = history
    sample["condition_observation_video"] = observed
    seen = []
    hook = shell.vae.encode

    def record(video, **kwargs):
        seen.append(video.clone())
        return hook(video, **kwargs)

    shell.vae.encode = record
    shell.encode_batch(sample)
    originals = ((sample["video"], sample["video"][:, :, :1])
                 if use_family_default else (history, observed))
    assert len(seen) == len(originals)
    for actual, original in zip(seen, originals):
        assert actual.dtype == torch.float32
        assert torch.equal(actual, original.bfloat16().float())


def test_full_video_encoder_rejects_valid_short_condition_clip(shell):
    video = pixel_batch(shell)["video"][:, :, :1]
    ctx = stream_source_context(shell, {"video": video})
    assert encode_latents(ctx, video).shape[2] == 1
    with pytest.raises(ValueError, match="geometry says"):
        VideoLatents()(ctx)


def test_family_default_conditions_on_the_first_pixel_frame(shell):
    """With the family sources the target is the full VAE encoding and the i2v
    source is the first pixel frame's latents; the core block then pads them."""
    shell = family_default_shell(shell)
    sample = pixel_batch(shell)
    encoded = shell.encode_batch(sample)
    cond = shell.spec.condition("cond_latent")
    first = encoded[cond.source_key]
    frames = sample["video"].shape[2]
    assert [shape[2] for shape, *_ in shell.vae.calls] == [frames, 1]
    ctx = stream_source_context(shell, sample)
    assert torch.equal(encoded[shell.spec.stream("video").batch_key], encode_latents(ctx, sample["video"]))
    assert torch.equal(first, encode_latents(ctx, sample["video"][:, :, :1]))
    block = shell.core.condition_encoders[cond.name](first)
    assert torch.all(block[:, :4, :1] == 1.0)
    assert torch.all(block[:, :4, 1:] == 0.0)
    assert torch.equal(block[:, 4:, :1], first)
    assert torch.all(block[:, 4:, 1:] == 0.0)


def test_i2v_block_rejects_more_frames_than_the_latent_grid(shell):
    geo = shell.spec.geometry
    frames = geo.latent_grid[0] + 1
    latents = torch.zeros(BATCH, geo.latent_channels, frames,
                          *geo.latent_grid[1:])
    with pytest.raises(ValueError, match=f"{frames} conditioned frames exceed"):
        shell.core.condition_encoders["cond_latent"](latents)


def test_shell_checks_the_latent_grid_against_the_geometry(shell):
    """A VAE that disagrees with the geometry fails here, naming both grids.

    Without this check the mismatch reaches the patch embedding as an
    off-by-one-frame shape error, which reads like a bug in the stream.
    """
    shell.vae.temporal_offset = 1
    with pytest.raises(ValueError) as error:
        shell(pixel_batch(shell))
    height, width = shell.spec.geometry.latent_grid[1:]
    assert str(error.value) == (
        f"VAE produced a ({shell.vae.channels}, 2, {height}, {width}) latent "
        f"block while the geometry says "
        f"({shell.spec.geometry.latent_channels}, 1, {height}, {width}). "
        "Check num_frames / frame_height / frame_width / num_views against "
        "the dataset, not the VAE")


def test_i2v_block_is_four_mask_channels_plus_clean_leading_frames(shell):
    """The 20-channel i2v condition: ``mask(4)`` then the clean condition frames.

    The mask is 1 on the conditioned leading frames and the latent half is zero
    everywhere else, which is how "this frame is given" is told apart from "this
    frame happens to be dark".
    """
    sample = pixel_batch(shell)
    encoded = shell.encode_batch(sample)
    cond = shell.spec.condition("cond_latent")
    latents = encoded[shell.spec.stream("video").batch_key]
    block = shell.core.condition_encoders[cond.name](encoded[cond.source_key])
    assert block.shape == (BATCH, cond.width, *shell.spec.geometry.latent_grid)
    assert cond.width == 4 + latents.shape[1]
    assert torch.all(block[:, :4, :1] == 1.0)
    assert torch.all(block[:, :4, 1:] == 0.0)
    expected = sample["video"][:, :, :1].mean(
        dim=(1, 2, 3, 4), keepdim=True).expand_as(block[:, 4:, :1])
    assert torch.equal(block[:, 4:, :1], expected)
    assert torch.all(block[:, 4:, 1:] == 0.0)
    assert torch.count_nonzero(latents) == 0
    assert shell.vae.calls == [
        ((BATCH, 3, 1, shell.spec.geometry.frame_height,
          shell.spec.geometry.frame_width), torch.float32, False)]


def test_shell_rejects_a_config_of_the_wrong_type():
    """``from_pretrained`` takes the subclass's own ``config_cls``, and says so.

    The gate hands over whatever the catalog entry built, so a wrong entry
    shows up here; the alternative is an ``AttributeError`` on ``build_spec``.
    """
    with pytest.raises(TypeError, match="Vpp2Config"):
        Vpp2ArchModel.from_pretrained(object())


@pytest.fixture
def vpp2_warm_start(monkeypatch):
    spec = tiny_spec("vpp2_composable")
    monkeypatch.setattr(Vpp2Config, "build_spec", lambda self: spec)
    monkeypatch.setattr(
        Vpp2ArchModel, "build_towers",
        classmethod(lambda cls, cfg, spec: {
            "vae": StubVAE(spec),
            "image_encoder": StubImageEncoder(spec.condition("clip_image").width),
        }),
    )
    return Vpp2ArchModel.from_pretrained(Vpp2Config(dtype="float32"))


def test_full_checkpoint_load_without_split_configuration(vpp2_warm_start, tmp_path):
    """The ordinary trainer warm start does not require a projection init checkpoint."""
    from test_composable_transfer import legacy_payload

    model = vpp2_warm_start
    payload = legacy_payload(model.core)
    payload["step"] = 17
    path = tmp_path / "full.pt"
    torch.save(payload, path)
    expected = model.transfer(payload)
    rng = torch.get_rng_state().clone()
    assert model.load_pretrained(path) == 17
    assert torch.equal(torch.get_rng_state(), rng)
    for key, value in model.core.state_dict().items():
        assert torch.equal(value, expected[key]), key


def test_split_checkpoint_respects_model_order_and_configured_projection(vpp2_warm_start, monkeypatch, tmp_path):
    from test_composable_transfer import legacy_payload

    model = vpp2_warm_start
    payload = legacy_payload(model.core)
    expected = model.transfer(payload)
    for stream, key in (("video", "dit"), ("action", "backbone_state_dict")):
        prefix = f"mixtures.{stream}."
        state = {k.removeprefix(prefix): v for k, v in payload["mot"].items() if k.startswith(prefix)}
        torch.save({key: state}, tmp_path / f"{stream}.pt")
    projections = {k: v + 1 for k, v in expected.items() if k.startswith(model.preserved_module_paths)}
    torch.save({"state_dict": projections}, tmp_path / "projection.pt")
    expected.update(projections)
    cfg = dataclasses.replace(model.config, video_checkpoint_path=str(tmp_path / "video.pt"))
    with pytest.raises(ValueError, match="missing.*action"):
        Vpp2ArchModel.from_pretrained(cfg)
    cfg = dataclasses.replace(cfg, action_dit_pretrained_path=str(tmp_path / "action.pt"),
                              projection_init_checkpoint=str(tmp_path / "projection.pt"))
    paths = cfg.split_checkpoint_paths()
    monkeypatch.setattr(Vpp2Config, "split_checkpoint_paths", lambda self: dict(reversed(paths.items())))
    loaded = Vpp2ArchModel.from_pretrained(cfg)
    for key, value in loaded.core.state_dict().items():
        assert torch.equal(value, expected[key]), key
    monkeypatch.setattr(Vpp2Config, "split_checkpoint_paths", lambda self: {"wrong": None})
    with pytest.raises(TypeError, match="wrong"):
        Vpp2ArchModel.from_pretrained(cfg)


def test_removed_projection_seed_is_rejected_by_config_schema():
    from omegaconf.errors import ConfigKeyError

    with pytest.raises(ConfigKeyError, match="projection_seed"):
        OmegaConf.merge(OmegaConf.structured(Vpp2Config), {"projection_seed": 42})


# ---- 5. the family extension points ----


def test_build_core_rejects_a_backend_the_engine_does_not_implement():
    """Backend capability is answered by the engine the family actually runs.

    ``flash`` used to sit in a whitelist next to the spec that no engine
    consulted, so a config naming it passed spec validation and then raised in
    the engine constructor. ``WorldModel.from_spec`` now names the engine and
    its list before any parameter is allocated.
    """
    spec = dataclasses.replace(tiny_spec("vpp2_composable"), attention_backend="flash")
    with pytest.raises(ValueError, match="JointAttentionEngine"):
        Vpp2ArchModel.build_core(spec)


def test_build_core_needs_a_family_base_to_bind_an_engine():
    """A model class whose core options bind no engine has no topology yet.

    The abstract base deliberately binds none: which engine runs the streams
    *is* the topology, and the family base supplies it via ``core_options``.
    """
    class Orphan(VideoStreamFamilyBase):
        core_options = {}

    with pytest.raises(NotImplementedError, match="engine_cls"):
        Orphan.build_core(tiny_spec("vpp2_composable"))


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_every_provider_declares_the_frozen_towers_it_needs(model_name):
    """A tower is declared next to the key it fills, not inferred by name.

    ``build_towers`` reads these two fields, so a provider that forgets one
    would build a shell with ``vae=None`` and fail at the first batch.
    """
    spec = tiny_spec(model_name)
    video = next(s for s in spec.streams if s.name == "video")
    assert video.source_encoder is not None
    assert video.source_encoder.impl is towers.build_wan_vae
    clip = next((c for c in spec.conditions if c.name == "clip_image"), None)
    if clip is not None:
        assert clip.source_encoder.impl is towers.build_wan_clip
        assert spec.condition("cond_latent").source_encoder_stream == video.name


def test_config_only_forwards_explicit_topology_options():
    @dataclass(frozen=True)
    class CustomConfig(ArchModelConfig):
        model_type: str = "fastwam_composable"
        action_width: int = 11
        cache_path: str = "/tmp/cache"

        def provider_kwargs(self):
            return {"action_width": self.action_width}

    assert CustomConfig().build_spec().geometry.action_dim == 11
    assert FastwamConfig().build_spec().model_type == "fastwam_composable"
    with pytest.raises(TypeError, match="abstract"):
        VideoStreamFamilyConfig()
    with pytest.raises(TypeError, match="abstract"):
        ArchModelConfig(model_type="fastwam_composable")


def test_the_shared_config_carries_no_weight_path():
    """Where the frozen towers come from is a family question, not a shared one.

    A VLM-as-a-stream family has no frozen tower at all, so a weight path on
    the shared config would be a field it must leave filled in with a Wan repo
    id it never reads.
    """
    shared = {f.name for f in dataclasses.fields(ArchModelConfig)}
    assert "model_id" not in shared
    assert "compile_vae_encode" not in shared
    assert "model_id" in {f.name for f in
                          dataclasses.fields(VideoStreamFamilyConfig)}


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_provider_kwargs_stops_at_the_family_fields(model_name):
    """Provider arguments exclude runtime and tower settings."""
    cfg = load_config(model_name)
    if model_name == "internw0_delta":
        cfg = dataclasses.replace(cfg, vae_weight_path="/weights/Wan2.2_VAE.pth", require_vae_weights=True,
                                  action_vlm_encoder=QwenVLEncoderConfig(model_path="org/model"),
                                  mot_checkpoint_mixed_attn=True)
    kwargs = cfg.provider_kwargs()
    assert cfg.build_spec().model_type == model_name
    assert "model_id" not in kwargs
    assert "compile_vae_encode" not in kwargs
    topology = {
        "fastwam_composable": {"inference_steps", "action_width", "proprio_dim"},
        "vpp2_composable": {"video_prefix_frames", "inference_steps", "proprio_dim",
                      "action_only_first_frame_fast_path"},
        "internw0_delta": {"rope_base_dtype", "inference_steps", "proprio_dim",
                            "action_vlm_context_width", "cached_video_only", "online_vlm",
                            "vae_scale_dtype"},
    }
    assert set(kwargs) <= topology[model_name]


def replace_video_stream(spec: WorldModelSpec, **changes) -> WorldModelSpec:
    """Rewrite the ``video`` stream in place, inside its attention group.

    ``WorldModelSpec.streams`` is derived from ``attention_groups``, so a
    stream cannot be swapped by ``dataclasses.replace(spec, streams=...)``.

    Args:
        spec: A built spec.
        changes: Field overrides applied to the ``video`` ``StreamSpec``.

    Returns:
        The same spec with its video stream replaced.
    """
    groups = tuple(
        dataclasses.replace(group, streams=tuple(
            dataclasses.replace(s, **changes) if s.name == "video" else s
            for s in group.streams))
        for group in spec.attention_groups)
    return dataclasses.replace(spec, attention_groups=groups)


def stub_towers(spec: WorldModelSpec, seen: dict) -> WorldModelSpec:
    """Swap both ``source_encoder`` specs for stubs that record their path.

    The real builders import the dreamzero VAE and allocate on CUDA, and the
    ``Spec`` holds a direct function reference, so the substitution has to
    happen in the spec rather than by patching the module.

    Args:
        spec: A built spec.
        seen: Dict the stubs write their received path into.

    Returns:
        The same spec with both towers stubbed.
    """
    def fake_vae(*, spec, path):
        seen["vae"] = path
        return StubVAE(spec)

    def fake_clip(*, spec, path):
        seen["clip"] = path
        return StubImageEncoder(1280)

    conditions = tuple(dataclasses.replace(c, source_encoder=Spec(fake_clip))
                       if c.name == "clip_image" else c
                       for c in spec.conditions)
    return dataclasses.replace(
        replace_video_stream(spec, source_encoder=Spec(fake_vae)),
        conditions=conditions)


@pytest.mark.parametrize("case", ("stream", "condition", "duplicate", "missing", "path", "type"))
def test_tower_bindings_are_checked_before_loading_weights(monkeypatch, case):
    seen = {}
    spec = stub_towers(tiny_spec("vpp2_composable"), seen)
    sources = dict(Vpp2ArchModel.tower_sources)
    if case == "stream":
        group, = spec.attention_groups
        video, action = group.streams
        action = replace(action, source_encoder=video.source_encoder)
        spec = replace(spec, attention_groups=(replace(group, streams=(video, action)),))
        expected = "No TowerSource for stream 'action'"
    elif case == "condition":
        encoder = spec.condition("clip_image").source_encoder
        spec = replace(spec, conditions=tuple(
            replace(c, source_encoder=encoder) if c.name == "text" else c for c in spec.conditions
        ))
        expected = "No TowerSource for condition 'text'"
    elif case == "duplicate":
        sources["second"] = sources["image_encoder"]
        expected = "Duplicate TowerSource for condition 'clip_image'"
    elif case in ("path", "type"):
        field = "misspelled" if case == "path" else "compile_vae_encode"
        sources["image_encoder"] = replace(sources["image_encoder"], path_field=field)
        expected = f"TowerSource 'image_encoder'.*{field}"
    else:
        sources["forced"] = replace(sources["image_encoder"], condition="missing", required=True)
        expected = "needs tower 'forced'"
    monkeypatch.setattr(Vpp2ArchModel, "tower_sources", sources)
    with pytest.raises(ValueError, match=expected):
        Vpp2ArchModel.build_towers(Vpp2Config(), spec)
    assert seen == {}


def test_rank_local_towers_require_options_instead_of_a_path_field():
    source = VideoStreamFamilyBase.tower_sources["vae"]
    with pytest.raises(ValueError, match="path_field=None"):
        replace(source, rank_local=True)


def test_direct_invalid_spec_fails_before_any_missing_rank_local_tower_is_planned():
    def reject(spec):
        raise ValueError("invalid test topology")

    class RejectBeforeLoading(Vpp2ArchModel):
        spec_checks = (reject,)
        tower_sources = {
            name: replace(source, rank_local=True, path_field=None)
            for name, source in Vpp2ArchModel.tower_sources.items()
        }
        # Planning a tower would fail on this field before the spec check.
        tower_config_fields = {"vae": {"path": "no_such_field"}}

    core = Vpp2ArchModel.build_core(tiny_spec("vpp2_composable"))
    with pytest.raises(ValueError, match="invalid test topology"):
        RejectBeforeLoading(Vpp2Config(), core)


def test_direct_construction_checks_all_missing_local_towers_before_loading():
    class LocalTowers(Vpp2ArchModel):
        tower_sources = {
            name: replace(source, rank_local=True, path_field=None)
            for name, source in Vpp2ArchModel.tower_sources.items()
        }

        tower_config_fields = {"image_encoder": {"path": "no_such_field"}}

    def unexpected_vae(**kwargs):
        pytest.fail("first local tower was loaded before validating the second")

    spec = replace_video_stream(stub_towers(tiny_spec("vpp2_composable"), {}), source_encoder=Spec(unexpected_vae))
    with pytest.raises(ValueError, match="tower 'image_encoder' option 'path'.*'no_such_field'"):
        LocalTowers(Vpp2Config(), LocalTowers.build_core(spec))


def test_direct_construction_checks_required_local_towers_before_loading():
    class WithRequiredText(Vpp2ArchModel):
        tower_sources = {
            **Vpp2ArchModel.tower_sources,
            "text": replace(Vpp2ArchModel.tower_sources["image_encoder"], condition="text",
                            path_field=None, required=True, rank_local=True),
        }

    cfg = Vpp2Config(dtype="float32")
    spec = stub_towers(tiny_spec("vpp2_composable"), {})
    towers = Vpp2ArchModel.build_towers(cfg, spec)
    core = WithRequiredText.build_core(spec)
    with pytest.raises(ValueError, match="needs tower 'text'.*source_encoder"):
        WithRequiredText(cfg, core, **towers)
    WithRequiredText(cfg, core, **towers, text=nn.Identity())


_TEXT_CACHE = CachedSourceRows(
    indices_key="text_miss_indices", images_key="text_miss_images", view_mask_key="text_miss_view_mask",
    prompts_key="text_miss_prompts", view_names_key="text_miss_view_names", hit_key="text_hit")


def test_cached_source_tower_uses_the_declared_condition_name_and_stays_local_to_the_shell():
    calls = []

    def build_text(*, spec, device, dtype):
        calls.append((device, dtype))
        encoder = nn.Linear(2, 2, device=device, dtype=dtype)
        encoder.context_dim = spec.condition("text").width
        return encoder

    cfg = Vpp2Config(dtype="float32")
    base = stub_towers(tiny_spec("vpp2_composable"), {})
    spec = replace(base, conditions=tuple(
        replace(c, source_cache=_TEXT_CACHE, source_encoder=Spec(build_text)) if c.name == "text" else c
        for c in base.conditions
    ))
    towers = Vpp2ArchModel.build_towers(cfg, spec)
    model = Vpp2ArchModel(cfg, Vpp2ArchModel.build_core(spec), **towers)
    model.train()
    assert calls == [(torch.device("cpu"), torch.float32)]
    assert not towers["text"].training and not towers["text"].weight.requires_grad
    assert not any(k.startswith("text.") for k in model.state_dict())
    assert set(Vpp2ArchModel.build_towers(cfg, base)) == {"vae", "image_encoder"}
    with pytest.raises(ValueError, match="'text' declares a source encoder that was not built"):
        Vpp2ArchModel(cfg, Vpp2ArchModel.build_core(spec), **{**towers, "text": None})
    narrow = nn.Linear(2, 2)
    narrow.context_dim = 2
    with pytest.raises(ValueError, match="'text' encoder context_dim 2 does not match"):
        Vpp2ArchModel(cfg, Vpp2ArchModel.build_core(spec), **{**towers, "text": narrow})


def test_cached_source_cannot_rebind_the_family_clip_condition():
    spec = tiny_spec("vpp2_composable")
    spec = replace(spec, conditions=tuple(
        replace(c, source_cache=replace(_TEXT_CACHE), mask_key="clip_mask") if c.name == "clip_image" else c
        for c in spec.conditions
    ))
    with pytest.raises(ValueError, match="clip_image.*family tower"):
        Vpp2ArchModel(Vpp2Config(), Vpp2ArchModel.build_core(spec), clip_image=None)


@pytest.mark.parametrize("field", ["source_key", "mask_key", "width"])
def test_cached_source_requires_the_keys_and_width_it_fills(field):
    text = tiny_spec("vpp2_composable").condition("text")
    with pytest.raises(ValueError, match="source cache requires source_key, mask_key and width"):
        replace(text, source_cache=_TEXT_CACHE, **{field: None})


def test_cached_source_validates_the_rows_before_the_core_runs():
    cfg = Vpp2Config(dtype="float32")
    base = stub_towers(tiny_spec("vpp2_composable"), {})
    spec = replace(base, conditions=tuple(
        replace(c, source_cache=_TEXT_CACHE) if c.name == "text" else c for c in base.conditions))
    shell = Vpp2ArchModel(cfg, Vpp2ArchModel.build_core(spec), **Vpp2ArchModel.build_towers(cfg, spec))
    batch = pixel_batch(shell)
    encoded = shell.encode_batch(batch)
    assert torch.equal(encoded["context"], batch["context"])
    width = spec.condition("text").width
    with pytest.raises(ValueError, match=f"context must have shape.*D={width}"):
        shell.encode_batch({**batch, "context": batch["context"][..., :1]})
    with pytest.raises(ValueError, match="text_hit must have shape"):
        shell.encode_batch({**batch, "text_hit": torch.ones(1, 2, dtype=torch.bool)})
    with pytest.raises(RuntimeError, match="'text' cache misses require a source encoder"):
        shell.encode_batch({**batch, "text_miss_indices": torch.zeros(1, dtype=torch.long)})


def test_build_towers_injects_the_weight_path_the_family_config_carries():
    """The spec says *which* tower; the family config says *where from*.

    Keeping the path out of the spec is what lets the spec layer stay
    allocation free, so this is the seam where the two meet.
    """
    seen: dict = {}
    spec = stub_towers(tiny_spec("vpp2_composable"), seen)
    towers = Vpp2ArchModel.build_towers(Vpp2Config(model_id="/weights"), spec)
    assert seen == {"vae": "/weights", "clip": "/weights"}
    assert isinstance(towers["vae"], StubVAE)
    assert isinstance(towers["image_encoder"], StubImageEncoder)


def test_vpp2_condition_shares_the_declared_video_encoder():
    spec = stub_towers(tiny_spec("vpp2_composable"), {})
    cond = spec.condition("cond_latent")
    assert cond.source_encoder_stream == "video" and cond.source_encoder is None
    with pytest.raises(ValueError, match="source_encoder_stream.*mutually exclusive"):
        replace(cond, source_encoder=Spec(StubVAE))
    with pytest.raises(ValueError, match="source cache cannot share"):
        replace(cond, source_cache=_TEXT_CACHE)
    cfg = Vpp2Config(dtype="float32")
    shell = Vpp2ArchModel(cfg, Vpp2ArchModel.build_core(spec), **Vpp2ArchModel.build_towers(cfg, spec))
    encoded = shell.encode_batch(pixel_batch(shell))
    assert len(shell.vae.calls) == 1
    assert encoded[cond.source_key].shape[2] == 1


def test_wan_vae_compile_keeps_module_keys_and_forward_hooks(monkeypatch):
    spec = tiny_spec("vpp2_composable")
    vae = StubVAE(spec)
    vae.model = nn.Linear(1, 1)
    calls = []
    compiled = []
    compile_fn = torch.compile

    def eager_compile(fn, **kwargs):
        compiled.append(fn)
        return compile_fn(fn, backend="eager", **kwargs)

    monkeypatch.setattr(torch, "compile", eager_compile)
    shell = Vpp2ArchModel(
        Vpp2Config(dtype="float32", compile_vae_encode=True), Vpp2ArchModel.build_core(spec),
        vae=vae, image_encoder=StubImageEncoder(spec.condition("clip_image").width),
    )
    hook = vae.register_forward_hook(lambda *_: calls.append(True))
    try:
        shell.encode_batch(pixel_batch(shell))
    finally:
        hook.remove()
    assert len(compiled) == 1 and calls == [True]
    assert {k for k in shell.state_dict() if k.startswith("vae.")} == {"vae.model.weight", "vae.model.bias"}


def test_vpp2_refuses_a_shared_condition_with_no_video_tower():
    with pytest.raises(ValueError, match="source_encoder"):
        replace_video_stream(tiny_spec("vpp2_composable"), source_encoder=None)


def test_build_towers_refuses_a_required_stream_with_no_tower():
    spec = replace_video_stream(tiny_spec("fastwam_composable"), source_encoder=None)
    with pytest.raises(ValueError, match="source_encoder"):
        VideoStreamFamilyBase.build_towers(FastwamConfig(), spec)


def test_trainer_iteration_drives_the_loss_weight_ramp():
    """The trainer's ``iteration`` is the core's ``global_step``.

    ``_select_forward_kwargs`` passes ``iteration`` only to a forward that
    names it, and nothing else writes ``global_step`` into the batch. Without
    it every ``WeightRamp`` would stay at its start value: internw0_delta's
    ``track_align`` (0.0 -> 0.1) and any YAML ``warmup_steps`` would never
    train, so a training forward without it raises.
    """
    spec = tiny_spec("vpp2_composable")
    ramp = WeightRamp(start_step=0, end_step=10, start_value=0.0, end_value=1.0)
    spec = replace(spec, losses=tuple(
        replace(loss, ramp=ramp) if loss.head == "action_flow" else loss
        for loss in spec.losses))
    shell = make_shell(spec)
    kwargs = FinetuneTrainer._select_forward_kwargs(SimpleNamespace(model=shell), iteration=5)
    assert kwargs == {"iteration": 5}
    _, metrics = shell(pixel_batch(shell), **kwargs)
    assert metrics["action_flow/weight"] == 0.5
    _, metrics = shell(pixel_batch(shell), iteration=10)
    assert metrics["action_flow/weight"] == 1.0
    with pytest.raises(ValueError, match="no global_step"):
        shell(pixel_batch(shell))


def test_batch_global_step_must_agree_with_the_trainer_iteration(shell):
    """Two step counters that disagree raise instead of one winning silently."""
    batch = {**pixel_batch(shell), "global_step": 3}
    shell(batch, iteration=3)
    with pytest.raises(ValueError, match="disagrees"):
        shell(batch, iteration=4)


# ---- 5. the diffusion: section lands on fields the provider declared ----


def load_config_with(model_name: str, *dotlist: str, drop: tuple[str, ...] = ()):
    """``load_config`` plus command-line overrides, as ``training/torch_args.py`` merges them.

    Args:
        model_name: A composable ``model_type``.
        *dotlist: ``key=value`` overrides under ``model:``, as on the command line.
        drop: ``model:`` sections emptied before merging, to build without them.

    Returns:
        The materialised model config instance.
    """
    schema = catalog_entry(model_name)
    section = OmegaConf.load(get_config_path(composable_model_spec(model_name))).get("model", {})
    for name in drop:
        section[name] = {}
    merged = OmegaConf.merge(OmegaConf.structured(schema.model_config_cls), section,
                             OmegaConf.from_dotlist(list(dotlist)))
    return OmegaConf.to_object(merged)


@pytest.mark.parametrize("model_name", ARCH_MODELS)
def test_shipped_diffusion_section_restates_the_provider_values(model_name):
    """Writing the section after the provider changes nothing by itself.

    Built with and without its ``diffusion:`` section, each model gets equal
    samplers: the shipped YAML only restates the provider's numbers.
    """
    with_section = load_config_with(model_name).build_spec().diffusion
    without = load_config_with(model_name, drop=("diffusion",)).build_spec().diffusion
    assert dict(with_section.timesteps) == dict(without.timesteps)


def test_yaml_shift_reaches_the_sampler_and_the_bsmntw_weight():
    """``diffusion.action.shift`` moves the sampler, and bsmntw follows it.

    Bsmntw normalizes on the shifted training grid and reads the shift off the
    sampler when it is called, so no constant computed from the old shift is
    left behind. An int in YAML lands as a float.
    """
    base = load_config("vpp2_composable").build_spec().diffusion
    moved_spec = load_config_with("vpp2_composable", "diffusion.action.shift=3").build_spec()
    moved = moved_spec.diffusion
    sampler = moved.sampler_for("action")
    assert sampler.distribution == UniformShift(shift=3.0)
    assert type(sampler.distribution.shift) is float
    (loss,) = [loss for loss in moved_spec.losses if loss.head == "action_flow"]
    t = torch.tensor([500.0])
    before = loss.weight_of(WeightInputs(t, base.sampler_for("action"), 1000))
    after = loss.weight_of(WeightInputs(t, sampler, 1000))
    assert not torch.equal(before, after)


@pytest.mark.parametrize("override, error, message", [
    ("diffusion.video.shift=3.0", ValueError, "diffusion.video.shift: stream 'video' has no diffusion keys"),
    ("diffusion.action.num_layers=2", ValueError,
     "diffusion.action.num_layers is not a diffusion key of stream 'action'"),
    ("diffusion.action.weight=0.5", ValueError,
     "diffusion.action.weight is not a diffusion key of stream 'action'"),
    ("diffusion.proprio.shift=1.0", ValueError, "diffusion.proprio.shift: stream 'proprio' has no diffusion keys"),
    ("diffusion.action.shift=true", TypeError, "diffusion.action.shift must be float, got bool"),
    ("diffusion.action.shift=0", ValueError,
     "UniformShift.shift must be positive, got 0.0"),
    ("streams.action.shift=3.0", ValueError, "does not consume ['action_shift']"),
])
def test_a_diffusion_key_that_lands_nowhere_fails_at_build(override, error, message):
    """Wrong section, wrong stream, wrong type or out of range: each one raises.

    The two sections used to be flattened into one keyword table, so
    ``streams.action.shift`` silently moved the action timesteps and a stream
    size written under ``diffusion:`` silently changed the stream.
    """
    with pytest.raises(error, match=re.escape(message)):
        load_config_with("vpp2_composable", override).build_spec()


@dataclass(frozen=True)
class _CappedShift:
    """Stand-in for a distribution a model writes in its own directory."""

    shift: float = 3.0
    t_max: float = 0.95

    def sample(self, shape, *, device, dtype):
        u = torch.rand(shape, device=device, dtype=dtype)
        return (self.shift * u / (1.0 + (self.shift - 1.0) * u)).clamp(max=self.t_max)


@dataclass(frozen=True)
class _ToyVideoDiffusion:
    t_max: float = 0.95
    shift: float = 2.0


@dataclass(frozen=True)
class _ToyActionDiffusion:
    num_steps: int = 10
    shift: float = 5.0


@dataclass(frozen=True)
class _ToyDiffusion:
    video: _ToyVideoDiffusion = _ToyVideoDiffusion()
    action: _ToyActionDiffusion = _ToyActionDiffusion()


def test_a_model_owned_distribution_gets_its_keys_without_common_code():
    """A new distribution needs no marker: its provider hands a typed dataclass to ``resolve_diffusion``.

    YAML overrides the provider's value before the one construction, and the
    provider's defaults dataclass is frozen and unchanged.
    """
    @dataclass(frozen=True)
    class _SingleStreamDiffusion:
        video: _ToyVideoDiffusion = _ToyVideoDiffusion()

    defaults = _SingleStreamDiffusion()
    values = resolve_diffusion("toy", defaults, {"video": {"t_max": 0.9}})
    assert isinstance(values, _SingleStreamDiffusion)
    assert _CappedShift(shift=values.video.shift, t_max=values.video.t_max) == _CappedShift(shift=2.0, t_max=0.9)
    assert defaults == _SingleStreamDiffusion()
    assert resolve_diffusion("toy", defaults, None) == defaults


def test_a_key_type_follows_its_default():
    """The default's type is the key's type: an int key refuses a float, a float key takes an int."""
    defaults = _ToyDiffusion()
    with pytest.raises(TypeError, match=re.escape("diffusion.action.num_steps must be int, got float 4.0")):
        resolve_diffusion("toy", defaults, {"action": {"num_steps": 4.0}})
    resolved = resolve_diffusion("toy", defaults, {"action": {"shift": 3}})
    assert resolved.action.shift == 3.0 and isinstance(resolved.action.shift, float)

    @dataclass(frozen=True)
    class _BadStream:
        other: object = None

    @dataclass(frozen=True)
    class _BadDiffusion:
        action: _BadStream = _BadStream()

    with pytest.raises(TypeError, match=re.escape("default for diffusion.action.other: a diffusion key is float")):
        resolve_diffusion("toy", _BadDiffusion(), None)
    with pytest.raises(TypeError, match="defaults for resolve_diffusion must be a dataclass instance"):
        resolve_diffusion("toy", {"action": {"shift": 5.0}}, None)  # type: ignore[arg-type]


def test_diffusion_blocks_reject_unknown_empty_streams_and_non_mappings():
    """Stream-block shape and empty-block rules match ``streams:`` and ``heads:``.

    An empty block on a valid stream keeps its defaults, whereas an empty block
    on an unknown or key-free stream still raises so ``diffusion: {actoin: {}}``
    cannot pass silently. ``None`` and lists are rejected as non-mappings, and
    unknown or legal key lists are sorted deterministically.
    """
    defaults = _ToyDiffusion()
    assert resolve_diffusion("toy", defaults, {"action": {}}) == defaults
    assert load_config_with("vpp2_composable", "diffusion.action={}").build_spec().diffusion.sampler_for(
        "action").distribution == UniformShift(shift=5.0)
    with pytest.raises(ValueError, match=re.escape("diffusion.actoin: stream 'actoin' has no diffusion keys")):
        resolve_diffusion("toy", defaults, {"actoin": {}})
    with pytest.raises(ValueError, match=re.escape("diffusion.video: stream 'video' has no diffusion keys")):
        load_config_with("vpp2_composable", "diffusion.video={}").build_spec()
    for bad in (None, [1.0], True):
        with pytest.raises(TypeError, match=re.escape(f"diffusion.action must be a mapping, got {type(bad).__name__}")):
            resolve_diffusion("toy", defaults, {"action": bad})
    with pytest.raises(TypeError, match=re.escape("diffusion must be a mapping, got list")):
        resolve_diffusion("toy", defaults, ["action"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=re.escape(
            "diffusion.video got unknown keys ['alpha', 'zeta'] of stream 'video'; "
            "legal diffusion keys are ['shift', 't_max']")):
        resolve_diffusion("toy", defaults, {"video": {"zeta": 1.0, "alpha": 2.0}})
    assert StreamShift(shift=3.0).shift == 3.0


@pytest.fixture
def wan_vae_factory(monkeypatch):
    from loongforge.models.embodied.dreamzero.modules import wan_video_vae

    calls = []

    class Vae(nn.Module):
        def __init__(self, *, z_dim, vae_pretrained_path):
            super().__init__()
            calls.append((z_dim, vae_pretrained_path))
            self.model = nn.Linear(2, 2)
            self.mean = torch.tensor([-0.2289, 0.0132])
            self.std = torch.tensor([0.4765, 1.0364])
            self.scale = [self.mean, 1.0 / self.std]

    monkeypatch.setattr(wan_video_vae, "WanVideoVAE", Vae)
    monkeypatch.setattr(wan_video_vae, "WanVideoVAE38", Vae)
    return calls


def _wan_vae_spec(*, latent_channels=48, spatial_stride=16, temporal_stride=4):
    return SimpleNamespace(
        geometry=SimpleNamespace(
            latent_channels=latent_channels,
            vae_spatial_stride=spatial_stride,
            vae_temporal_stride=temporal_stride,
        ),
    )


def _build_wan_vae(spec, path="", require_weights=False):
    return towers.build_wan_vae(spec=spec, path=path, require_weights=require_weights, strict=require_weights)


@pytest.mark.parametrize("channels,stride,count", [(16, 8, 194), (48, 16, 196)])
def test_vae_meta_state_uses_the_training_geometry_without_a_wrapper(wan_vae_factory, channels, stride, count):
    spec = _wan_vae_spec(latent_channels=channels, spatial_stride=stride)
    state = towers.wan_vae_meta_state(spec.geometry)
    assert len(state) == count and all(t.is_meta for t in state.values())
    assert all(not key.startswith("model.") for key in state)
    spec.geometry.vae_spatial_stride = 4
    for build in (lambda: towers.wan_vae_meta_state(spec.geometry), lambda: _build_wan_vae(spec)):
        with pytest.raises(ValueError, match="vae_spatial_stride"):
            build()
    assert not wan_vae_factory


def test_missing_required_vae_fails_before_initializing_a_tower(tmp_path, wan_vae_factory):
    with pytest.raises(FileNotFoundError, match="Required Wan VAE"):
        _build_wan_vae(_wan_vae_spec(), path=str(tmp_path), require_weights=True)
    assert not wan_vae_factory


@pytest.mark.parametrize("batch_encode", [False, True])
@pytest.mark.parametrize("fp32_channel_norm", [False, True])
def test_vae_batch_and_channel_norm_options_are_independent(monkeypatch, tmp_path, batch_encode, fp32_channel_norm):
    from loongforge.models.embodied.composable.streams.blocks.wan_vae import FP32ChannelRMSNorm
    from loongforge.models.embodied.dreamzero.modules import wan_video_vae as wan

    calls = []

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = wan.RMSNorm(2, images=False)
            self.image = wan.RMSNorm(2)

        def encode(self, x, scale):
            calls.append(x.size(0))
            return self.norm(x)

    trunk = Trunk()
    original = dict(trunk.named_parameters())
    wrapper = SimpleNamespace(model=trunk, mean=torch.zeros(2), std=torch.ones(2))
    monkeypatch.setattr(wan, "WanVideoVAE38", lambda **kwargs: wrapper)
    weights = {name: torch.full_like(p, 1.25) for name, p in original.items()}
    path = tmp_path / "vae.pth"
    torch.save(weights, path)
    vae = towers.build_wan_vae(spec=_wan_vae_spec(), path=str(path), strict=True,
                               batch_encode=batch_encode, fp32_channel_norm=fp32_channel_norm)
    vae.train()
    assert not any(m.training for m in vae.modules())
    assert not any(p.requires_grad for p in vae.parameters())
    assert all(p is original[key] and torch.equal(p, weights[key]) for key, p in trunk.named_parameters())
    expected = FP32ChannelRMSNorm if fp32_channel_norm else wan.RMSNorm
    assert isinstance(trunk.norm, expected) and isinstance(trunk.image, expected)
    x = torch.arange(8, dtype=torch.float32).view(2, 2, 1, 1, 2) / 100
    actual = vae(x)
    assert calls == ([2] if batch_encode else [1, 1])
    if fp32_channel_norm:
        torch.testing.assert_close(actual, x * torch.rsqrt(x.square().mean(1, keepdim=True) + 1e-5) * 1.25)


@pytest.mark.parametrize("invalid", ["bias", "axis", "shape"])
def test_vae_preflights_every_norm_before_replacing_any(monkeypatch, invalid):
    from loongforge.models.embodied.dreamzero.modules import wan_video_vae as wan

    last = wan.RMSNorm(2, channel_first=invalid != "axis", bias=invalid == "bias")
    if invalid == "shape":
        last.gamma = nn.Parameter(torch.ones(2, 2, 1))
    trunk = nn.Sequential(wan.RMSNorm(2), last)
    before = list(trunk)
    monkeypatch.setattr(wan, "WanVideoVAE38", lambda **kwargs: SimpleNamespace(model=trunk))
    with pytest.raises(ValueError, match="channel-first"):
        towers.build_wan_vae(spec=_wan_vae_spec(), fp32_channel_norm=True)
    assert list(trunk) == before


def test_vae_channel_norm_requires_a_supported_trunk(wan_vae_factory):
    with pytest.raises(ValueError, match="48-channel"):
        towers.build_wan_vae(spec=_wan_vae_spec(latent_channels=16, spatial_stride=8), fp32_channel_norm=True)
    assert not wan_vae_factory
    with pytest.raises(ValueError, match="No channel RMSNorm"):
        towers.build_wan_vae(spec=_wan_vae_spec(), fp32_channel_norm=True)


@pytest.mark.parametrize(("channels", "spatial_stride"), [(16, 8), (48, 16)])
def test_vae_rejects_incompatible_temporal_stride_before_initializing(channels, spatial_stride, wan_vae_factory):
    spec = _wan_vae_spec(latent_channels=channels, spatial_stride=spatial_stride, temporal_stride=2)
    with pytest.raises(ValueError, match=r"vae_temporal_stride=2.*requires temporal stride 4"):
        _build_wan_vae(spec)
    assert not wan_vae_factory


@pytest.mark.parametrize("format", ["pth", "safetensors"])
def test_strict_vae_loads_actual_weights_once_and_logs_key_counts(tmp_path, wan_vae_factory, format, caplog):
    state = {"weight": torch.full((2, 2), 3.0), "bias": torch.tensor([4.0, 5.0])}
    path = tmp_path / f"Wan2.2_VAE.{format}"
    if format == "pth":
        torch.save(state, path)
    else:
        save_file(state, str(path))
    with caplog.at_level(logging.INFO, logger=towers.__name__):
        vae = _build_wan_vae(_wan_vae_spec(), path=str(tmp_path), require_weights=True)
    for name, value in vae.model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    assert wan_vae_factory == [(48, str(path))]
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())
    assert f"VAE loaded from {path}; strict=True tensors=2 missing=0 unexpected=0" in caplog.text


def test_wrong_vae_keys_are_rejected_in_training_mode(tmp_path, wan_vae_factory):
    path = tmp_path / "Wan2.2_VAE.pth"
    torch.save({"wrong.weight": torch.ones(2, 2)}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        _build_wan_vae(_wan_vae_spec(), path=str(path), require_weights=True)


def test_shared_vae_default_retains_non_strict_loading(tmp_path, wan_vae_factory, caplog):
    path = tmp_path / "Wan2.2_VAE.pth"
    torch.save({"model_state": {"weight": torch.full((2, 2), 3.0)}}, path)
    with caplog.at_level(logging.INFO, logger=towers.__name__):
        vae = towers.build_wan_vae(spec=_wan_vae_spec(), path=str(tmp_path))
    torch.testing.assert_close(vae.model.weight, torch.full((2, 2), 3.0), rtol=0, atol=0)
    assert "strict=False tensors=1 missing=1 unexpected=0" in caplog.text
    assert wan_vae_factory == [(48, str(path))]


def test_shared_vae_supports_direct_safetensors(tmp_path, wan_vae_factory):
    path = tmp_path / "Wan2.2_VAE.safetensors"
    state = {"weight": torch.full((2, 2), 3.0), "bias": torch.tensor([4.0, 5.0])}
    save_file(state, str(path))
    vae = towers.build_wan_vae(spec=_wan_vae_spec(), path=str(path), require_weights=True, strict=True)
    assert wan_vae_factory == [(48, str(path))]
    for name, value in vae.model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_explicit_test_mode_can_still_initialize_without_weights(wan_vae_factory):
    vae = _build_wan_vae(_wan_vae_spec())
    assert wan_vae_factory == [(48, None)]
    vae.train(True)
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())


def test_internw0_vae_reciprocal_uses_the_training_dtype(wan_vae_factory):
    shared_vae = towers.build_wan_vae(spec=_wan_vae_spec()).to(dtype=torch.bfloat16)
    assert shared_vae.mean.dtype == torch.float32 and shared_vae.std.dtype == torch.float32
    assert set(shared_vae.state_dict()) == {"model.weight", "model.bias"}

    cfg = InternW0DeltaConfig(dtype="bfloat16")
    vae = InternW0DeltaArchModel.build_towers(cfg, cfg.build_spec())["vae"]
    assert vae.mean.dtype == torch.bfloat16 and vae.std.dtype == torch.bfloat16
    expected_scale = 1.0 / vae.std
    assert torch.equal(vae.scale[1], expected_scale)
    assert not torch.equal(vae.scale[1], (1.0 / torch.tensor([0.4765, 1.0364])).to(torch.bfloat16))
    # Subsequent FP32 storage casts (e.g. FSDP master weights) or to_empty keep
    # the pinned recipe scale stats intact.
    vae.to(dtype=torch.float32)
    assert vae.mean.dtype == torch.bfloat16 and torch.equal(vae.scale[1], expected_scale)
    vae.to_empty(device="cpu")
    assert torch.isfinite(vae.scale[1]).all() and torch.equal(vae.scale[1], expected_scale)
    vae.to_empty(device="meta")
    assert vae.mean is None and vae.std is None and vae.scale == []
    vae.to_empty(device="cpu")
    assert vae.mean.device.type == "cpu" and torch.equal(vae.scale[1], expected_scale)


def test_wan_clip_encoder_class_contract_and_eval_mode(monkeypatch):
    from loongforge.models.embodied.dreamzero.modules import wan_video_image_encoder

    calls = []

    from loongforge.models.embodied.composable.streams.blocks import FP32LayerNorm

    class _WanLayerNorm(nn.LayerNorm):
        def forward(self, x):
            raise AssertionError("Wan LayerNorm must be replaced by FP32LayerNorm")

    custom = _WanLayerNorm(3)
    ordinary = nn.LayerNorm(3)

    class FakeVisual(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = custom
            self.ordinary = ordinary
            self.proj = nn.Linear(3, 4)

        def forward(self, pixels, *, use_31_block=False):
            assert use_31_block is True
            x = self.norm(pixels.mean(dim=(2, 3)))
            return self.proj(x)

    class FakeClipModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_size = 4
            self.visual = FakeVisual()

    class FakeClip(nn.Module):
        def __init__(self, *, image_encoder_pretrained_path):
            super().__init__()
            calls.append(image_encoder_pretrained_path)
            self.model = FakeClipModel()
            self.transforms = SimpleNamespace(transforms=[lambda x: x - 0.5])

        def encode_image(self, videos):
            raise AssertionError("The shared tower must own the CLIP contract")

    monkeypatch.setattr(wan_video_image_encoder, "WanImageEncoder", FakeClip)
    monkeypatch.setattr(wan_video_image_encoder, "LayerNorm", _WanLayerNorm)
    encoder = towers.build_wan_clip(spec=_wan_vae_spec()).to(dtype=torch.float16)
    encoder.train(True)
    assert calls == [None]
    assert not encoder.training and not any(p.requires_grad for p in encoder.parameters())
    assert all(k.startswith("model.") for k in encoder.state_dict())
    assert encoder.model.visual.ordinary is ordinary
    assert isinstance(encoder.model.visual.norm, FP32LayerNorm)
    assert encoder.model.visual.norm.weight is custom.weight
    assert encoder.model.visual.norm.bias is custom.bias
    outputs = []
    with encoder.register_forward_hook(lambda module, args, output: outputs.append(output)):
        out = encoder.encode_image(torch.ones(2, 1, 3, 6, 6, dtype=torch.float16))
    assert len(outputs) == 1 and outputs[0] is out
    assert out.shape == (2, 4) and out.dtype == torch.float16
    # Verify the rebound FP32 LayerNorm module itself is picklable (unlike MethodType).
    import pickle

    restored_norm = pickle.loads(pickle.dumps(encoder.model.visual.norm))
    norm_in = torch.ones(2, 3, dtype=torch.float16)
    torch.testing.assert_close(restored_norm(norm_in), encoder.model.visual.norm(norm_in), rtol=0, atol=0)


@pytest.mark.parametrize("batch_encode", [False, True])
def test_wan_vae_tiled_encode_and_direct_callable_towers(monkeypatch, batch_encode):
    from loongforge.models.embodied.dreamzero.modules import wan_video_vae

    tiles = []

    class TinyTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def encode(self, x, scale):
            del scale
            assert x.dtype == self.weight.dtype
            tiles.append(x.shape[-2:])
            return x[:, :1, :1, ::16, ::16] * self.weight

    class TinyVae(nn.Module):
        def __init__(self, *, z_dim, vae_pretrained_path):
            super().__init__()
            del vae_pretrained_path
            self.model = TinyTrunk()
            self.upsampling_factor = 16
            self.z_dim = z_dim
            self.batch_encode = False
            self.mean = torch.zeros(1)
            self.std = torch.ones(1)
            self.scale = [self.mean, 1.0 / self.std]

    monkeypatch.setattr(wan_video_vae, "WanVideoVAE38", TinyVae)
    vae = towers.build_wan_vae(spec=_wan_vae_spec(), batch_encode=batch_encode)
    vae.z_dim = 1
    # A replicated, unsharded VAE can retain FP32 under BF16 core computation.
    out = vae(torch.ones(2, 3, 1, 16, 16, dtype=torch.bfloat16), tiled=True)
    assert out.shape == (2, 1, 1, 1, 1)
    torch.testing.assert_close(out, torch.ones_like(out))
    # Both samples must use the same tile geometry, including a zero-width blend border.
    clips = torch.arange(2 * 3 * 48 * 64, dtype=torch.float32).reshape(2, 3, 1, 48, 64)
    for stride in ((2, 2), (1, 1)):
        tiles.clear()
        out_custom = vae.encode(clips, tiled=True, tile_size=(2, 2), tile_stride=stride)
        assert len(tiles) == (8 if stride == (2, 2) else 12)
        assert all(max(size) <= 32 for size in tiles)
        torch.testing.assert_close(out_custom, clips[:, :1, :, ::16, ::16])
    for stride in ((2, 2), (0, 1), (1, -1)):
        with pytest.raises(ValueError, match="tile_stride"):
            vae(torch.ones(1, 3, 1, 64, 64), tiled=True, tile_size=(1, 1), tile_stride=stride)

    # Compiled WanVaeEncoder is called directly via __call__ without reflection.
    compiled = torch.compile(vae, backend="eager")
    torch.testing.assert_close(compiled(torch.ones(2, 3, 1, 16, 16), tiled=True), out)


@pytest.mark.parametrize(("dtype", "expected"), (("float32", torch.float64), ("bfloat16", torch.bfloat16)))
def test_internw0_config_declares_the_video_rope_base_dtype(dtype, expected):
    spec = InternW0DeltaConfig(dtype=dtype).build_spec()
    assert spec.stream("video").impl.params["rope_base_dtype"] is expected
    assert "rope_base_dtype" not in spec.stream("action").impl.params


def test_internw0_core_options_preserve_family_and_stream_settings():
    class WithCustomNorm(InternW0DeltaArchModel):
        core_options = {
            **InternW0DeltaArchModel.core_options,
            "block_options": {"video": {"qk_norm": False}, "action": {"qk_norm": False}},
        }

    cfg = InternW0DeltaConfig(dtype="bf16", mot_checkpoint_mixed_attn=True)
    core = WithCustomNorm.build_core(tiny_spec("internw0_delta", rope_base_dtype=torch.bfloat16), config=cfg)
    for stream in core.blocks.values():
        assert isinstance(stream.blocks[0].self_attn.norm_q, nn.Identity)
    assert core.blocks["video"].rope_base_dtype == torch.bfloat16
    assert core.blocks["action"].rope_base_dtype == torch.float64
    assert core.engine.checkpoint_mixed_attn
    defaults = WithCustomNorm.build_core(tiny_spec("internw0_delta"))
    assert not defaults.engine.checkpoint_mixed_attn
    assert isinstance(defaults.blocks["video"].blocks[0].self_attn.norm_q, nn.Identity)


def test_declared_config_fields_must_exist_on_the_config():
    class MissingEngineField(InternW0DeltaArchModel):
        engine_option_fields = {"checkpoint_mixed_attn": "no_such_field"}

    with pytest.raises(ValueError, match="engine option 'checkpoint_mixed_attn'.*'no_such_field'"):
        MissingEngineField.build_core(tiny_spec("internw0_delta"), config=InternW0DeltaConfig())


def test_online_vlm_requires_an_action_slot():
    with pytest.raises(ValueError, match="online VLM requires action_vlm_context_width"):
        InternW0DeltaConfig(action_vlm_encoder=QwenVLEncoderConfig(model_path="vlm"))


def test_frozen_wan_towers_preserve_legacy_dcp_state_dict_keys(tmp_path, wan_vae_factory, monkeypatch):
    """Frozen Wan wrappers keep ``vae.model.*`` and ``image_encoder.model.*`` FQNs (INV-3)."""
    import torch.distributed.checkpoint as dcp
    from loongforge.models.embodied.dreamzero.modules import wan_video_image_encoder

    class FakeClip(nn.Module):
        def __init__(self, *, image_encoder_pretrained_path):
            super().__init__()
            self.model = nn.Linear(2, 2)
            self.model.visual = nn.Identity()
            self.transforms = SimpleNamespace(transforms=[lambda x: x])

        def encode_image(self, videos):
            return videos

    monkeypatch.setattr(wan_video_image_encoder, "WanImageEncoder", FakeClip)
    old_shell = nn.Module()
    old_shell.vae = nn.Module()
    old_shell.vae.model = nn.Linear(2, 2)
    old_shell.image_encoder = FakeClip(image_encoder_pretrained_path=None)
    with torch.no_grad():
        old_shell.vae.model.weight.fill_(7.0)
        old_shell.image_encoder.model.weight.fill_(9.0)

    new_shell = nn.Module()
    new_shell.vae = towers.build_wan_vae(spec=_wan_vae_spec())
    new_shell.image_encoder = towers.build_wan_clip(spec=_wan_vae_spec())
    assert set(new_shell.state_dict()) == set(old_shell.state_dict())

    dcp.save({"model": old_shell.state_dict()}, checkpoint_id=str(tmp_path))
    target = new_shell.state_dict()
    dcp.load({"model": target}, checkpoint_id=str(tmp_path))
    new_shell.load_state_dict(target, strict=True)
    torch.testing.assert_close(new_shell.vae.model.weight, old_shell.vae.model.weight)
    torch.testing.assert_close(new_shell.image_encoder.model.weight, old_shell.image_encoder.model.weight)


@pytest.mark.parametrize("configured", (False, True), ids=("provider", "yaml"))
def test_internw0_recipe_declares_its_four_objectives(configured):
    if configured:
        doc = OmegaConf.to_container(
            OmegaConf.load(get_config_path("internw0_delta")), resolve=True
        )
        assert set(doc["model"]["heads"]) == set(INTERNW0_OBJECTIVES)
        assert doc["data"]["num_video_frames"] == 9
        spec = InternW0DeltaConfig(**doc["model"]).build_spec()
    else:
        spec = InternW0DeltaConfig().build_spec()
    assert tuple(h.name for h in spec.heads) == INTERNW0_OBJECTIVES
    assert tuple(loss_spec.name for loss_spec in spec.losses) == INTERNW0_OBJECTIVES
    assert tuple(loss_spec.weight_at(0) for loss_spec in spec.losses) == INTERNW0_WEIGHTS
    assert spec.head("semantic_future").source.layer == 8
    assert spec.head("future_delta").impl.impl is build_flow_head
    assert spec.head("future_delta").impl.params["form"] == "norm_linear"
    assert spec.stream("video").token_timestep.clean_prefix == 3
    assert spec.stream("video").num_layers >= 21


@pytest.mark.parametrize("model_name", ARCH_MODELS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_from_pretrained_assembles_the_declared_core_and_towers(monkeypatch, model_name, dtype):
    cls = ARCH_SUBCLASSES[model_name]
    config = cls.config_cls(dtype=str(dtype).split(".")[-1])
    rope = {"rope_base_dtype": config.provider_kwargs()["rope_base_dtype"]} if model_name == "internw0_delta" else {}
    tiny = tiny_spec(model_name, **rope)
    checked = []
    monkeypatch.setattr(cls, "spec_checks", (*cls.spec_checks, checked.append))
    tower_calls = []
    vae = nn.Linear(1, 1).requires_grad_(False)

    def towers(cls, cfg, spec):
        tower_calls.append((cls, cfg, spec))
        return {"vae": vae, "image_encoder": None}

    monkeypatch.setattr(cls.config_cls, "build_spec", lambda self: tiny)
    monkeypatch.setattr(cls, "build_towers", classmethod(towers))
    # Neither from_pretrained nor build_core is replaced.
    model = cls.from_pretrained(config)
    assert checked == [tiny]
    assert tower_calls == [(cls, config, tiny)]
    assert model.vae is vae and model.image_encoder is None
    assert all(p.dtype == dtype for p in model.core.parameters())
    assert vae.weight.dtype == (cls.tower_dtypes or {}).get("vae", dtype)
    assert any(p.requires_grad for p in model.core.parameters())
    assert type(model.core) is WorldModel
    assert type(model.core.engine) is cls.core_options["engine_cls"]
    model.train()
    assert not model.vae.training
    if model_name == "internw0_delta":
        assert model.core.spec is tiny
        assert isinstance(model.core.heads["future_delta"], NormLinearHead)
        assert set(model.core.heads) == set(INTERNW0_OBJECTIVES)
        assert model.core.captures["video"] == (8, 20)
        geo = tiny.geometry
        assert model.core.layout.range_of("video").length == (geo.padded_seq_len + geo.tokens_per_frame)
        # At frame one the phase equals the quantized frequency base. The second
        # temporal base for head_dim=8 is 1 / 10000**0.5.
        phase = torch.tensor(0.01, dtype=torch.float64 if dtype is torch.float32 else dtype).double()
        expected = torch.polar(torch.ones_like(phase), phase)
        torch.testing.assert_close(
            model.core.blocks["video"]._freqs[geo.tokens_per_frame, 0, 1], expected, rtol=0, atol=0)
    else:
        assert model.core.spec.geometry == tiny.geometry
        assert model.core.frozen_streams == ("video",)
        assert tuple(head.source_stream for head in model.core.spec.heads) == ("action",)


def test_online_config_and_worker_builder_do_not_load_training_towers(monkeypatch):
    def fail_loading(**kwargs):
        pytest.fail("A data-worker builder must not instantiate the online VLM")

    monkeypatch.setattr(qwen_vl_encoder_module, "QwenVLEncoder", fail_loading)
    config = OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(InternW0DeltaConfig),
            OmegaConf.from_dotlist(["action_vlm_context_width=4", "action_vlm_encoder.model_path=/fake/model"]),
        )
    )
    assert isinstance(config.action_vlm_encoder, QwenVLEncoderConfig)
    (transform,) = build_internw0_transforms(
        TransformBuilderContext(
            config, InternW0DataConfig(require_text_embedding_cache=False), TrainingArgs(), None, {}
        )
    )
    assert transform._defer_vlm_online_encoding and transform._vlm_online_encoder is None
    with pytest.raises(ValueError, match="action_vlm_context_width"):
        InternW0DeltaConfig(action_vlm_encoder=QwenVLEncoderConfig(model_path="/model"))


def _parse_internw0_libero_recipe(monkeypatch, *overrides):
    recipe = get_config_path("internw0_delta")
    argv = [
        "train",
        "--model-name",
        "internw0_delta",
        "--config-file",
        str(recipe),
        "data.native_posttrain_recipe=libero",
        *overrides,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(train_parser, setter, lambda _: None)
    return train_parser.parse_train_args()


@pytest.mark.parametrize("overrides,error,message", (
    ((), ValueError, "LIBERO augmentation requires model.action_vlm_encoder.model_path"),
    (("model.action_vlm_encoder.precompute_metadata=false",), ValueError,
     "LIBERO augmentation requires model.action_vlm_encoder.model_path"),
    (("model.action_vlm_encoder.model_path='   '",), ValueError,
     "LIBERO augmentation requires model.action_vlm_encoder.model_path"),
    (("model.action_vlm_encoder.model_path=org/model",), None, ""),
    (("data.libero_augmentation=false", "data.vlm_cache_dir=/cache", "data.defer_vlm_online_encoding=false"), None, ""),
    (("model.action_vlm_context_width=null",), None, ""),
    (("model.action_vlm_encoder.model_path={missing}",), FileNotFoundError, "VLM weights directory does not exist"),
    (("data.libero_augmentation=false",), ValueError, "LIBERO requires .*model_path or data.vlm_cache_dir"),
    (("model.action_vlm_encoder.model_path=org/model", "data.vae_cache_dir=/cache"), ValueError,
     "LIBERO augmentation requires online visual features"),
    (("model.action_vlm_encoder.model_path=org/model", "data.vlm_cache_dir=/cache"), ValueError,
     "LIBERO augmentation requires online visual features"),
    (("model.action_vlm_encoder.model_path={existing}",), None, ""),
    (("data.libero_augmentation=false", "data.require_vlm_cache=true", "data.vlm_cache_dir=/cache"), None, ""),
))
def test_internw0_cli_validates_the_declared_vlm_source(monkeypatch, tmp_path, overrides, error, message):
    monkeypatch.delenv("INTERNW0_DELTA_SOURCE_ROOT", raising=False)
    paths = {"missing": str(tmp_path / "missing"), "existing": str(tmp_path)}
    overrides = tuple(value.format(**paths) for value in overrides)
    if error is None:
        _parse_internw0_libero_recipe(monkeypatch, *overrides)
    else:
        with pytest.raises(error, match=message):
            _parse_internw0_libero_recipe(monkeypatch, *overrides)


def test_internw0_tower_sources_inherit_family_and_prefer_vae_weight_path():
    """InternW0 derives ``tower_sources`` from ``VideoStreamFamilyBase`` and prefers ``vae_weight_path``."""
    assert InternW0DeltaArchModel.tower_sources is VideoStreamFamilyBase.tower_sources
    assert InternW0DeltaArchModel.tower_sources["vae"].stream == "video"
    seen: dict[str, object] = {}

    def fake_vae(*, spec, path="", require_weights=False, strict=False):
        seen["path"] = path
        seen["require_weights"] = require_weights
        seen["strict"] = strict
        vae = StubVAE(spec)
        vae.mean = torch.zeros(1)
        vae.std = torch.ones(1)
        return vae

    spec = replace_video_stream(tiny_spec("internw0_delta"), source_encoder=Spec(fake_vae))
    InternW0DeltaArchModel.build_towers(
        InternW0DeltaConfig(model_id="/fallback", vae_weight_path="/explicit", require_vae_weights=True), spec,
    )
    assert seen == {"path": "/explicit", "require_weights": True, "strict": True}
    InternW0DeltaArchModel.build_towers(InternW0DeltaConfig(model_id="/fallback"), spec)
    assert seen == {"path": "/fallback", "require_weights": False, "strict": False}


@pytest.mark.parametrize("dtype", ["float32", "bf16"])
def test_internw0_spec_declares_the_vae_scale_dtype_of_the_model(dtype):
    vae = InternW0DeltaConfig(dtype=dtype).build_spec().stream("video").source_encoder
    assert vae.impl is towers.build_wan_vae
    assert vae.params == {"scale_dtype": resolve_dtype(dtype)}
    assert InternW0DeltaConfig(dtype=dtype, cached_video_only=True).build_spec().stream("video").source_encoder is None


def test_internw0_build_towers_uses_the_encoder_declared_on_the_vlm_condition():
    cfg = InternW0DeltaConfig(
        dtype="float32", action_vlm_context_width=4, cached_video_only=True,
        action_vlm_encoder=QwenVLEncoderConfig(model_path="/fake/vlm"),
    )
    base = tiny_spec("internw0_delta", action_vlm_context_width=4, cached_video_only=True, online_vlm=True)
    encoder = nn.Identity()
    calls = []

    def build_vlm(*, spec, config, device, dtype):
        calls.append((spec, config, device, dtype))
        return encoder

    conditions = tuple(
        dataclasses.replace(c, source_encoder=Spec(build_vlm)) if c.name == "vlm" else c
        for c in base.conditions
    )
    spec = dataclasses.replace(base, conditions=conditions)
    towers = InternW0DeltaArchModel.build_towers(cfg, spec)
    assert towers["vlm"] is encoder and towers["vae"] is None
    assert calls == [(spec, cfg.action_vlm_encoder, torch.device("cpu"), torch.float32)]


def test_internw0_cache_only_recipe_omits_vae_and_accepts_legacy_state(monkeypatch, wan_vae_factory):
    from test_composable_internw0_delta_training import _latent_shell_sample

    _, cfg, data = _parse_internw0_libero_recipe(
        monkeypatch, "data.require_vae_cache=true", "data.libero_augmentation=false",
        "model.action_vlm_context_width=null", "model.dtype=float32",
    )
    assert data.require_vae_cache and cfg.cached_video_only and cfg.require_vae_weights
    assert cfg.build_spec().stream("video").source_encoder is None
    tiny = tiny_spec("internw0_delta", cached_video_only=True)
    monkeypatch.setattr(InternW0DeltaConfig, "build_spec", lambda _: tiny)
    shell = InternW0DeltaArchModel.from_pretrained(cfg)
    assert shell.vae is None and not wan_vae_factory
    sample = _latent_shell_sample(shell, masked=False)
    encoded = shell.encode_batch(sample)
    assert encoded["video"].shape[2] == tiny.geometry.latent_grid[0]
    raw = dict(video=torch.ones(6, 3, 9, 64, 64), memory_video_anchor=torch.ones(6, 3, 64, 64),
               memory_video_recent=torch.ones(6, 3, 64, 64))
    with pytest.raises(ValueError, match="require_vae_cache"):
        shell.encode_batch(raw)
    legacy = dict(shell.state_dict())
    legacy["vae.model.weight"] = torch.ones(2, 2)
    shell.load_state_dict(legacy, strict=True)
    assert "vae.model.weight" in legacy
    with pytest.raises(RuntimeError, match="Unexpected key"):
        shell.load_state_dict({**legacy, "core.invalid": torch.ones(1)}, strict=True)


@pytest.mark.parametrize("cached", (False, True))
def test_tower_path_field_must_exist_even_when_omitted(monkeypatch, cached):
    model = InternW0DeltaArchModel
    source = replace(model.tower_sources["vae"], path_field="misspelled_field")
    monkeypatch.setattr(model, "tower_sources", {"vae": source})
    cfg = InternW0DeltaConfig(cached_video_only=cached)
    with pytest.raises(ValueError, match="TowerSource 'vae'.*'misspelled_field'"):
        model.build_towers(cfg, cfg.build_spec())


@pytest.mark.parametrize("model_name", ["internw0_delta", "vpp2_composable", "fastwam_composable"])
def test_latent_prefix_belongs_to_provider_only(model_name):
    from loongforge.models.embodied.composable.spec.core import get_provider

    provider = get_provider(model_name)
    assert provider().geometry.prefix_latent_frames == (2 if model_name == "internw0_delta" else 0)
    with pytest.raises(ValueError, match="prefix_latent_frames"):
        provider(geometry={"prefix_latent_frames": 0})


def test_internw0_window_and_memories_have_distinct_vae_contracts():
    cfg = InternW0DeltaConfig(dtype="float32")
    spec = tiny_spec("internw0_delta")
    geo = spec.geometry
    vae = StubVAE(spec)
    shell = InternW0DeltaArchModel(cfg, InternW0DeltaArchModel.build_core(spec, config=cfg), vae=vae)
    video = torch.zeros(1, 3, geo.num_frames, geo.frame_height, geo.frame_width)
    for frames in (video, video[:, :, :1].expand(-1, -1, 17, -1, -1)):
        with pytest.raises(ValueError, match="latent prefix"):
            VideoLatents()(stream_source_context(shell, {"video": frames}))
    assert not vae.calls
    segments = shell.spec.stream("video").source

    def assemble(sample):
        return segments(stream_source_context(shell, sample))

    sample = {"video": video, "memory_video_anchor": video[:, :, 0] + 1, "memory_video_recent": video[:, :, 0] + 2}
    latents = assemble(sample)
    assert [shape[2] for shape, *_ in vae.calls] == [geo.num_frames, 1, 1]
    assert latents.shape[2:] == geo.latent_grid
    anchor, recent, window = latents.split((1, 1, geo.window_latent_frames), dim=2)
    assert anchor.eq(1).all() and recent.eq(2).all() and window.eq(0).all()
    cached = {"memory_video_anchor_latents": anchor, "memory_video_recent_latents": recent, "video_latents": window}
    assert torch.equal(assemble(cached), latents)
    assert len(vae.calls) == 3
    with pytest.raises(ValueError, match="video latents"):
        assemble({**cached, "video_latents": latents})
    with pytest.raises(ValueError, match="memory_video_recent_latents"):
        assemble({**cached, "memory_video_recent_latents": window})


def test_latent_prefix_requires_a_segment_source():
    """The family's plain ``VideoLatents`` cannot fill a latent prefix."""
    cfg = InternW0DeltaConfig(dtype="float32")
    spec = replace_video_stream(tiny_spec("internw0_delta"), source=VideoLatents())
    shell = InternW0DeltaArchModel(cfg, InternW0DeltaArchModel.build_core(spec, config=cfg), vae=StubVAE(spec))
    geo = spec.geometry
    with pytest.raises(ValueError, match="cannot supply a latent prefix"):
        shell.encode_batch({"video": torch.zeros(1, 3, geo.num_frames, geo.frame_height, geo.frame_width)})


def test_internw0_nondefault_window_controls_noising_and_supervision():
    spec = InternW0DeltaConfig(geometry={"num_frames": 13}).build_spec()
    assert spec.geometry.window_latent_frames == 4 and spec.geometry.latent_grid[0] == 6
    assert spec.diffusion.noising_for("video").frame_start == 2
    assert spec.stream("video").token_timestep.clean_prefix == 3
    assert spec.loss_mask_of("video").resolved_frame_range == (1, 4)
    assert spec.head("future_delta").impl.params["output_groups"] == 3


def test_pixel_encoding_reports_absent_vae():
    cfg = InternW0DeltaConfig(dtype="float32")
    shell = InternW0DeltaArchModel(cfg, InternW0DeltaArchModel.build_core(tiny_spec("internw0_delta")),
                                   vae=None, image_encoder=None)
    clip = torch.zeros(1, 3, 1, 16, 16)
    with pytest.raises(RuntimeError, match="frozen tower 'vae'.*not built"):
        shell.encode_batch({"video": clip, "memory_video_anchor": clip, "memory_video_recent": clip})


def test_cache_only_schema_omits_online_vlm_even_with_a_weight_path(monkeypatch):
    _, cfg, data = _parse_internw0_libero_recipe(
        monkeypatch, "data.require_vae_cache=true", "data.require_vlm_cache=true",
        "data.libero_augmentation=false", "model.action_vlm_encoder.model_path=/unused/vlm",
    )
    assert data.require_vlm_cache and not cfg.has_online_vlm
    spec = cfg.build_spec()
    assert spec.condition("vlm").width == cfg.action_vlm_context_width
    assert spec.condition("vlm").source_encoder is None
    assert InternW0DeltaArchModel.build_towers(cfg, spec)["vlm"] is None


@pytest.mark.parametrize("overrides,message", (
    (("data.native_posttrain_recipe=null", "data.native_pretrain=true"),
     "native pretraining requires online VLM"),
    (("data.native_posttrain_recipe=robotwin", "data.norm_stats_path=/stats.json"),
     "native posttrain augmentation requires online VLM"),
    (("model.model_type=vpp2_composable",),
     "selects model family 'internw0_delta'"),
))
def test_schema_resolver_rejects_conflicts_before_setting_globals(monkeypatch, overrides, message):
    """Schema-bound validation runs before global config singletons are populated."""
    called: list[str] = []
    recipe = get_config_path("internw0_delta")
    monkeypatch.setattr(sys, "argv", [
        "train", "--model-name", "internw0_delta", "--config-file", str(recipe), *overrides,
    ])
    for setter in ("set_training_args", "set_model_config", "set_data_config"):
        monkeypatch.setattr(train_parser, setter, lambda _, name=setter: called.append(name))
    with pytest.raises(ValueError, match=message):
        train_parser.parse_train_args()
    assert called == []

    assert catalog_entry("vpp2_composable").resolve_model_config is None
    vpp2_name, vpp2_recipe = COMPOSABLE_RECIPES["vpp2_composable"]
    monkeypatch.setattr(sys, "argv", ["train", "--model-name", vpp2_name, "--config-file", vpp2_recipe])
    _, vpp2_model_cfg, _ = train_parser.parse_train_args()
    assert vpp2_model_cfg.model_type == "vpp2_composable" and len(called) == 3


@pytest.mark.parametrize("model_name", ("vpp2_composable", "fastwam_composable"))
def test_pixel_batch_encoding_does_not_need_core_parameters(model_name):
    class ParameterlessCore(nn.Module):
        def frozen_module_paths(self):
            return ()

    model_cls = MODEL_REGISTRY[model_name]
    config = model_cls.config_cls(dtype="float32")
    core = ParameterlessCore()
    core.spec = tiny_spec(config.model_type)
    shell = model_cls(config, core, vae=StubVAE(core.spec))
    sample = pixel_batch(shell)
    if config.model_type == "vpp2_composable":
        sample["clip_fea"] = torch.randn(BATCH, CONTEXT_LEN, core.spec.condition("clip_image").width)
    encoded = shell.encode_batch(sample)
    assert encoded["video"].device == sample["video"].device
    assert torch.equal(encoded["action"], sample["action"])

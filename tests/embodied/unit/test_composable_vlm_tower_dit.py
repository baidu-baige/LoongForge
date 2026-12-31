# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Training path and mask routing for the tower-conditioned DiT family."""

from dataclasses import dataclass

import pytest
import torch
from torch import nn

from loongforge.models.embodied.composable.diffusion.schedule import RectifiedFlow
from loongforge.models.embodied.composable.diffusion.spec import DiffusionSpec
from loongforge.models.embodied.composable.diffusion.timesteps import BetaDist, TimestepSampler
from loongforge.models.embodied.composable.factory import VlmTowerDitFamilyBase, VlmTowerDitFamilyConfig
from loongforge.models.embodied.composable.factory.base import TowerSource
from loongforge.models.embodied.composable.factory.vlm_tower_dit_core import VlmTowerDitCore, alternating_masks
from loongforge.models.embodied.composable.geometry.spec import GeometrySpec
from loongforge.models.embodied.composable.heads.hidden_ref import HiddenStateRef
from loongforge.models.embodied.composable.heads.spec import HeadSpec
from loongforge.models.embodied.composable.losses.loss import LossMaskSpec, LossSpec, MaskedElementMSE, MaskedMean
from loongforge.models.embodied.composable.spec.arch import ArchSpec
from loongforge.models.embodied.composable.spec.core import Spec
from loongforge.models.embodied.composable.streams.conditions import ConditionSpec, InjectionKind
from loongforge.models.embodied.composable.streams.engine import AttentionGroup
from loongforge.models.embodied.composable.streams.sources import BatchSource, ConditionedChunk
from loongforge.models.embodied.composable.streams.spec import StreamSpec


@pytest.mark.parametrize("interval,expected", [(1, "TTTT"), (2, "TITI"), (3, "TIIT")])
def test_masks(interval, expected):
    valid = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]])
    images = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1]])
    masks = alternating_masks(valid, images, 8, interval)
    assert masks[1::2] == (None,) * 4
    for mask, kind in zip(masks[::2], expected):
        assert torch.equal(mask, (images == (kind == "I")) & valid.bool())
    with pytest.raises(ValueError, match="positive"):
        alternating_masks(valid, images, 4, 0)


@dataclass(frozen=True)
class TinyConfig(VlmTowerDitFamilyConfig):
    def provider_kwargs(self):
        return {}


class Source(BatchSource):
    @property
    def requires_tower(self):
        return True

    def __call__(self, ctx):
        return ctx.run_tower(ctx.require("pixels"))


class Tower(nn.Module):
    def forward(self, pixels):
        assert not torch.is_grad_enabled()
        return pixels * 2, pixels[..., 0] > 0, pixels[..., 1] > 0


class Shell(VlmTowerDitFamilyBase):
    tower_sources = {"tower": TowerSource(condition="context", path_field=None)}
    tower_dtypes = {"tower": torch.float32}


def tiny_spec(block, head, encoder=None):
    geometry = GeometrySpec(action_dim=3, action_horizon=4, static_seq_len=4, vae_spatial_stride=0,
                            vae_temporal_stride=0, latent_channels=0)
    stream = StreamSpec("action", block, 8, 2, 4, 4, cross_kv_slots=("context",),
                        source=ConditionedChunk(), timestep_embed_width=8, raw_ndim=3)
    cond = ConditionSpec("context", InjectionKind.CROSS_ATTENTION, ("action",), width=12, encoder=encoder,
                         source_key="features", mask_key="valid", source_encoder=Spec(Tower), source=Source())
    sampler = TimestepSampler(BetaDist(1.5, 1.0, one_minus=True, scale=0.999))
    return ArchSpec(
        "tower_test", geometry, (AttentionGroup(streams=(stream,), num_layers=4),), conditions=(cond,),
        diffusion=DiffusionSpec(timesteps=(("action", sampler),), schedule=RectifiedFlow(velocity_sign=-1)),
        heads=(HeadSpec("flow", head, HiddenStateRef(stream="action"), output_width=3),),
        losses=(LossSpec("flow", head="flow", objective=MaskedElementMSE(), reducer=MaskedMean(eps=1e-6),
                         loss_mask=LossMaskSpec("pad", valid_key="action_mask")),),
    )


def test_encode_and_reduce():
    spec = tiny_spec(Spec(nn.Identity), Spec(nn.Identity))
    core = VlmTowerDitCore.from_spec(spec, engine_cls=None, engine_options={}, block_options={},
                                    active_streams=None, frozen_streams=())
    core.register_parameter("anchor", nn.Parameter(torch.ones(())))
    shell = Shell(TinyConfig(dtype="float32"), core, tower=Tower())
    pixels = torch.randn(2, 5, 12)
    actions = torch.randn(2, 4, 3)
    mask = torch.rand_like(actions) > 0.3
    batch = shell.encode_batch(dict(pixels=pixels, action=actions, action_mask=mask,
                                    state=torch.randn(2, 1, 5), embodiment_id=torch.arange(2)))
    assert torch.equal(batch["features"], pixels * 2)
    assert torch.equal(batch["valid"], pixels[..., 0] > 0)
    assert torch.equal(batch["image_mask"], pixels[..., 1] > 0)
    total, _ = core.compute_losses(actions, torch.zeros_like(actions), batch)
    torch.testing.assert_close(total, (actions.square() * mask).sum() / (mask.sum() + 1e-6))


@pytest.mark.parametrize("dropout", [0., 0.2])
def test_training_parity(dropout):
    pytest.importorskip("diffusers")
    from transformers import BatchFeature

    from loongforge.models.embodied.composable.heads.flow import CategoryFlowHead
    from loongforge.models.embodied.composable.streams.blocks.vl_dit import CategoryDiTStream, VlConditionEncoder
    from loongforge.models.embodied.gr00t_n1_7.model_configuration_gr00t_n1_7 import GrootN1d7Config
    from loongforge.models.embodied.gr00t_n1_7.modeling_gr00t_n1_7 import Gr00tN1d7ActionHead

    torch.manual_seed(31)
    cfg = GrootN1d7Config(
        max_num_embodiments=3, max_action_dim=3, max_state_dim=5, input_embedding_dim=8, hidden_size=6,
        max_seq_len=9, backbone_embedding_dim=12, state_dropout_prob=dropout, action_horizon=4,
        diffusion_model_cfg=dict(num_attention_heads=2, attention_head_dim=4, num_layers=4, output_dim=6,
                                 interleave_self_attention=True, positional_embeddings=None, dropout=dropout),
        vl_self_attention_cfg=dict(num_attention_heads=3, attention_head_dim=4, num_layers=2,
                                   positional_embeddings=None, dropout=dropout),
    )
    ref = Gr00tN1d7ActionHead(cfg)
    spec = tiny_spec(
        Spec(CategoryDiTStream, dict(categories=3, state_dim=5, hidden_size=6, max_seq_len=9,
                                     state_dropout=dropout, dropout=dropout)),
        Spec(CategoryFlowHead, dict(categories=3, hidden_size=6)),
        Spec(VlConditionEncoder, dict(heads=3, depth=2, dropout=dropout)),
    )
    core = VlmTowerDitCore(spec)
    modules = [(ref.model, core.blocks.action.model), (ref.action_encoder, core.blocks.action.action_encoder),
               (ref.state_encoder, core.blocks.action.state_encoder),
               (ref.position_embedding, core.blocks.action.position_embedding),
               (ref.action_decoder, core.heads.flow.action_decoder), (ref.vlln, core.condition_encoders.context.vlln),
               (ref.vl_self_attention, core.condition_encoders.context.vl_self_attention)]
    for old, new in modules:
        new.load_state_dict(old.state_dict(), strict=True)
    layers = [*modules, (ref.model.timestep_encoder, core.blocks.action.model.timestep_encoder)]
    layers.extend(zip(ref.model.transformer_blocks, core.blocks.action.model.transformer_blocks))
    layers.extend(zip(ref.vl_self_attention.transformer_blocks,
                      core.condition_encoders.context.vl_self_attention.transformer_blocks))
    recorded = [[], []]
    for pair in layers:
        for module, outputs in zip(pair, recorded):
            module.register_forward_hook(lambda m, args, out, dst=outputs: dst.append(out.detach()))
    reference_masks, actual_masks, buckets = [], [], []
    for layer in ref.model.transformer_blocks:
        layer.register_forward_pre_hook(
            lambda m, args, kw: reference_masks.append(kw["encoder_attention_mask"]), with_kwargs=True)
    for layer in core.blocks.action.model.transformer_blocks:
        layer.register_forward_pre_hook(lambda m, args: actual_masks.append(args[2]))
    core.blocks.action.action_encoder.register_forward_pre_hook(lambda m, args: buckets.append(args[1]))
    actions = torch.randn(2, 4, 3)
    inputs = dict(action=actions, state=torch.randn(2, 1, 5), embodiment_id=torch.tensor([2, 0]),
                  action_mask=torch.rand_like(actions) > 0.3)
    features = torch.randn(2, 5, 12)
    valid = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    images = torch.tensor([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1]], dtype=torch.bool)
    tower = BatchFeature(dict(backbone_features=features, backbone_attention_mask=valid, image_mask=images))
    ref._split_time_buf = torch.tensor([0., 0.9999])
    torch.manual_seed(13)
    expected = ref(tower, BatchFeature(inputs)).loss
    torch.manual_seed(13)
    actual, _ = core(dict(**inputs, features=features, valid=valid, image_mask=images), timestep=ref._split_time_buf)
    assert torch.equal(buckets[0], torch.tensor([0, 999]))
    assert len(actual_masks) == 4
    for old, new in zip(reference_masks, actual_masks, strict=True):
        if old is None:
            assert new is None
        else:
            assert torch.equal(new, old)
    assert len(recorded[0]) == len(layers)
    for old, new in zip(*recorded, strict=True):
        torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for old, new in modules:
        for name, param in old.named_parameters():
            torch.testing.assert_close(new.get_parameter(name).grad, param.grad, rtol=1e-5, atol=1e-6)


def write_tiny_qwen(tmp_path):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    cfg = Qwen3VLConfig(
        image_token_id=5, video_token_id=6, vision_start_token_id=7, vision_end_token_id=8,
        vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=16,
                           patch_size=2, temporal_patch_size=1, spatial_merge_size=2, num_position_embeddings=16,
                           deepstack_visual_indexes=[]),
        text_config=dict(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                         rope_parameters=dict(rope_type="default", rope_theta=10000., mrope_section=[2, 1, 1])),
    )
    Qwen3VLForConditionalGeneration(cfg).save_pretrained(tmp_path)


def test_qwen_tower(tmp_path):
    pytest.importorskip("diffusers")

    from loongforge.models.embodied.composable.streams.towers import build_qwen3_vl
    from loongforge.models.embodied.gr00t_n1_7.modules.qwen3_backbone import Qwen3Backbone

    write_tiny_qwen(tmp_path)
    tower = build_qwen3_vl(spec=tiny_spec(Spec(nn.Identity), Spec(nn.Identity)),
                           model_name=str(tmp_path), select_layer=1)
    assert len(tower.model.language_model.layers) == 1
    assert not any(p.requires_grad for p in tower.parameters())
    pixels = torch.randn(4, 12)
    inputs = dict(input_ids=torch.tensor([[7, 5, 8, 3, 0]]), attention_mask=torch.tensor([[1, 1, 1, 1, 0]]),
                  image_grid_thw=torch.tensor([[1, 2, 2]]))
    features, valid, images = tower(pixels, **inputs)
    legacy = Qwen3Backbone(model_name=str(tmp_path), select_layer=1).eval()
    result = legacy(legacy.prepare_input(dict(**inputs, pixel_values=pixels)))
    assert features.dtype == torch.float32
    torch.testing.assert_close(features, result.backbone_features)
    assert torch.equal(valid, result.backbone_attention_mask)
    assert torch.equal(images, result.image_mask)

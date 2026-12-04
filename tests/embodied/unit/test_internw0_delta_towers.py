# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Frozen VAE loading must be concrete and auditable for training recipes."""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import save_file

from loongforge.embodied.model.arch import towers
from loongforge.embodied.model.arch.factory.internw0_delta.config import InternW0DeltaConfig
from loongforge.embodied.model.arch.factory.internw0_delta.modeling import InternW0DeltaArchModel


@pytest.fixture
def fake_factory(monkeypatch):
    from loongforge.embodied.model.dreamzero.modules import wan_video_vae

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


def _spec(*, latent_channels=48, spatial_stride=16, temporal_stride=4):
    return SimpleNamespace(
        geometry=SimpleNamespace(
            latent_channels=latent_channels,
            vae_spatial_stride=spatial_stride,
            vae_temporal_stride=temporal_stride,
        ),
    )


def _build_vae(spec, path="", require_weights=False):
    return towers.build_wan_vae(spec=spec, path=path, require_weights=require_weights, strict=require_weights)


def test_missing_required_vae_fails_before_initializing_a_tower(tmp_path, fake_factory):
    with pytest.raises(FileNotFoundError, match="Required Wan VAE"):
        _build_vae(_spec(), path=str(tmp_path), require_weights=True)
    assert not fake_factory


@pytest.mark.parametrize(("channels", "spatial_stride"), [(16, 8), (48, 16)])
def test_vae_rejects_incompatible_temporal_stride_before_initializing(channels, spatial_stride, fake_factory):
    spec = _spec(latent_channels=channels, spatial_stride=spatial_stride, temporal_stride=2)
    with pytest.raises(ValueError, match=r"vae_temporal_stride=2.*requires temporal stride 4"):
        _build_vae(spec)
    assert not fake_factory


@pytest.mark.parametrize("format", ["pth", "safetensors"])
def test_strict_vae_loads_actual_weights_once_and_logs_key_counts(tmp_path, fake_factory, format, caplog):
    state = {"weight": torch.full((2, 2), 3.0), "bias": torch.tensor([4.0, 5.0])}
    path = tmp_path / f"Wan2.2_VAE.{format}"
    if format == "pth":
        torch.save(state, path)
    else:
        save_file(state, str(path))
    with caplog.at_level(logging.INFO, logger=towers.__name__):
        vae = _build_vae(_spec(), path=str(tmp_path), require_weights=True)
    for name, value in vae.model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    assert fake_factory == [(48, str(path))]
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())
    assert f"VAE loaded from {path}; strict=True tensors=2 missing=0 unexpected=0" in caplog.text


def test_wrong_vae_keys_are_rejected_in_training_mode(tmp_path, fake_factory):
    path = tmp_path / "Wan2.2_VAE.pth"
    torch.save({"wrong.weight": torch.ones(2, 2)}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        _build_vae(_spec(), path=str(path), require_weights=True)


def test_shared_vae_default_retains_non_strict_loading(tmp_path, fake_factory, caplog):
    path = tmp_path / "Wan2.2_VAE.pth"
    torch.save({"model_state": {"weight": torch.full((2, 2), 3.0)}}, path)
    with caplog.at_level(logging.INFO, logger=towers.__name__):
        vae = towers.build_wan_vae(spec=_spec(), path=str(tmp_path))
    torch.testing.assert_close(vae.model.weight, torch.full((2, 2), 3.0), rtol=0, atol=0)
    assert "strict=False tensors=1 missing=1 unexpected=0" in caplog.text
    assert fake_factory == [(48, str(path))]


def test_shared_vae_supports_direct_safetensors(tmp_path, fake_factory):
    path = tmp_path / "Wan2.2_VAE.safetensors"
    state = {"weight": torch.full((2, 2), 3.0), "bias": torch.tensor([4.0, 5.0])}
    save_file(state, str(path))
    vae = towers.build_wan_vae(spec=_spec(), path=str(path), require_weights=True, strict=True)
    assert fake_factory == [(48, str(path))]
    for name, value in vae.model.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_explicit_test_mode_can_still_initialize_without_weights(fake_factory):
    vae = _build_vae(_spec())
    assert fake_factory == [(48, None)]
    assert not vae.training and not any(p.requires_grad for p in vae.parameters())


def test_shell_vae_options_are_not_structural_provider_arguments():
    cfg = InternW0DeltaConfig(vae_weight_path="/weights/Wan2.2_VAE.pth", require_vae_weights=True)
    assert "vae_weight_path" not in cfg.provider_kwargs()
    assert "require_vae_weights" not in cfg.provider_kwargs()
    assert cfg.build_spec().geometry.latent_channels == 48


def test_internw0_vae_reciprocal_uses_the_training_dtype(fake_factory):
    shared_vae = towers.build_wan_vae(spec=_spec())
    assert shared_vae.mean.dtype == torch.float32 and shared_vae.std.dtype == torch.float32

    cfg = InternW0DeltaConfig(dtype="bfloat16")
    vae = InternW0DeltaArchModel.build_towers(cfg, cfg.build_spec())["vae"]
    assert vae.mean.dtype == torch.bfloat16 and vae.std.dtype == torch.bfloat16
    assert torch.equal(vae.scale[1], 1.0 / vae.std)
    assert not torch.equal(vae.scale[1], (1.0 / torch.tensor([0.4765, 1.0364])).to(torch.bfloat16))

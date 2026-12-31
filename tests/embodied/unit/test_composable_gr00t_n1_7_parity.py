# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end training parity from a prepared multimodal batch and a local checkpoint."""

import pytest
import torch

from loongforge.models.embodied.composable.factory.gr00t_n1_7 import (
    Gr00tN1d7ArchConfig, Gr00tN1d7ArchModel, gr00t_n1_7_to_arch,
)
from test_composable_vlm_tower_dit import write_tiny_qwen


def test_full_training_step(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    from safetensors.torch import save_file

    from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import GrootN1d7PreparedBatch
    from loongforge.models.embodied.gr00t_n1_7.model_configuration_gr00t_n1_7 import GrootN1d7Config
    from loongforge.models.embodied.gr00t_n1_7.modeling_gr00t_n1_7 import Gr00tN1d7

    monkeypatch.delenv("COSMOS_LOCAL_PATH", raising=False)
    torch.manual_seed(56)
    write_tiny_qwen(tmp_path)
    common = dict(model_name=str(tmp_path), select_layer=1, max_num_embodiments=3, max_state_dim=5,
                  max_seq_len=9, input_embedding_dim=8, hidden_size=6, backbone_embedding_dim=16,
                  state_dropout_prob=0., attn_dropout=0.)
    cfg = Gr00tN1d7ArchConfig(**common, geometry=dict(action_dim=3, action_horizon=4),
                              streams=dict(action=dict(num_heads=2, num_layers=4), vl=dict(num_heads=2, num_layers=1)))
    model = Gr00tN1d7ArchModel.from_pretrained(cfg).train()
    assert not model.vlm.training and not any(p.requires_grad for p in model.vlm.parameters())
    ref = Gr00tN1d7(GrootN1d7Config(
        **common, max_action_dim=3, action_horizon=4, use_flash_attention=False,
        diffusion_model_cfg=dict(num_attention_heads=2, attention_head_dim=4, num_layers=4, output_dim=6,
                                 interleave_self_attention=True, positional_embeddings=None, dropout=0.),
        vl_self_attention_cfg=dict(num_attention_heads=2, attention_head_dim=8, num_layers=1,
                                   positional_embeddings=None, dropout=0.),
    ))
    weights = {f"model.{key}": tensor.clone(memory_format=torch.contiguous_format)
               for key, tensor in ref.state_dict().items()}
    assert set(gr00t_n1_7_to_arch(ref.state_dict())) == set(model.core.state_dict())
    checkpoint = tmp_path / "policy.safetensors"
    save_file(weights, str(checkpoint))
    model.load_pretrained(str(checkpoint))
    batch = GrootN1d7PreparedBatch(
        input_ids=torch.tensor([[7, 5, 8, 3, 0], [7, 5, 8, 1, 4]]),
        attention_mask=torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
        pixel_values=torch.randn(8, 12), image_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]]),
        state=torch.randn(2, 1, 5), actions=torch.randn(2, 4, 3),
        action_mask=(torch.rand(2, 4, 3) > 0.3).float(), embodiment_id=torch.tensor([2, 0]),
    )
    legacy = ref.action_head
    legacy._split_time_buf = torch.tensor([0., 0.9999])
    legacy._split_noise_buf = torch.randn_like(batch.actions)
    expected = ref(batch.to_model_inputs()).loss
    encoded = model.encode_batch(batch.to_model_inputs())
    actual, _ = model.core(encoded, timestep=legacy._split_time_buf, noise=legacy._split_noise_buf)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    actual.backward()
    expected.backward()
    grads = gr00t_n1_7_to_arch({key: p.grad for key, p in ref.named_parameters()})
    for key, param in model.core.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(param.grad, grads[key], atol=1e-5, rtol=1e-5)
    loss, metrics = model(batch, iteration=7)
    assert loss.isfinite() and torch.equal(metrics["action_loss"], loss)
    batch.action_mask.zero_()
    assert model(batch)[0].item() == 0


def test_transfer_rejects_unmatched_and_colliding_weights():
    with pytest.raises(KeyError):
        gr00t_n1_7_to_arch({"model.action_head.typo.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="collision"):
        gr00t_n1_7_to_arch({"action_head.vlln.weight": torch.zeros(1), "model.action_head.vlln.weight": torch.ones(1)})

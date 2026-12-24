# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run on two block-FP8-capable GPUs: torchrun --standalone --nproc-per-node=2 <this file>."""
import os

import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8BlockScaling
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockwiseQTensor

from loongforge.engines.torch.fp8.primary_te_storage import install_primary_linears


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print('SKIP: requires two block-FP8-capable GPUs', flush=True)
        return
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    try:
        assert dist.get_world_size() == 2
        torch.manual_seed(123)
        recipe = Float8BlockScaling()
        # 384 is not divisible by 2 * 128: exercise physical padding and cropping.
        with te.fp8_model_init(enabled=True, recipe=recipe):
            layer = te.Linear(512, 384, device='cuda', bias=True, params_dtype=torch.bfloat16)
        layer.weight._pretrained_hp = torch.randn(384, 512, device='cuda') * 0.03
        state, = install_primary_linears(layer, None, 2)
        assert state.local.shape == (256, 512)
        param = layer.weight
        opt = torch.optim.AdamW(layer.parameters(), lr=0.002)
        opt.register_step_post_hook(lambda *_: state.refresh())

        def check_weight(module, inputs):
            assert isinstance(module.weight, Float8BlockwiseQTensor)

        layer.register_forward_pre_hook(check_weight)
        for step in range(3):
            old_master = state.local.detach().clone()
            old_data = state.cache._rowwise_data.clone()
            gathers = state.gathers
            x = torch.randn(32, 512, device='cuda', dtype=torch.bfloat16)
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                y = layer(x)
            assert y.shape == (32, 384)
            loss = y.float().square().mean()
            loss.backward()
            grad = param.grad.to_local()
            assert torch.isfinite(grad).all() and grad.norm() > 0
            opt.step()
            opt.zero_grad(set_to_none=True)
            assert state.gathers > gathers and state.refreshes == step + 2
            assert not torch.equal(old_master, state.local)
            assert not torch.equal(old_data, state.cache._rowwise_data)
            print(f'rank={rank} step={step + 1} loss={loss.item():.7f} gathers={state.gathers}', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

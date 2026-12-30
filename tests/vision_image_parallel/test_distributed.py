# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run with torchrun --standalone --nproc-per-node=4 tests/vision_image_parallel/test_distributed.py --backend gloo.

This tests the actual communication helper with small CPU/GPU modules. No Megatron
or Transformer Engine imports are needed. The reference processes all images on
each rank. Its gradients are averaged explicitly over the same ranks used by DDP.
"""

import argparse
import copy
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP


def load_helper():
    path = Path(__file__).resolve().parents[2] / "loongforge/models/omni_models/vision_image_parallel.py"
    spec = importlib.util.spec_from_file_location("vision_image_parallel_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 5)

    def forward(self, images, image_grid_thw):
        # Interactions within each image expose errors in image boundaries and order.
        parts = self.linear(images).split(image_grid_thw.prod(-1).tolist())
        features = [torch.tanh(x + x.mean(0)) for x in parts]
        return torch.cat(features), None, []


class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(20, 7), nn.GELU(), nn.Linear(7, 4))

    def forward(self, features, window_index):
        assert window_index is None
        return self.layers(features.reshape(-1, 20))


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.projector = Projector()

    def forward(self, images, grid, group=None, encode=None):
        if encode is None:
            features, _, _ = self.encoder(images, image_grid_thw=grid)
            return self.projector(features, None)
        return encode(self.encoder, self.projector, images, grid, group)


def check_group(helper, group, replica, device):
    torch.manual_seed(459)
    candidate = DDP(Vision().to(device=device, dtype=torch.float64))
    reference = copy.deepcopy(candidate.module)
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (candidate, reference)]
    cp, rank = dist.get_world_size(group), dist.get_rank(group)
    text = torch.zeros((1, 3), dtype=torch.long, device=device)
    helper.check_image_batch(group, None, None, text, 1, debug=True)
    if cp > 1:
        bad = dict(
            images=torch.ones((8, 3), device=device),
            image_grid_thw=text.new_tensor([[1, 2, 4]] if rank else [[1, 4, 2]]),
        )
        # Reject mixed modalities before one rank takes the text-only path.
        try:
            helper.check_image_batch(group, bad if rank else None, None, text, 1)
        except ValueError as error:
            assert "modality" in str(error)
        else:
            raise AssertionError("Unequal modalities passed CP validation")
        try:
            helper.check_image_batch(group, bad, None, text[:, :2] + 1, 1)
        except ValueError as error:
            assert "image_grid_thw" in str(error)
        else:
            raise AssertionError("Different image grids passed CP validation")
    cases = [
        [(1, 2, 4), (1, 6, 2), (1, 2, 2), (1, 4, 6), (1, 2, 2), (1, 4, 4), (1, 4, 2)],
        [(1, 4, 6)],  # Empty owners for CP > 1.
        [(1, 2, 2)] * (cp + 1),  # Equal sizes, uneven numbers of images.
    ]
    worst = 0.0
    for index, sizes in enumerate(cases):
        # Different simulated DP replicas use different image counts and features.
        grid = torch.tensor(sizes + [(1, 2, 6)] * replica, device=device, dtype=torch.long)
        torch.manual_seed(13 + 31 * replica + index)
        images = torch.randn(int(grid.prod(-1).sum()), 3, device=device, dtype=torch.float64)
        inputs = dict(images=images, image_grid_thw=grid)
        ids = text.new_ones((1, len(images) // 4))
        helper.check_image_batch(group, inputs, None, ids, 1, debug=True)
        for shared_grad in (False, True):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            expected = reference(images, grid)
            actual = candidate(images, grid, group=group, encode=helper.encode_images_parallel)
            torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)

            # Dense selection returns disjoint pieces. The THD path first sums
            # those pieces, giving each rank the same full upstream gradient.
            rows = torch.arange(len(expected), device=device)
            upstream = torch.cos(torch.arange(expected.numel(), device=device, dtype=expected.dtype))
            upstream = upstream.view_as(expected) * (rows % cp == rank).unsqueeze(1)
            if shared_grad:
                dist.all_reduce(upstream, group=group)
            expected.backward(upstream)
            actual.backward(upstream.clone())
            for (name, param), ref in zip(candidate.module.named_parameters(), reference.parameters()):
                assert param.grad is not None, name
                dist.all_reduce(ref.grad)
                ref.grad.div_(dist.get_world_size())
                worst = max(worst, (param.grad - ref.grad).abs().max().item())
                torch.testing.assert_close(param.grad, ref.grad, rtol=1e-10, atol=1e-11)
            for opt in optimizers:
                opt.step()
            for param, ref in zip(candidate.module.parameters(), reference.parameters()):
                torch.testing.assert_close(param, ref, rtol=1e-10, atol=1e-11)
    if dist.get_rank() == 0:
        print(f"PASS world={dist.get_world_size()} CP={cp} updates={len(cases) * 2} max_grad_error={worst:.3g}")


@torch.no_grad()
def check_image_heavy_pack(helper, device):
    """Exercise the 128K, 94.53% image-token example with a small hidden dimension."""
    torch.manual_seed(572)
    vision = Vision().to(device)
    grid = torch.tensor([[1, 88, 88]] * 64, device=device, dtype=torch.int32)
    images = torch.randn(64 * 88 * 88, 3, device=device)
    ids = torch.zeros(1, 131072, dtype=torch.long, device=device)
    ids[:, :123904] = 1
    group = dist.group.WORLD
    helper.check_image_batch(group, dict(images=images, image_grid_thw=grid), None, ids, 1, debug=True)
    _, loads = helper.image_partition(grid.prod(-1).tolist(), 8)
    assert loads == [61960] * 8
    actual = helper.encode_images_parallel(vision.encoder, vision.projector, images, grid, group, debug=True)
    assert actual.shape == (123904, 4)
    torch.testing.assert_close(actual, vision(images, grid), rtol=1e-5, atol=1e-6)


def check_bfloat16(helper, device):
    # Exact integer-valued test of the communication path at training precision.
    group = dist.group.WORLD
    rank, cp = dist.get_rank(), dist.get_world_size()
    rows = torch.arange(rank, 73, cp, device=device)
    dense = torch.arange(73, device=device, dtype=torch.bfloat16).view(-1, 1)
    local = dense.index_select(0, rows).detach().requires_grad_()
    actual = helper._MergeProjectedRows.apply(local, rows, len(dense), group)
    torch.testing.assert_close(actual, dense, atol=0, rtol=0)
    actual.backward(torch.full_like(actual, rank + 1))
    torch.testing.assert_close(local.grad, torch.full_like(local, cp * (cp + 1) // 2))
    if rank == 0:
        print(f"PASS BF16 projected row merge and backward CP={cp}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()
    device = torch.device("cpu")
    if args.backend == "nccl":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group(args.backend, timeout=timedelta(seconds=120))
    try:
        helper = load_helper()
        check_bfloat16(helper, device)
        check_group(helper, dist.group.WORLD, 0, device)
        world = dist.get_world_size()
        if world == 8:
            check_image_heavy_pack(helper, device)
        if world >= 4 and world % 2 == 0:
            cp = world // 2
            groups = [dist.new_group(list(range(i, i + cp))) for i in (0, cp)]
            replica = dist.get_rank() // cp
            check_group(helper, groups[replica], replica, device)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

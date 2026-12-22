# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FSDP2 all-gather of cached TE E4M3 bytes and 2D block scales."""
import logging
import os
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockwiseQTensor


class _GatheredWeight(Float8BlockwiseQTensor):
    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func is torch.ops.aten.as_strided.default:
            x, size, stride, *offset = args
            if tuple(size) == tuple(x.shape) and tuple(stride) == x.stride() and (not offset or offset == [0]):
                return Float8BlockwiseQTensor.make_like(x)
        return super().__torch_dispatch__(func, types, args, kwargs)


class PrimaryShard:
    def __init__(self, fp, quantizer, dtype, rows, name=None):
        self.name = name
        self.local = fp.sharded_param._local_tensor
        self.cache = quantizer.make_empty(self.local.shape, dtype=dtype, device=self.local.device)
        self.rows = rows
        self.dtype = dtype
        self.gathers = 0
        self.refreshes = 0
        self._master_prev = None
        self._master_prev_ptr = None
        self._ptr = self.local.data_ptr()
        self.refresh()
        self.local.fsdp_pre_all_gather = self.pre
        self.local.fsdp_post_all_gather = self.post
        fp._init_extensions()

    @torch.no_grad()
    def refresh(self):
        if os.environ.get('FP8_MASTER_DELTA_DEBUG') and torch.distributed.get_rank() == 0:
            flat = self.local.detach().float().reshape(-1)
            n = min(4096, flat.numel())
            sample = flat[:n]
            ptr = self.local.data_ptr()
            if self._master_prev is None or ptr != self._master_prev_ptr:
                self._master_prev = sample.clone()
                self._master_prev_ptr = ptr
                print(f'[FP8MASTER] {self.name} init master_head_absmax={sample.abs().max().item():.6e} '
                      f'master_head_mean_abs={sample.abs().mean().item():.6e} n={n} ptr={ptr}', flush=True)
            else:
                d = (sample - self._master_prev).abs()
                rel = d.max().item() / (self._master_prev.abs().max().item() + 1e-12)
                print(f'[FP8MASTER] {self.name} step={self.refreshes} '
                      f'master_delta_absmax={d.max().item():.6e} master_delta_mean={d.mean().item():.6e} '
                      f'master_delta_relmax={rel:.3e}', flush=True)
                self._master_prev = sample.clone()
        self.cache.copy_(self.local.detach().to(torch.bfloat16))
        self.refreshes += 1
        if os.environ.get('FP8_REFRESH_DEBUG') and torch.distributed.get_rank() == 0:
            dq = self.cache.dequantize().float()
            m = self.local.detach().float()
            err = (dq - m).abs().max().item()
            rel = err / (m.abs().max().item() + 1e-12)
            print(f'[FP8REFRESH] {self.name} step={self.refreshes} '
                  f'max_abs_err={err:.6e} rel={rel:.3e} ptr_same={self._ptr == self.local.data_ptr()}',
                  flush=True)
            self._ptr = self.local.data_ptr()

    def pre(self, mesh):
        return (self.cache._rowwise_data, self.cache._rowwise_scale_inv), None

    def post(self, buffers, metadata, param_dtype, out=None):
        data, scale = buffers
        # Physical padded output rows are kept through GEMM; the module crops
        # the output before consumers see it. Only active scale cells transpose.
        nr, nc = (data.shape[0]+127)//128, (data.shape[1]+127)//128
        col = data.T.contiguous()
        cs = F.pad(scale[:nr,:nc].T.contiguous(), (0, (-nr)%4))
        self.gathers += 1
        if out is not None:
            out._columnwise_data.copy_(col)
            out._columnwise_scale_inv.copy_(cs)
            return
        q = _GatheredWeight(shape=data.shape, dtype=self.dtype, rowwise_data=data,
            rowwise_scale_inv=scale, columnwise_data=col, columnwise_scale_inv=cs,
            fp8_dtype=self.cache._fp8_dtype, quantizer=self.cache._quantizer, is_2D_scaled=True)
        return q, [col, cs]


def validate_primary_runtime(training_args):
    # Delta all-gather is still unsupported for primary weights; checkpoint
    # save and resume are now supported via the FP8 payload+scale round-trip
    # (see gather_primary_fp8 / scatter_primary_fp8 below).
    if training_args.fsdp_delta_fp8_allgather:
        raise ValueError('FSDP2 primary weights do not support delta all-gather')


def _crop_output(module, inputs, output, *, rows):
    return output[..., :rows]


def gather_primary_fp8(shards) -> dict:
    """All-gather each primary shard's FP8 payload+scale; return full (unpadded) tensors.

    ``shards`` is ``model._primary_fp8_shards``. The cache holds the rank-local
    FP8 shard whose rows are padded to a multiple of ``world_size * 128``; this
    gathers along dim 0 and crops back to the original row count so the result
    is a canonical full FP8 weight (data, scale_inv) on every rank.
    """
    import torch.distributed as dist

    world = dist.get_world_size()
    out = {}
    for shard in shards:
        data = shard.cache._rowwise_data
        scale = shard.cache._rowwise_scale_inv
        data_list = [torch.empty_like(data) for _ in range(world)]
        scale_list = [torch.empty_like(scale) for _ in range(world)]
        dist.all_gather(data_list, data)
        dist.all_gather(scale_list, scale)
        full_data = torch.cat(data_list, dim=0)[: shard.rows]
        full_scale = torch.cat(scale_list, dim=0)[: (shard.rows + 127) // 128]
        out[shard.name] = (full_data, full_scale)
    return out


def inject_primary_fp8(state_dict: dict, shards) -> dict:
    """Replace fp32 masters with gathered FP8 weights for checkpoint packing.

    ``pack_fp8_state_dict`` serializes ``Float8BlockwiseQTensor`` values, so this
    rebuilds each primary weight from its gathered payload+scale (matching the
    forward-path reconstruction in ``post``) and swaps it in place of the fp32
    master, keyed by ``<module>.weight``.
    """
    if not shards:
        return state_dict
    # Free the fp32 masters before gathering FP8: they are replaced anyway, and
    # holding both the full fp32 state and the gathered FP8 doubles peak memory.
    for shard in shards:
        state_dict.pop(shard.name + '.weight', None)
    gathered = gather_primary_fp8(shards)
    for shard in shards:
        key = shard.name + '.weight'
        data, scale = gathered[shard.name]
        nr, nc = (data.shape[0] + 127) // 128, (data.shape[1] + 127) // 128
        col = data.T.contiguous()
        cs = F.pad(scale[:nr, :nc].T.contiguous(), (0, (-nr) % 4))
        state_dict[key] = Float8BlockwiseQTensor(
            shape=data.shape, dtype=shard.dtype, rowwise_data=data,
            rowwise_scale_inv=scale, columnwise_data=col, columnwise_scale_inv=cs,
            fp8_dtype=shard.cache._fp8_dtype, quantizer=shard.cache._quantizer,
            is_2D_scaled=True,
        )
    return state_dict


def scatter_primary_fp8(fp8_state: dict, shards, world_size: int) -> None:
    """Dequantize a gathered FP8 state, re-pad, shard, and refresh each cache.

    ``fp8_state`` maps shard name -> ``(data, scale_inv)`` full unpadded. The
    dequantized fp32 master is padded to the FSDP quantum, sharded by rank, and
    copied into each ``PrimaryShard.local`` before re-quantizing the cache.
    """
    from loongforge.engines.torch.distributed.fp8_checkpoint import dequantize_blockwise_2d

    rank = torch.distributed.get_rank()
    for shard in shards:
        data, scale = fp8_state[shard.name]
        if data.dtype == torch.uint8:
            data = data.view(torch.float8_e4m3fn)
        dense = dequantize_blockwise_2d(data, scale, dtype=torch.float32)
        rows = shard.rows
        quantum = 128 * world_size
        pad = (-rows) % quantum
        if pad:
            dense = F.pad(dense, (0, 0, 0, pad))
        local_rows = dense.shape[0] // world_size
        local = dense[rank * local_rows:(rank + 1) * local_rows].contiguous()
        shard.local.copy_(local)
        shard.refresh()


def install_primary_linears(model, mesh, world_size):
    """Give each converted Linear a private FSDP group before wrapping its parent."""
    states = []
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    quantum = 128 * (mesh.size(-1) if mesh is not None else world_size)
    for name, module in list(model.named_modules()):
        w = getattr(module, 'weight', None)
        if not isinstance(w, Float8BlockwiseQTensor):
            continue
        hp = getattr(w, '_pretrained_hp', None)
        if hp is None:
            if w.requires_grad:
                raise RuntimeError(f'{name}: missing pre-quantization master source')
            hp = w.dequantize()
        rows = w.shape[0]
        pad = (-rows) % quantum
        master = hp.detach().to(device=w.device, dtype=torch.float32)
        if pad:
            master = F.pad(master, (0, 0, 0, pad))
            module.out_features = rows + pad
            module.register_forward_hook(partial(_crop_output, rows=rows))
        if module.bias is not None:
            if module.bias.numel():
                b = module.bias
                bias = b.detach().to(dtype=torch.float32)
                if pad and bias.numel():
                    bias = F.pad(bias, (0, pad))
                module.bias = nn.Parameter(bias, requires_grad=b.requires_grad)
            else:
                # TE Linear may carry an empty bias tensor for bias=False layers;
                # drop it so it never reaches the checkpoint or FSDP dtype checks.
                module.bias = None
        module.weight = nn.Parameter(master, requires_grad=w.requires_grad)
        fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        group = module._get_fsdp_state()._fsdp_param_group
        fp, = (fp for fp in group.fsdp_params if fp.sharded_param is module.weight)
        states.append(PrimaryShard(fp, w._quantizer, torch.bfloat16, rows, name=name))
    if not states:
        raise RuntimeError('No primary FP8 shards installed')
    logging.getLogger(__name__).info('%s: installed %d FP8 payload/scale shards', type(model).__name__, len(states))
    return states

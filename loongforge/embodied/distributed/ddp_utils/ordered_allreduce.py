# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model-declared wire ordering, independent of DDP reducer internals."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks


def _identities(parameters, label):
    if any(not isinstance(p, nn.Parameter) for p in parameters):
        raise ValueError(f"{label} must contain Parameter references")
    identities = tuple(id(p) for p in parameters)
    if len(set(identities)) != len(identities):
        raise ValueError(f"{label} contains duplicate parameter identities")
    return identities


@dataclass(frozen=True, eq=False)
class BucketOrder:
    """Initial full-bucket order and priority subset for rebuilt buckets."""

    initial: tuple[nn.Parameter, ...]
    rebuilt: tuple[nn.Parameter, ...]

    def __post_init__(self):
        if not isinstance(self.initial, tuple) or not isinstance(self.rebuilt, tuple):
            raise ValueError("BucketOrder requires immutable tuples")
        initial = _identities(self.initial, "initial order")
        rebuilt = _identities(self.rebuilt, "rebuilt order")
        if not initial:
            raise ValueError("initial order must not be empty")
        if not set(rebuilt).issubset(initial):
            raise ValueError("rebuilt order contains unknown parameters")

    def validate(self, parameters):
        """Require exact coverage of the current model's trainable parameters."""
        trainable = tuple(p for p in parameters if p.requires_grad)
        identities = _identities(trainable, "trainable parameters")
        if set(identities) != set(map(id, self.initial)):
            raise ValueError("initial order must exactly cover trainable parameters")
        for p in self.initial:
            if (p.layout != torch.strided or not p.is_contiguous()
                    or not p.is_floating_point() or p.numel() == 0):
                raise ValueError("ordered allreduce requires nonempty dense parameters")
        if len({(p.dtype, p.device) for p in self.initial}) != 1:
            raise ValueError("ordered allreduce requires homogeneous dtype and device")


def _metadata(parameter):
    return (id(parameter), tuple(parameter.shape), parameter.numel(),
            parameter.dtype, parameter.device)


class OrderedAllreduceState:
    """Per-DDP-instance plans; no bucket-index or iteration assumptions."""

    def __init__(self, order, parameters, process_group):
        if not isinstance(order, BucketOrder):
            raise ValueError("ddp_bucket_order must return BucketOrder")
        order.validate(parameters)
        self.order = order
        self.process_group = process_group
        self._metadata = {id(p): _metadata(p) for p in order.initial}
        self._priority = {id(p): i for i, p in enumerate(order.rebuilt)}
        self._plans = {}

    def plan(self, bucket):
        """Validate actual slices on every call, then cache only the permutation."""
        params = tuple(bucket.parameters())
        identities = _identities(params, "bucket")
        gradients = tuple(bucket.gradients())
        buffer = bucket.buffer()
        if (not params or len(params) != len(gradients)
                or buffer.layout != torch.strided or buffer.ndim != 1
                or not buffer.is_contiguous()):
            raise ValueError("bucket must be a flat dense buffer with all gradients")
        fingerprint = tuple(_metadata(p) for p in params)
        offset = 0
        for p, grad, metadata in zip(params, gradients, fingerprint):
            if id(p) not in self._metadata:
                raise ValueError("bucket contains unknown parameter")
            if (metadata != self._metadata[id(p)] or not p.requires_grad
                    or p.layout != torch.strided or not p.is_contiguous()):
                raise ValueError("parameter metadata changed after registration")
            if (grad.layout != torch.strided or not grad.is_contiguous()
                    or grad.shape != p.shape or grad.numel() != p.numel()
                    or grad.dtype != p.dtype or buffer.dtype != p.dtype
                    or grad.device != p.device or buffer.device != p.device):
                raise ValueError("bucket parameter/gradient metadata is incompatible")
            if grad.data_ptr() != buffer.data_ptr() + offset * buffer.element_size():
                raise ValueError("bucket gradients must be unpadded buffer slices")
            offset += p.numel()
        if offset != buffer.numel():
            raise ValueError("bucket contains padding or missing gradients")
        if fingerprint not in self._plans:
            indices = list(range(len(params)))
            if set(identities) == set(self._metadata):
                positions = {identity: i for i, identity in enumerate(identities)}
                indices = [positions[id(p)] for p in self.order.initial]
            else:
                slots = [i for i, identity in enumerate(identities)
                         if identity in self._priority]
                members = sorted(slots, key=lambda i: self._priority[identities[i]])
                for slot, member in zip(slots, members):
                    indices[slot] = member
            self._plans[fingerprint] = tuple(indices)
        return self._plans[fingerprint]


def ordered_allreduce_hook(
    state: OrderedAllreduceState, bucket: dist.GradBucket
) -> torch.futures.Future[torch.Tensor]:
    """Mean allreduce in declared order, returning the original DDP buffer."""
    plan = state.plan(bucket)
    group = state.process_group
    if plan == tuple(range(len(plan))):
        return default_hooks.allreduce_hook(group, bucket)

    buffer = bucket.buffer()
    sizes = tuple(p.numel() for p in bucket.parameters())
    slices = buffer.split(sizes)
    packed = torch.cat([slices[i] for i in plan])
    packed.div_(group.size())
    future = dist.all_reduce(
        packed, op=dist.ReduceOp.SUM, group=group, async_op=True
    ).get_future()

    def unpack(completed):
        # get_future/then supply CUDA stream dependencies and record callback
        # completion. The closure retains scratch until inverse copies finish.
        reduced = completed.value()[0]
        if (reduced.shape != packed.shape or reduced.dtype != packed.dtype
                or reduced.device != packed.device):
            raise ValueError("allreduce future returned incompatible tensor metadata")
        if packed.is_cuda:
            stream = torch.cuda.current_stream(packed.device)
            packed.record_stream(stream)
            reduced.record_stream(stream)
        offset = 0
        for i in plan:
            slices[i].copy_(reduced.narrow(0, offset, sizes[i]))
            offset += sizes[i]
        return buffer

    return future.then(unpack)

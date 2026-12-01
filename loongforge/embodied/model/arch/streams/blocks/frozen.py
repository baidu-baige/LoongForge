# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Composable execution for frozen streams, independent of model families.

Parameter freezing belongs to the trainer. Disabling autograd here is an
explicit execution choice: frozen queries must not depend on trainable streams.
Adapters never register modules, preserving parameters and checkpoint keys.
"""

from dataclasses import dataclass, replace
from typing import Callable, Mapping

import torch
from torch.nn import functional as F

from ..engine import restrict_to_streams

__all__ = ["FrozenStreamAdapter", "FrozenStreamExecution",
           "SplitStreamAttention", "pack_cross_kv"]


def pack_cross_kv(state):
    """Pack condition slots into shared storage, preserving order and values."""
    context = state.extras["cross_kv"]
    names = tuple(context)
    packed = torch.cat([context[name] for name in names], dim=1)
    extras = dict(state.extras)
    sliced, offset = {}, 0
    for name in names:
        length = context[name].shape[1]
        sliced[name] = packed[:, offset:offset + length]
        offset += length
    extras["cross_kv"] = {**context, **sliced}
    return replace(state, extras=extras)


class FrozenStreamAdapter:
    """Run an existing stream without grad, optionally transforming its state."""

    def __init__(self, module, transform=None):
        self.module = module
        self.transform = transform

    @torch.no_grad()
    def prepare(self, *args, **kwargs):
        state = self.module.prepare(*args, **kwargs)
        return state if self.transform is None else self.transform(state)

    @torch.no_grad()
    def pre_attn(self, *args, **kwargs):
        return self.module.pre_attn(*args, **kwargs)

    @torch.no_grad()
    def post_attn(self, *args, **kwargs):
        return self.module.post_attn(*args, **kwargs)

    @torch.no_grad()
    def finalize(self, *args, **kwargs):
        return self.module.finalize(*args, **kwargs)


class SplitStreamAttention:
    """Separate query calls so frozen streams have no attention backward graph.

    Each instance belongs to one engine run. Masks are reused across layers;
    changing the plan or layout invalidates the cache.
    """

    def __init__(self, frozen=("video",)):
        self.frozen = tuple(frozen)
        self._plan = None
        self._layout = None
        self._masks = {}

    def handles_layer(self, layer_id):
        return True

    def _prepare_mask(self, active, plan, layout, device):
        if plan is not self._plan or layout is not self._layout:
            self._masks.clear()
            self._plan, self._layout = plan, layout
        key = (active, device)
        if key not in self._masks:
            sub_layout, sub_plan = restrict_to_streams(layout, plan, active)
            structural = sub_plan.structural
            # Padding must not hide an illegal frozen-to-trainable edge.
            cpu = None if structural is None else structural.to("cpu")
            for name in active:
                if name not in self.frozen:
                    continue
                segment = sub_layout.range_of(name)
                if cpu is None:
                    outside = segment.length != sub_layout.total
                else:
                    rows = cpu[segment.start:segment.stop]
                    outside = (rows[:, :segment.start].any()
                               or rows[:, segment.stop:].any())
                if outside:
                    raise ValueError(
                        f"frozen stream {name!r} must not attend other streams")
            device_plan = replace(
                sub_plan,
                structural=None if structural is None else structural.to(device),
                key_valid=None if sub_plan.key_valid is None
                else sub_plan.key_valid.to(device))
            self._masks[key] = (sub_layout, device_plan.dense_bool().to(device))
        return self._masks[key]

    def run_attention(self, layer_id, qkvs, plan, layout):
        active = tuple(n for n in layout.stream_names if n in qkvs)
        first = qkvs[active[0]].q
        if len({b.q.shape[2] for b in qkvs.values()}) != 1:
            raise ValueError("split attention requires matching head counts")
        sub_layout, mask = self._prepare_mask(
            active, plan, layout, first.device)
        outputs = {}
        for name in active:
            segment = sub_layout.range_of(name)
            rows = mask[..., segment.start:segment.stop, :]
            bundle = qkvs[name]
            if name in self.frozen:
                k, v = bundle.k, bundle.v
                rows = rows[..., segment.start:segment.stop]
            else:
                k = torch.cat([qkvs[n].k for n in active], dim=1)
                v = torch.cat([qkvs[n].v for n in active], dim=1)
            with torch.set_grad_enabled(
                    torch.is_grad_enabled() and name not in self.frozen):
                out = F.scaled_dot_product_attention(
                    bundle.q.transpose(1, 2), k.transpose(1, 2),
                    v.transpose(1, 2), attn_mask=rows)
                outputs[name] = out.transpose(1, 2).contiguous()
        return outputs


@dataclass(frozen=True)
class FrozenStreamExecution:
    """Compose stream adapters and attention without owning model parameters.

    The caller freezes parameters through its normal trainer hook. Transforms
    apply only to frozen streams; a fresh override is created for each run.
    """

    streams: tuple[str, ...]
    transforms: Mapping[str, Callable] | None = None

    def modules(self, blocks, names):
        transforms = self.transforms or {}
        return {
            name: (FrozenStreamAdapter(blocks[name], transforms.get(name))
                   if name in self.streams else blocks[name])
            for name in names
        }

    def set_eval(self, blocks):
        """Restore frozen stream eval mode after a model-wide train call."""
        for name in self.streams:
            blocks[name].eval()

    def attention_override(self):
        """Use one mask cache for the layers of this engine invocation."""
        return SplitStreamAttention(self.streams)

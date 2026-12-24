# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""FSDP boundaries for equal-depth streams with split attention blocks."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from ..world_model import WorldModel
    from .video_stream import VideoStreamFamilyBase

__all__ = ["SplitLayerPlan"]


@dataclass(frozen=True)
class SplitLayerPlan:
    """Plan tensor-only calls in the same order as the joint engine."""

    def layer_modules(self, core: WorldModel) -> Iterator[nn.Module]:
        for layer in zip(*(s.blocks for s in core.blocks.values()), strict=True):
            for block in layer:
                yield block.pre_attn_module
            for block in layer:
                yield block.post_attn_module

    def sharding_units(self, core: WorldModel) -> Iterator[nn.Module]:
        """Leave directly accessed modulation parameters under the FSDP root."""
        for stream in core.blocks.values():
            yield from stream.input_modules()
        yield from self.layer_modules(core)
        yield from core.heads.values()

    def muon_weights(self, core: WorldModel) -> set[nn.Parameter]:
        """Dedicate learned projections. Embeddings and normalizations stay on AdamW."""
        return {m.weight for m in core.modules() if isinstance(m, nn.Linear) and m.weight.requires_grad}

    def shard(self, model: VideoStreamFamilyBase, *, mesh, mp_policy, offload_policy,
              reshard_after_forward: bool) -> VideoStreamFamilyBase:
        """Claim matrices before FSDP2 shards the remaining callable groups."""
        from torch.distributed.fsdp import fully_shard

        if mesh.ndim != 1 and (mesh.ndim != 2 or mesh.mesh_dim_names != ("replica", "shard")):
            raise ValueError("DMuon expects FSDP or a (replica, shard) mesh")
        if any(p.dtype != torch.float32 for p in model.core.parameters() if p.requires_grad):
            raise ValueError("DMuon requires FP32 master parameters")
        frozen = {p for module in model.children() if module is not model.core for p in module.parameters()}
        if any(p.requires_grad for p in frozen):
            raise ValueError("All source towers must be frozen before sharding")
        units = tuple(self.sharding_units(model.core))
        weights = self.muon_weights(model.core)
        import dmuon

        model.set_fsdp_input_dtype(mp_policy.param_dtype or torch.float32)
        boundaries = set(units)
        # Group by joint layer rather than packing an entire stream onto one owner.
        layer_ids = {p: str(i) for stream in model.core.blocks.values()
                     for i, block in enumerate(stream.blocks) for p in block.parameters()}
        dmuon.dedicate_params(
            model, mesh if mesh.ndim == 1 else mesh["shard"], predicate=lambda name, param: param in weights,
            replicate_mesh=None if mesh.ndim == 1 else mesh["replica"],
            # Muon creates momentum by cloning the reduced gradient. The checkpoint
            # loader otherwise restores that BF16 state as FP32 on the next step.
            param_policy={"defaults": {"param_dtype": model._dtype, "optim_dtype": model._dtype}},
            reshard_after_forward=reshard_after_forward,
            hook_boundary_predicate=boundaries.__contains__,
            assignment_group_key_fn=lambda name, param: layer_ids.get(param),
        )
        model.to(device=torch.device(mesh.device_type))
        options = dict(mesh=mesh, mp_policy=mp_policy, offload_policy=offload_policy)
        for unit in units:
            fully_shard(unit, reshard_after_forward=reshard_after_forward, **options)
        fully_shard(model, ignored_params=frozen, reshard_after_forward=None, **options)
        return model

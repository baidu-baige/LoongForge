# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Distributed environment context, replacing HuggingFace Accelerator."""

import os

import torch
import torch.distributed as dist


def bound_rank_device() -> torch.device | None:
    """Device known during eager construction, before the trainer supplies its context."""
    if dist.is_available() and dist.is_initialized():
        return dist.group.WORLD.bound_device_id
    return None


def resolve_loss_group(group: dist.ProcessGroup | None, *, training: bool) -> dist.ProcessGroup | None:
    """Use the same group for loss reduction and preprocessing pool alignment.

    Training uses the bound data-parallel group, falling back to WORLD for
    standalone distributed callers. Evaluation always stays rank-local.
    """
    if not training:
        return None
    if group is None and dist.is_available() and dist.is_initialized():
        return dist.group.WORLD
    return group


class DistributedContext:
    """Global distributed context — single instance throughout training lifetime."""

    def __init__(self, backend: str = "cpu:gloo,cuda:nccl"):
        self.backend = backend
        self.rank: int = 0
        self.local_rank: int = 0
        self.world_size: int = 1
        self.device: torch.device = torch.device("cpu")
        self.data_parallel_group: dist.ProcessGroup | None = None
        self.stage_timing_group = None
        self._initialized: bool = False

    def init(self):
        """Initialize from torchrun environment variables."""
        if "RANK" not in os.environ:
            # Single-card mode
            if torch.cuda.is_available():
                self.device = torch.device("cuda:0")
                torch.cuda.set_device(self.device)
            return

        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)
        dist.init_process_group(backend=self.backend, device_id=self.device)
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        try:
            self.stage_timing_group = dist.new_group(backend="gloo")
        except Exception:
            dist.destroy_process_group()
            raise
        # Both axes of the current HSDP mesh consume distinct samples.
        # A parallel wrapper may supply a narrower data-parallel group.
        self.data_parallel_group = dist.group.WORLD
        self._initialized = True

    @property
    def is_main(self) -> bool:
        """Whether current process is rank 0."""
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        """Whether distributed training is active."""
        return self._initialized

    def barrier(self):
        """Synchronize all processes."""
        if self._initialized:
            dist.barrier()

    def destroy(self):
        """Clean up distributed process groups."""
        # Borrowed from the default process group or the parallel wrapper.
        self.data_parallel_group = None
        if self._initialized:
            if self.stage_timing_group is not None:
                dist.destroy_process_group(self.stage_timing_group)
                self.stage_timing_group = None
            dist.destroy_process_group()
            self._initialized = False

    def all_reduce_mean(self, value):
        """Average a scalar across all ranks.

        Collective op — EVERY rank must call this, otherwise NCCL will hang.
        On single-card / non-distributed runs it is a pass-through.

        Args:
            value: A python number or a 0-dim / single-element tensor.

        Returns:
            The cross-rank mean as a python float.
        """
        if not self._initialized or self.world_size == 1:
            return float(value.item()) if isinstance(value, torch.Tensor) else float(value)

        if isinstance(value, torch.Tensor):
            t = value.detach().to(self.device, dtype=torch.float32)
        else:
            t = torch.tensor(float(value), dtype=torch.float32, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= self.world_size
        return t.item()

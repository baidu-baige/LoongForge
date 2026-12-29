# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic rotary embeddings shared by InternLM and Qwen."""

from typing import Optional

import torch
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from torch import Tensor


class DynamicRotaryEmbedding(RotaryEmbedding):
    """Dynamic Rotary Embedding for language model.

    Args:
        kv_channels (int): Projection weights dimension in multi-head attention. Obtained from transformer config
        rotary_percent (float): Percent of rotary dimension to use for rotary position embeddings.
        seq_len_interpolation_factor (float, optional): scale of linearly interpolating RoPE for longer sequences.
        The value must be a float larger than 1.0. Defaults to None
        rotary_base (int, optional): Base period for rotary position embeddings. Defaults to 10000.
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: float = None,
        rotary_base: int = 10000,
        rope_scaling: bool = False,
        rope_scaling_factor: float = 8.0,
        use_cpu_initialization: bool = False,
        max_position_embeddings: int = 4096,
        cp_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> None:
        super().__init__(
            kv_channels=kv_channels,
            rotary_percent=rotary_percent,
            rotary_interleaved=rotary_interleaved,
            seq_len_interpolation_factor=seq_len_interpolation_factor,
            rotary_base=rotary_base,
            rope_scaling=rope_scaling,
            rope_scaling_factor=rope_scaling_factor,
            use_cpu_initialization=use_cpu_initialization,
            cp_group=cp_group,
        )
        self.dim = kv_channels
        self.rotary_base = rotary_base
        self.scaling_factor = rope_scaling_factor
        if rotary_percent < 1.0:
            self.dim = int(self.dim * rotary_percent)
        self.max_position_embeddings = max_position_embeddings

    def get_emb(self, max_seq_len: int, offset: int = 0) -> Tensor:
        """Scale actual sequence lengths, leaving decode capacity tables unchanged."""
        if max_seq_len <= self.max_position_embeddings:
            return super().get_emb(max_seq_len, offset)

        base = self.rotary_base * (
            (self.scaling_factor * max_seq_len / self.max_position_embeddings)
            - (self.scaling_factor - 1)
        ) ** (self.dim / (self.dim - 2))
        device = self.inv_freq.device
        if device.type == "cpu":
            device = torch.cuda.current_device()
        dims = torch.arange(0, self.dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (dims / self.dim))
        positions = torch.arange(max_seq_len, dtype=inv_freq.dtype, device=device) + offset
        if self.seq_len_interpolation_factor is not None:
            positions *= 1 / self.seq_len_interpolation_factor
        freqs = torch.outer(positions, inv_freq)
        if self.rotary_interleaved:
            emb = freqs.repeat_interleave(2, dim=-1)
        else:
            emb = torch.cat((freqs, freqs), dim=-1)
        return emb[:, None, None, :]

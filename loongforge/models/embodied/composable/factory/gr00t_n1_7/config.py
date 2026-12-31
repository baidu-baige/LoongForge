# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Model scalars for the frozen-tower training recipe."""

from dataclasses import dataclass

from ..families.vlm_tower_dit import VlmTowerDitFamilyConfig


@dataclass(frozen=True)
class Gr00tN1d7ArchConfig(VlmTowerDitFamilyConfig):
    backbone_model_type = "qwen"
    model_type: str = "gr00t_n1_7_composable"
    model_name: str = "nvidia/Cosmos-Reason2-2B"
    base_model_path: str = "nvidia/GR00T-N1.7-3B"
    dtype: str = "float32"
    tune_top_llm_layers: int = 0
    tune_llm: bool = False
    tune_visual: bool = False
    max_state_dim: int = 132
    state_history_length: int = 1
    max_num_embodiments: int = 32
    max_seq_len: int = 1024
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    backbone_embedding_dim: int = 2048
    attend_text_every_n_blocks: int = 2
    state_dropout_prob: float = 0.2
    attn_dropout: float = 0.2
    num_timestep_buckets: int = 1000

    def __post_init__(self) -> None:
        if self.tune_top_llm_layers != 0 or self.tune_llm or self.tune_visual:
            raise ValueError("Frozen VLM requires tune_top_llm_layers=0, tune_llm=false and tune_visual=false")
        if self.select_layer <= 0:
            raise ValueError("select_layer must be positive")

    @property
    def max_action_dim(self) -> int:
        return self.build_spec().geometry.action_dim

    def provider_kwargs(self) -> dict[str, int | float]:
        return dict(max_state_dim=self.max_state_dim, state_history_length=self.state_history_length,
                    max_num_embodiments=self.max_num_embodiments, max_seq_len=self.max_seq_len,
                    hidden_size=self.hidden_size, input_embedding_dim=self.input_embedding_dim,
                    backbone_embedding_dim=self.backbone_embedding_dim, attn_dropout=self.attn_dropout,
                    attend_text_every_n_blocks=self.attend_text_every_n_blocks,
                    state_dropout_prob=self.state_dropout_prob, num_timestep_buckets=self.num_timestep_buckets)

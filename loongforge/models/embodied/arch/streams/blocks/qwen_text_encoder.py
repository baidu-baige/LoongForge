# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Rank-local Qwen3.5 plain-text features including the final EOS token."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from loongforge.models.embodied.input_masks import require_all

from ..encoders import FrozenEncoder

if TYPE_CHECKING:
    from ...spec.world import WorldModelSpec

__all__ = ["QwenTextEncoder"]


def _identity(root: Path) -> str:
    """Use the same content identity as the upstream online text recipe."""
    hashes = {}
    for path in root.iterdir():
        if path.is_file() and path.suffix in {".json", ".safetensors", ".model", ".txt", ".jinja"}:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            hashes[path.name] = digest.hexdigest()
    index = root / "model.safetensors.index.json"
    weights = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not weights or any(name not in hashes or not name.endswith(".safetensors") for name in weights):
        raise ValueError("Expected complete local Qwen3.5 safetensors weights")
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


class QwenTextEncoder(FrozenEncoder):
    """Group by true length so the recurrent layers never consume padding."""

    @staticmethod
    def load_metadata(root: Path, model_id: str, width: int):
        """Validate the exact assets and load only config and tokenizer during preflight."""
        from transformers import AutoConfig, AutoTokenizer

        if not root.is_dir():
            raise FileNotFoundError(f"Missing Qwen3.5 directory: {root}")
        if _identity(root) != model_id:
            raise ValueError(f"Qwen3.5 model/tokenizer identity differs from the configured model at {root}")
        config = AutoConfig.from_pretrained(root, local_files_only=True)
        if config.model_type not in ("qwen3_5", "qwen3_5_text"):
            raise ValueError("QwenTextEncoder currently supports dense Qwen3.5 models only")
        if config.get_text_config().hidden_size != width:
            raise ValueError("Qwen3.5 text width does not match the expected width")
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        if tokenizer.eos_token_id is None:
            raise ValueError("Qwen3.5 tokenizer must define EOS")
        return config, tokenizer

    def __init__(self, *, spec: WorldModelSpec, device: torch.device, dtype: torch.dtype,
                 path: str, model_id: str, length: int, micro_batch: int, text_slot: str) -> None:
        super().__init__()
        from transformers import Qwen3_5Model, Qwen3_5TextModel

        root = Path(path).expanduser()
        self.context_dim = spec.condition(text_slot).width
        self.length = length
        self.micro_batch = micro_batch
        config, self.tokenizer = self.load_metadata(root, model_id, self.context_dim)
        classes = {"qwen3_5": Qwen3_5Model, "qwen3_5_text": Qwen3_5TextModel}
        # The frozen tower uses BF16 even while the trainable core holds FP32 master weights.
        self.encoder, info = classes[config.model_type].from_pretrained(
            root, dtype=torch.bfloat16, device_map={"": str(device)}, attn_implementation="sdpa",
            local_files_only=True, use_safetensors=True, output_loading_info=True)
        unexpected = set(info.get("unexpected_keys", ())) - {"lm_head.weight"}
        if unexpected or info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete Qwen3.5 model: {info}")
        self._freeze()

    def _apply(self, fn, recurse=True):
        """Honor placement without casting the model's FP32 rotary buffers to its BF16 weight dtype."""
        def move(tensor):
            return tensor.to(device=fn(tensor.new_empty(0)).device)

        return super()._apply(move, recurse=recurse)

    @torch.no_grad()
    def forward(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor]:
        if isinstance(prompts, str) or not prompts or any(not isinstance(p, str) for p in prompts):
            raise ValueError("Expected a nonempty batch of text prompts")
        groups = defaultdict(list)
        for index, prompt in enumerate(prompts):
            ids = self.tokenizer.encode(prompt, add_special_tokens=False)[:self.length - 1]
            ids.append(self.tokenizer.eos_token_id)
            groups[len(ids)].append((index, ids))
        device = next(self.encoder.parameters()).device
        features = torch.zeros((len(prompts), self.length, self.context_dim), device=device, dtype=torch.bfloat16)
        valid = torch.zeros((len(prompts), self.length), device=device, dtype=torch.bool)
        for length, rows in groups.items():
            selected, tokens = zip(*rows)
            indices = torch.tensor(selected, dtype=torch.long, device="cpu").to(device, non_blocking=True)
            inputs = torch.tensor(tokens, dtype=torch.long, device="cpu").to(device, non_blocking=True)
            for start in range(0, len(rows), self.micro_batch):
                ids = inputs[start:start + self.micro_batch]
                index = indices[start:start + self.micro_batch]
                hidden = self.encoder(input_ids=ids, attention_mask=torch.ones_like(ids),
                                      use_cache=False, return_dict=True).last_hidden_state
                if hidden.shape != (len(index), length, self.context_dim):
                    raise ValueError("Invalid Qwen3.5 hidden states")
                require_all(hidden.isfinite(), "Nonfinite Qwen3.5 hidden states")
                features[:, :length].index_copy_(0, index, hidden.to(features.dtype))
                valid[:, :length].index_fill_(0, index, True)
        return features, valid

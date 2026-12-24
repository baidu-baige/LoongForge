# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared offline tokenizer, VLM processor and statistics helpers for preprocessing tests."""

import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast


def write_local_tokenizer(root: Path) -> tuple[Path, PreTrainedTokenizerFast]:
    """Create a minimal offline tokenizer and image/FAST processor config on disk."""
    tok_dir = root / "tok"
    vocab = {
        "<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3,
        "<|propri|>": 4, "<|action|>": 5, "<|image_pad|>": 6,
        "<|video_pad|>": 7, "<|vision_start|>": 8, "<|vision_end|>": 9,
        "Task:": 10, "pick": 11, "Action:": 12, "State:": 13, "place": 14,
    }
    tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        additional_special_tokens=[
            "<|propri|>", "<|action|>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
        ],
        chat_template="{{ messages[0]['content'] }}",
    )
    fast.save_pretrained(tok_dir)
    (tok_dir / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "CLIPImageProcessor",
        "size": {"shortest_edge": 16},
        "crop_size": {"height": 16, "width": 16},
    }))
    (tok_dir / "processor_config.json").write_text(json.dumps({
        "scale": 10.0, "vocab_size": 16, "min_token": 0,
    }))
    return tok_dir, fast


def uniform_stats(dim: int) -> dict[str, list[float]]:
    """Return unit-scale normalization statistics for a vector of length ``dim``."""
    return {
        "mean": [0.0] * dim, "std": [1.0] * dim,
        "min": [-1.0] * dim, "max": [1.0] * dim,
        "q01": [-1.0] * dim, "q99": [1.0] * dim,
    }


class OfflineVLMProcessor:
    """Minimal external HF processor stub allowing repo DataCollators to run unmodified."""

    def __init__(self, tokenizer: PreTrainedTokenizerFast) -> None:
        self.tokenizer = tokenizer

    def apply_chat_template(self, conversation, *, tokenize: bool = False, add_generation_prompt: bool = False) -> str:
        parts = []
        for turn in conversation:
            content = turn.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
            elif isinstance(content, str):
                parts.append(content)
        return " ".join(parts).strip() or "pick"

    def process_vision_info(self, conversations: list) -> tuple[list, None]:
        images = []
        for conversation in conversations:
            found = []
            for turn in conversation:
                content = turn.get("content", [])
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image" and "image" in item:
                            found.append(item["image"])
            images.extend(found or [np.ones((8, 8, 3), dtype=np.uint8)])
        return images, None

    def __call__(
        self, *, text, images, return_tensors: str = "pt", padding=True,
        max_length: int | None = None, truncation: bool = False, add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            text, return_tensors=return_tensors, padding=padding,
            max_length=max_length, truncation=truncation, add_special_tokens=add_special_tokens,
        )
        tensors = [torch.as_tensor(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0 for img in images]
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "pixel_values": torch.stack(tensors),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(tensors), dtype=torch.long),
        }

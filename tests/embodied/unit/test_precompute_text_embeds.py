# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


_PRECOMPUTE_PATH = (
    Path(__file__).resolve().parents[3]
    / "loongforge"
    / "embodied"
    / "data"
    / "datasets"
    / "fastwam"
    / "transforms"
    / "precompute_text_embeds.py"
)
_PRECOMPUTE_SPEC = importlib.util.spec_from_file_location("fastwam_precompute_text_embeds", _PRECOMPUTE_PATH)
if _PRECOMPUTE_SPEC is None or _PRECOMPUTE_SPEC.loader is None:
    raise ImportError(f"Could not load precompute module from {_PRECOMPUTE_PATH}")
_PRECOMPUTE_MODULE = importlib.util.module_from_spec(_PRECOMPUTE_SPEC)
_PRECOMPUTE_SPEC.loader.exec_module(_PRECOMPUTE_MODULE)
_encode_batch = _PRECOMPUTE_MODULE._encode_batch


class _FakeTokenizer:
    def __call__(
        self,
        prompts: list[str],
        *,
        return_mask: bool,
        add_special_tokens: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del prompts, return_mask, add_special_tokens
        return (
            torch.tensor([[1, 2, 0], [3, 0, 0]]),
            torch.tensor([[1, 1, 0], [1, 0, 0]]),
        )


class _FakeTextEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.grad_enabled: bool | None = None

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del mask
        self.grad_enabled = torch.is_grad_enabled()
        return token_ids.float().unsqueeze(-1) * self.scale


class _CachedContextDataset(Dataset[torch.Tensor]):
    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> torch.Tensor:
        del index
        payload = torch.load(self.cache_path, map_location="cpu", weights_only=True)
        return torch.stack([payload["context"].float()], dim=0)


def test_precomputed_context_serializes_from_dataloader_worker(tmp_path: Path) -> None:
    encoder = _FakeTextEncoder()
    context, mask = _encode_batch(encoder, _FakeTokenizer(), ["first", "second"], "cpu")
    cache_path = tmp_path / "context.pt"
    torch.save({"context": context[0].to(torch.float32)}, cache_path)

    worker_context = _CachedContextDataset(cache_path)[0]
    assert ForkingPickler.dumps(worker_context)

    loader = DataLoader(
        _CachedContextDataset(cache_path),
        batch_size=None,
        num_workers=1,
        multiprocessing_context="spawn",
        timeout=15,
    )
    received = list(loader)[0]

    assert encoder.grad_enabled is False
    assert not context.requires_grad
    assert not received.requires_grad
    assert context.shape == (2, 3, 1)
    assert context.dtype == torch.float32
    assert mask.dtype == torch.bool
    assert torch.equal(context, torch.tensor([[[2.0], [4.0], [0.0]], [[6.0], [0.0], [0.0]]]))
    assert torch.equal(mask, torch.tensor([[True, True, False], [True, False, False]]))

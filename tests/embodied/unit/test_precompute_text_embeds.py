# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for FastWAM text embedding precomputation and caching."""

import importlib.util
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset


# Load the standalone script without importing dataset dependencies in the spawned worker.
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
pre = importlib.util.module_from_spec(_PRECOMPUTE_SPEC)
_PRECOMPUTE_SPEC.loader.exec_module(pre)
_encode_batch = pre._encode_batch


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


class _BatchTextEncoder(torch.nn.Module):
    """Tiny text encoder whose parameters require grad unless frozen, tracking grad mode."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_dim)
        self.proj = torch.nn.Linear(hidden_dim, hidden_dim)
        self.saw_grad_enabled: list[bool] = []

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        self.saw_grad_enabled.append(torch.is_grad_enabled())
        return self.proj(self.embed(ids)).masked_fill(~mask.unsqueeze(-1), 1.0)


class _BatchTokenizer:
    """Deterministic tokenizer producing variable-length masks up to ``seq_len``."""

    def __init__(self, seq_len: int = 8):
        self.seq_len = seq_len

    def __call__(self, prompts: list[str], return_mask: bool = True, add_special_tokens: bool = True):
        batch = len(prompts)
        ids = torch.zeros((batch, self.seq_len), dtype=torch.long)
        mask = torch.zeros((batch, self.seq_len), dtype=torch.bool)
        for i, prompt in enumerate(prompts):
            valid_len = max(1, min(self.seq_len, (len(prompt) % (self.seq_len - 1)) + 1))
            ids[i, :valid_len] = torch.arange(1, valid_len + 1, dtype=torch.long)
            mask[i, :valid_len] = True
        return (ids, mask) if return_mask else ids


def test_encode_batch_disables_autograd_and_zeros_padding():
    encoder = _BatchTextEncoder().eval()
    assert any(p.requires_grad for p in encoder.parameters())
    tokenizer = _BatchTokenizer(seq_len=8)

    context, mask = pre._encode_batch(encoder, tokenizer, ["pick cube", "stack red block"], device="cpu")

    assert encoder.saw_grad_enabled == [False]
    assert context.requires_grad is False
    assert context.grad_fn is None
    assert mask.requires_grad is False
    assert context.shape == (2, 8, 16)
    assert torch.all(context[~mask] == 0)


def test_build_and_save_payload_detaches_and_isolates_storage(tmp_path: Path):
    batch_size, seq_len, dim = 4, 8, 16
    raw = torch.randn(batch_size, seq_len, dim, dtype=torch.bfloat16, requires_grad=True)
    non_leaf = raw * 2.0  # non-leaf with requires_grad=True
    batch_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    out_path = tmp_path / "sample.pt"
    payload = pre._build_cache_payload(
        prompt="test prompt",
        prompt_context=non_leaf[0],
        prompt_mask=batch_mask[0],
        save_dtype=torch.bfloat16,
        model_id=pre.DEFAULT_MODEL_ID,
        tokenizer_model_id=pre.DEFAULT_TOKENIZER_MODEL_ID,
        context_len=seq_len,
    )
    assert not payload["context"].requires_grad
    assert payload["context"].grad_fn is None
    pre._save_cache_entry(out_path, payload)

    assert not list(tmp_path.glob("*.tmp.*"))
    loaded = torch.load(out_path, map_location="cpu", weights_only=True)
    ctx = loaded["context"]
    msk = loaded["mask"]
    assert ctx.requires_grad is False
    assert ctx.dtype == torch.bfloat16
    assert msk.dtype == torch.bool
    # Storage must belong solely to this single sample, not the full [B, L, D] batch.
    assert ctx.untyped_storage().nbytes() == ctx.numel() * ctx.element_size()
    assert msk.untyped_storage().nbytes() == msk.numel() * msk.element_size()


def test_save_cache_entry_preserves_existing_file_on_failure(tmp_path: Path, monkeypatch):
    out_path = tmp_path / "sample.pt"
    torch.save({"context": torch.tensor([1.0])}, out_path)
    original = out_path.read_bytes()

    def fail_after_partial_write(payload, path):
        assert path != out_path
        path.write_bytes(b"partial cache")
        raise OSError("simulated save failure")

    monkeypatch.setattr(torch, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated save failure"):
        pre._save_cache_entry(out_path, {"context": torch.tensor([2.0])})

    assert out_path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [out_path]


def test_resolve_shard_and_device_ignores_stale_cluster_env(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    args = pre.parse_args(["--output-dir", "/tmp/out", "--device", "cpu"])
    shard_id, num_shards, device = pre._resolve_shard_and_device(args)

    assert (shard_id, num_shards, device) == (0, 1, "cpu")


def test_resolve_shard_and_device_torchrun_env(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    chosen_devices: list[int] = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: chosen_devices.append(idx))

    args = pre.parse_args(["--output-dir", "/tmp/out", "--device", "cuda"])
    shard_id, num_shards, device = pre._resolve_shard_and_device(args)

    assert (shard_id, num_shards, device) == (2, 4, "cuda:2")
    assert chosen_devices == [2]


@pytest.mark.parametrize(
    ("flag", "value"), [("--num-shards", "1"), ("--shard-id", "0"), ("--local-rank", "0")]
)
def test_resolve_shard_and_device_rejects_manual_flags_under_torchrun(monkeypatch, flag, value):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")

    args = pre.parse_args(["--output-dir", "/tmp/out", "--device", "cpu", flag, value])
    with pytest.raises(ValueError, match="cannot be combined with torchrun"):
        pre._resolve_shard_and_device(args)


def test_resolve_shard_and_device_validates_bounds(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    args = pre.parse_args(["--output-dir", "/tmp/out", "--device", "cpu", "--num-shards", "2", "--shard-id", "2"])
    with pytest.raises(ValueError, match="--shard-id"):
        pre._resolve_shard_and_device(args)


@pytest.mark.parametrize(
    ("save_workers", "save_dtype_args", "expected_dtype"),
    [(0, [], torch.bfloat16), (2, ["--save-dtype", "float32"], torch.float32)],
)
def test_main_multi_shard_disjoint_and_resumable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    save_workers: int,
    save_dtype_args: list[str],
    expected_dtype: torch.dtype,
) -> None:
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    prompts_file = tmp_path / "prompts.txt"
    tasks = [f"task number {i}" for i in range(10)]
    prompts_file.write_text("\n".join(tasks) + "\n", encoding="utf-8")
    out_dir = tmp_path / f"cache_w{save_workers}"

    encoded_prompts: list[str] = []
    fake_encoder = _BatchTextEncoder().eval()
    fake_tokenizer = _BatchTokenizer(seq_len=8)
    orig_encode = pre._encode_batch

    def _tracking_encode(text_encoder, tokenizer, prompts, device):
        encoded_prompts.extend(prompts)
        return orig_encode(text_encoder, tokenizer, prompts, device)

    def _load_fake_encoder(args, device, dtype):
        return fake_encoder.to(device=device, dtype=dtype), fake_tokenizer

    monkeypatch.setattr(pre, "_load_text_encoder", _load_fake_encoder)
    monkeypatch.setattr(pre, "_encode_batch", _tracking_encode)

    num_shards = 3
    formatted_prompts = [pre._format_prompt(task) for task in tasks]
    for shard_id in range(num_shards):
        first_prompt = len(encoded_prompts)
        pre.main(
            [
                "--prompt-file",
                str(prompts_file),
                "--output-dir",
                str(out_dir),
                "--context-len",
                "8",
                "--batch-size",
                "2",
                "--device",
                "cpu",
                "--dtype",
                "bfloat16",
                "--num-shards",
                str(num_shards),
                "--shard-id",
                str(shard_id),
                "--save-workers",
                str(save_workers),
                *save_dtype_args,
            ]
        )
        assert encoded_prompts[first_prompt:] == formatted_prompts[shard_id::num_shards]
    pt_files = sorted(out_dir.glob("*.pt"))
    assert len(pt_files) == 10
    for pt_file in pt_files:
        data = torch.load(pt_file, map_location="cpu", weights_only=True)
        assert data["context"].requires_grad is False
        assert data["context"].dtype == expected_dtype
        assert data["mask"].requires_grad is False

    # Re-running without --overwrite must skip all existing entries.
    encoded_prompts.clear()
    pre.main(
        [
            "--prompt-file",
            str(prompts_file),
            "--output-dir",
            str(out_dir),
            "--context-len",
            "8",
            "--device",
            "cpu",
            "--save-workers",
            str(save_workers),
            *save_dtype_args,
        ]
    )
    assert encoded_prompts == []


def test_collator_detaches_legacy_requires_grad_cache_and_pickles(tmp_path: Path):
    from loongforge.embodied.data.datasets.fastwam.transforms.fastwam_collator import FastWAMPreprocessor

    model_cfg = SimpleNamespace(
        tokenizer_max_len=8,
        video_dit_config={"text_dim": 16},
        model_id=pre.DEFAULT_MODEL_ID,
    )
    data_cfg = SimpleNamespace(
        num_video_frames=5,
        text_embedding_cache_dir=str(tmp_path),
    )
    preprocessor = FastWAMPreprocessor(model_cfg, data_cfg)
    enc_id = pre._model_id_to_enc_id(pre.DEFAULT_MODEL_ID)

    # Simulate legacy broken cache files whose saved context has requires_grad=True.
    prompts = ["A video recorded: pick cube", "A video recorded: place cup"]
    for prompt in prompts:
        path = pre._cache_path(tmp_path, prompt, context_len=8, enc_id=enc_id)
        ctx = torch.randn(8, 16, dtype=torch.float32, requires_grad=True)
        mask = torch.tensor([True, True, True, False, False, False, False, False], dtype=torch.bool)
        torch.save({"context": ctx, "mask": mask}, path)

    examples = [
        {
            "video": torch.zeros(3, 5, 16, 16),
            "action": torch.zeros(4, 7),
            "prompt": prompt,
        }
        for prompt in prompts
    ]

    batch = preprocessor(examples)
    assert batch.context.requires_grad is False
    assert batch.context.grad_fn is None
    assert batch.context_mask.requires_grad is False
    # Exact multiprocessing reduction path that crashed in issue #374.
    serialized = ForkingPickler.dumps(batch)
    assert len(serialized) > 0

    # Also verify pre-populated example["context"] branch detaches cleanly.
    examples_with_ctx = [
        {
            "video": torch.zeros(3, 5, 16, 16),
            "action": torch.zeros(4, 7),
            "context": torch.randn(8, 16, requires_grad=True) * 2,
            "context_mask": torch.ones(8, dtype=torch.bool),
        }
        for _ in range(2)
    ]
    batch_direct = preprocessor(examples_with_ctx)
    assert batch_direct.context.requires_grad is False
    assert batch_direct.context.grad_fn is None
    assert not batch_direct.context_mask.requires_grad
    assert len(ForkingPickler.dumps(batch_direct)) > 0

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from FastWAM (https://github.com/yuantianyuan01/FastWAM).
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Precompute FastWAM text embeddings for LoongForge datasets.

The FastWAM collator looks up cached prompt embeddings by filename:

    {sha256(prompt)}.t5_len{context_len}.{enc_id}.pt

where ``prompt`` is the fully formatted FastWAM prompt. This script scans task
strings from LeRobot-style metadata or explicit prompt files, encodes them with
the same Wan T5 tokenizer/text encoder used by LoongForge FastWAM, and writes
cache files consumable by ``FastWAMPreprocessor``.

Multi-GPU execution is supported out of the box via ``torchrun`` (which sets
``RANK``, ``WORLD_SIZE``, and ``LOCAL_RANK``) or manual sharding via
``--num-shards`` / ``--shard-id``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import torch

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None


DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_PROMPT_TEMPLATE = "A video recorded from a robot's point of view executing the following instruction: {task}"

logger = logging.getLogger("precompute_fastwam_text_embeds")


def _model_id_to_enc_id(model_id: str) -> str:
    """Convert a HuggingFace model ID to a filesystem-safe encoder identifier."""
    base = str(model_id).split("/")[-1]
    enc_id = re.sub(r"[^a-z0-9]+", "", base.lower())
    return enc_id or "textenc"


def _read_jsonl(path: Path) -> Iterable[dict]:
    """Yield parsed JSON objects from a newline-delimited JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _tasks_from_lerobot_root(root: Path) -> list[str]:
    """Collect task strings from a LeRobot dataset root's meta/tasks.jsonl."""
    task_paths = []
    direct_tasks_path = root / "meta" / "tasks.jsonl"
    if direct_tasks_path.exists():
        task_paths.append(direct_tasks_path)
    else:
        task_paths.extend(sorted(root.glob("*/meta/tasks.jsonl")))

    if not task_paths:
        return []

    tasks = []
    for tasks_path in task_paths:
        for item in _read_jsonl(tasks_path):
            task = item.get("task") or item.get("instruction") or item.get("prompt")
            if task is not None:
                tasks.append(str(task))
    return tasks


def _tasks_from_file(path: Path) -> list[str]:
    """Load task strings from a plain text or JSONL prompt file."""
    if path.suffix == ".jsonl":
        tasks = []
        for item in _read_jsonl(path):
            if isinstance(item, dict):
                task = item.get("task") or item.get("instruction") or item.get("prompt") or item.get("text")
            else:
                task = item
            if task is not None:
                tasks.append(str(task))
        return tasks

    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _collect_tasks(dataset_roots: list[Path], prompt_files: list[Path], prompts: list[str]) -> list[str]:
    """Aggregate and deduplicate tasks from dataset roots, prompt files, and inline prompts."""
    tasks = []
    for root in dataset_roots:
        root_tasks = _tasks_from_lerobot_root(root)
        if not root_tasks:
            logger.warning("No tasks found under %s/meta/tasks.jsonl or %s/*/meta/tasks.jsonl", root, root)
        tasks.extend(root_tasks)
    for path in prompt_files:
        tasks.extend(_tasks_from_file(path))
    tasks.extend(prompts)

    seen = set()
    unique = []
    for task in tasks:
        if task not in seen:
            seen.add(task)
            unique.append(task)
    return unique


def _format_prompt(task: str) -> str:
    """Apply the prompt template to a task string, skipping already-formatted prompts."""
    if task.startswith("A video recorded"):
        return task
    return DEFAULT_PROMPT_TEMPLATE.format(task=task)


def _resolve_dtype(dtype: str):
    """Map a dtype string (bf16/fp16/fp32 and aliases) to a torch.dtype."""
    normalized = dtype.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


@contextlib.contextmanager
def _download_lock(model_id: str, tokenizer_model_id: str):
    """Serialize concurrent model downloads across processes on the same host."""
    if fcntl is None:
        yield
        return

    digest = hashlib.sha256(f"{model_id}|{tokenizer_model_id}".encode("utf-8")).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"fastwam_text_encoder_download_{digest}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _resolve_shard_and_device(args: argparse.Namespace) -> tuple[int, int, str]:
    """Resolve ``(shard_id, num_shards, device)`` from CLI flags and ``torchrun`` env vars."""
    # Only inherit RANK/WORLD_SIZE from the environment when LOCAL_RANK is also present
    # (as set by torchrun), so stale cluster scheduler WORLD_SIZE/RANK env vars cannot
    # silently skip prompts during single-process execution.
    launched_by_torchrun = "LOCAL_RANK" in os.environ
    if launched_by_torchrun and any(
        value is not None for value in (args.num_shards, args.shard_id, args.local_rank)
    ):
        raise ValueError(
            "Manual flags --num-shards, --shard-id, and --local-rank cannot be combined with torchrun, "
            "which assigns RANK, WORLD_SIZE, and LOCAL_RANK per worker."
        )

    num_shards = args.num_shards
    if num_shards is None:
        num_shards = int(os.environ.get("WORLD_SIZE", "1")) if launched_by_torchrun else 1

    shard_id = args.shard_id
    if shard_id is None:
        shard_id = int(os.environ.get("RANK", "0")) if launched_by_torchrun else 0

    if num_shards < 1:
        raise ValueError(f"--num-shards must be >= 1, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"--shard-id must be in [0, {num_shards - 1}], got {shard_id}")

    device = args.device
    if device == "cuda" or device.startswith("cuda:"):
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available; falling back to CPU")
            return shard_id, num_shards, "cpu"

        gpu_count = torch.cuda.device_count()
        if device == "cuda":
            if args.local_rank is not None:
                local_rank = args.local_rank
            elif launched_by_torchrun:
                local_rank = int(os.environ["LOCAL_RANK"])
            elif num_shards > 1:
                local_rank = shard_id % gpu_count
            else:
                local_rank = 0
            if not (0 <= local_rank < gpu_count):
                raise ValueError(f"local_rank {local_rank} out of range for {gpu_count} visible CUDA device(s)")
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device_index = int(device.split(":", 1)[1])
            if not (0 <= device_index < gpu_count):
                raise ValueError(f"CUDA device {device} out of range for {gpu_count} visible CUDA device(s)")
            torch.cuda.set_device(device_index)

    return shard_id, num_shards, device


def _load_text_encoder(args: argparse.Namespace, device: str, dtype: torch.dtype):
    """Load the Wan T5 text encoder and tokenizer from the configured model paths."""
    from loongforge.models.embodied.fastwam.wan.loader import _load_registered_model, _resolve_configs
    from loongforge.models.embodied.fastwam.wan.text_encoder import HuggingfaceTokenizer

    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=args.model_id,
        tokenizer_model_id=args.tokenizer_model_id,
        redirect_common_files=True,
    )
    with _download_lock(args.model_id, args.tokenizer_model_id):
        text_config.download_if_necessary()
        tokenizer_config.download_if_necessary()

    text_encoder = (
        _load_registered_model(
            text_config.path,
            "wan_video_text_encoder",
            torch_dtype=dtype,
            device=device,
        )
        .eval()
        .requires_grad_(False)
    )
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path,
        seq_len=args.context_len,
        clean="whitespace",
    )
    return text_encoder, tokenizer


@torch.no_grad()
def _encode_batch(text_encoder, tokenizer, prompts: list[str], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a batch of prompts and zero-pad positions beyond each sequence's true length."""
    ids, mask = tokenizer(prompts, return_mask=True, add_special_tokens=True)
    ids = ids.to(device)
    mask = mask.to(device, dtype=torch.bool)
    context = text_encoder(ids, mask)
    seq_lens = mask.gt(0).sum(dim=1).long()
    for index, seq_len in enumerate(seq_lens):
        context[index, seq_len:] = 0
    return context.detach().cpu(), mask.detach().cpu()


def _build_cache_payload(
    prompt: str,
    prompt_context: torch.Tensor,
    prompt_mask: torch.Tensor,
    save_dtype: torch.dtype,
    model_id: str,
    tokenizer_model_id: str,
    context_len: int,
) -> dict:
    """Build a standalone, detached cache payload with dedicated per-sample tensor storage."""
    # copy=True guarantees each saved sample owns its own [L, D] / [L] storage instead of
    # serializing the entire batch's underlying storage when prompt_context/prompt_mask is a view.
    return {
        "context": prompt_context.detach().to(
            dtype=save_dtype,
            copy=True,
            memory_format=torch.contiguous_format,
        ),
        "mask": prompt_mask.detach().to(
            dtype=torch.bool,
            copy=True,
            memory_format=torch.contiguous_format,
        ),
        "prompt": prompt,
        "model_id": model_id,
        "tokenizer_model_id": tokenizer_model_id,
        "context_len": context_len,
    }


def _save_cache_entry(path: Path, payload: dict) -> None:
    """Atomically save a cache payload to ``path`` via a per-thread temp file."""
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _cache_path(cache_dir: Path, prompt: str, context_len: int, enc_id: str) -> Path:
    """Return the cache file path for a given prompt, context length, and encoder id."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}.t5_len{context_len}.{enc_id}.pt"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the text embedding precompute script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        action="append",
        default=[],
        help="LeRobot dataset root with meta/tasks.jsonl. Can be repeated.",
    )
    parser.add_argument(
        "--prompt-file",
        action="append",
        default=[],
        help="Text/jsonl prompt file. Can be repeated.",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="Single raw task/prompt string. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for FastWAM text embedding cache files.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-model-id", default=DEFAULT_TOKENIZER_MODEL_ID)
    parser.add_argument("--context-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
        help="Compute dtype for the text encoder.",
    )
    parser.add_argument(
        "--save-dtype",
        default=None,
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
        help=(
            "Dtype for saved context tensors (defaults to --dtype). "
            "Changing --save-dtype for an existing cache requires --overwrite or a new --output-dir."
        ),
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="Total number of data-parallel shards (defaults to WORLD_SIZE under torchrun, else 1).",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=None,
        help="Zero-based shard index for this worker (defaults to RANK under torchrun, else 0).",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=None,
        help="Local CUDA device index (defaults to LOCAL_RANK under torchrun).",
    )
    parser.add_argument(
        "--save-workers",
        type=int,
        default=4,
        help="Background I/O threads per process for atomic torch.save (0 disables threading).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Log progress every N batches (always logs the final batch).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point: collect prompts, shard across workers, encode, and write cache files."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    shard_id, num_shards, device = _resolve_shard_and_device(args)
    rank_prefix = f"[shard {shard_id}/{num_shards} | {device}]"

    dataset_roots = [Path(path).expanduser() for path in args.dataset_root]
    prompt_files = [Path(path).expanduser() for path in args.prompt_file]
    tasks = _collect_tasks(dataset_roots, prompt_files, args.prompt)
    prompts = [_format_prompt(task) for task in tasks]
    prompts = list(dict.fromkeys(prompts))
    if not prompts:
        raise ValueError("No prompts found. Provide --dataset-root, --prompt-file, or --prompt.")

    cache_dir = Path(args.output_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    enc_id = _model_id_to_enc_id(args.model_id)

    # Shard deterministically before checking path.exists() so each worker only stats its own slice
    # and no two workers can ever race on the same output file.
    shard_prompts = prompts[shard_id::num_shards]
    pending = [
        prompt
        for prompt in shard_prompts
        if args.overwrite or not _cache_path(cache_dir, prompt, args.context_len, enc_id).exists()
    ]

    logger.info(
        "%s Collected %d unique prompt(s) globally; %d assigned to this shard; %d need encoding",
        rank_prefix,
        len(prompts),
        len(shard_prompts),
        len(pending),
    )
    if shard_id == 0:
        logger.info("Cache directory: %s", cache_dir)
        logger.info("Filename encoder id: %s", enc_id)
    if not pending:
        return

    dtype = _resolve_dtype(args.dtype)
    save_dtype = _resolve_dtype(args.save_dtype) if args.save_dtype is not None else dtype
    text_encoder, tokenizer = _load_text_encoder(args, device, dtype)

    total = len(pending)
    log_interval = max(1, args.log_interval)
    start_time = time.monotonic()

    max_in_flight = max(args.save_workers * 8, args.batch_size * 2) if args.save_workers > 0 else 0
    in_flight: deque[Future] = deque()

    with contextlib.ExitStack() as stack:
        executor = (
            stack.enter_context(ThreadPoolExecutor(max_workers=args.save_workers)) if args.save_workers > 0 else None
        )
        try:
            for batch_idx, start in enumerate(range(0, total, args.batch_size), start=1):
                batch_prompts = pending[start : start + args.batch_size]
                context, mask = _encode_batch(text_encoder, tokenizer, batch_prompts, device)
                for prompt, prompt_context, prompt_mask in zip(batch_prompts, context, mask, strict=True):
                    path = _cache_path(cache_dir, prompt, args.context_len, enc_id)
                    payload = _build_cache_payload(
                        prompt=prompt,
                        prompt_context=prompt_context,
                        prompt_mask=prompt_mask,
                        save_dtype=save_dtype,
                        model_id=args.model_id,
                        tokenizer_model_id=args.tokenizer_model_id,
                        context_len=args.context_len,
                    )
                    if executor is not None:
                        in_flight.append(executor.submit(_save_cache_entry, path, payload))
                        while len(in_flight) >= max_in_flight:
                            in_flight.popleft().result()
                    else:
                        _save_cache_entry(path, payload)

                done = min(start + len(batch_prompts), total)
                if batch_idx % log_interval == 0 or done == total:
                    elapsed = max(time.monotonic() - start_time, 1e-6)
                    logger.info(
                        "%s Encoded %d/%d prompt(s) (%.1f prompts/s)",
                        rank_prefix,
                        done,
                        total,
                        done / elapsed,
                    )

            while in_flight:
                in_flight.popleft().result()
        except BaseException:
            for future in in_flight:
                future.cancel()
            raise


if __name__ == "__main__":
    main()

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
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Iterable

import torch

from loongforge.embodied.data.datasets.lerobot_metadata import read_source_task_texts
from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import (
    DEFAULT_ROBOT_PROMPT,
    cache_path as _cache_path,
    encode_batch as _encode_batch,
    format_robot_prompt,
    load_text_encoder as _load_text_encoder,
    model_id_to_enc_id as _model_id_to_enc_id,
    resolve_dtype as _resolve_dtype,
)


DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_PROMPT_TEMPLATE = DEFAULT_ROBOT_PROMPT

logger = logging.getLogger("precompute_fastwam_text_embeds")


def _read_jsonl(path: Path) -> Iterable[dict]:
    """Yield parsed JSON objects from a newline-delimited JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _tasks_from_lerobot_root(root: Path) -> list[str]:
    """Collect task strings from a LeRobot dataset root (v2 JSONL or v3 parquet)."""
    candidate_roots = []
    if (root / "meta" / "tasks.parquet").is_file() or (root / "meta" / "tasks.jsonl").is_file():
        candidate_roots.append(root)
    else:
        seen_roots: set[Path] = set()
        for pattern in ("*/meta/tasks.parquet", "*/meta/tasks.jsonl"):
            for tasks_path in sorted(root.glob(pattern)):
                ds_root = tasks_path.parent.parent
                if ds_root not in seen_roots:
                    seen_roots.add(ds_root)
                    candidate_roots.append(ds_root)

    if not candidate_roots:
        return []

    tasks: list[str] = []
    for ds_root in candidate_roots:
        tasks.extend(read_source_task_texts(ds_root))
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
            logger.warning(
                "No tasks found under %s/meta/tasks.{parquet,jsonl} or %s/*/meta/tasks.{parquet,jsonl}",
                root, root,
            )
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
    return format_robot_prompt(task, DEFAULT_PROMPT_TEMPLATE)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the text embedding precompute script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", action="append", default=[],
        help="LeRobot dataset root with meta/tasks.{parquet,jsonl}. Can be repeated.",
    )
    parser.add_argument(
        "--prompt-file", action="append", default=[],
        help="Text/jsonl prompt file. Can be repeated.",
    )
    parser.add_argument(
        "--prompt", action="append", default=[],
        help="Single raw task/prompt string. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Directory for FastWAM text embedding cache files.",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-model-id", default=DEFAULT_TOKENIZER_MODEL_ID)
    parser.add_argument("--context-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entry point: collect prompts, encode them, and write cache files."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()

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
    pending = [
        prompt for prompt in prompts
        if args.overwrite or not _cache_path(cache_dir, prompt, args.context_len, enc_id).exists()
    ]

    logger.info("Collected %d unique prompt(s); %d need encoding", len(prompts), len(pending))
    logger.info("Cache directory: %s", cache_dir)
    logger.info("Filename encoder id: %s", enc_id)
    if not pending:
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA is not available; falling back to CPU")
        args.device = "cpu"
    dtype = _resolve_dtype(args.dtype)
    text_encoder, tokenizer = _load_text_encoder(
        model_id=args.model_id,
        tokenizer_model_id=args.tokenizer_model_id,
        context_len=args.context_len,
        device=args.device,
        dtype=dtype,
    )

    for start in range(0, len(pending), args.batch_size):
        batch_prompts = pending[start:start + args.batch_size]
        context, mask = _encode_batch(text_encoder, tokenizer, batch_prompts, args.device)
        for prompt, prompt_context, prompt_mask in zip(batch_prompts, context, mask, strict=True):
            path = _cache_path(cache_dir, prompt, args.context_len, enc_id)
            torch.save(
                {
                    "context": prompt_context.to(torch.float32),
                    "mask": prompt_mask.to(torch.bool),
                    "prompt": prompt,
                    "model_id": args.model_id,
                    "tokenizer_model_id": args.tokenizer_model_id,
                    "context_len": args.context_len,
                },
                path,
            )
        logger.info("Encoded %d/%d prompt(s)", min(start + len(batch_prompts), len(pending)), len(pending))


if __name__ == "__main__":
    main()

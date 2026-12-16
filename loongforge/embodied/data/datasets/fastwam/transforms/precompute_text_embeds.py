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

if __package__:
    from loongforge.embodied.data.datasets import lerobot_metadata
    from loongforge.embodied.data.datasets.transforms.utils import wan_text_cache
else:
    # Direct script execution must also work without importing the dataset package or LeRobot.
    import sys

    datasets_dir = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(datasets_dir), str(datasets_dir / "transforms" / "utils")]
    try:
        import lerobot_metadata
        import wan_text_cache
    finally:
        del sys.path[:2]


DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_PROMPT_TEMPLATE = wan_text_cache.DEFAULT_ROBOT_PROMPT

logger = logging.getLogger("precompute_fastwam_text_embeds")


def _read_jsonl(path: Path) -> Iterable[dict]:
    """Yield parsed JSON objects from a newline-delimited JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _tasks_from_lerobot_root(root: Path) -> list[str]:
    """Collect v2 JSONL or v3 Parquet tasks from one dataset or its immediate children."""
    meta = root / "meta"
    if (meta / "tasks.jsonl").is_file() or (meta / "tasks.parquet").is_file():
        sources = [meta]
    else:
        sources = sorted(root.glob("*/meta"))

    return [task for source in sources for task in lerobot_metadata.read_source_task_texts(source.parent)]


def _tasks_from_file(path: Path) -> list[str]:
    """Load task strings from a plain text or JSONL prompt file."""
    if path.suffix == ".jsonl":
        tasks = []
        keys = ("task", "instruction", "prompt", "text")
        for item in _read_jsonl(path):
            values = (item.get(key) for key in keys) if isinstance(item, dict) else (item,)
            for task in values:
                if task is not None and str(task).strip():
                    tasks.append(str(task))
                    break
        return tasks

    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _collect_tasks(dataset_roots: list[Path], prompt_files: list[Path], prompts: list[str]) -> list[str]:
    """Aggregate and deduplicate tasks from dataset roots, prompt files, and inline prompts."""
    tasks = []
    for root in dataset_roots:
        root_tasks = _tasks_from_lerobot_root(root)
        if not root_tasks:
            logger.warning("No tasks.jsonl or tasks.parquet entries found under %s", root)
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
    return wan_text_cache.format_robot_prompt(task, DEFAULT_PROMPT_TEMPLATE)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the text embedding precompute script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", action="append", default=[],
        help="LeRobot root with meta/tasks.jsonl or meta/tasks.parquet. Can be repeated.",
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
    enc_id = wan_text_cache.model_id_to_enc_id(args.model_id)
    pending = [
        prompt for prompt in prompts
        if args.overwrite or not wan_text_cache.cache_path(cache_dir, prompt, args.context_len, enc_id).exists()
    ]

    logger.info("Collected %d unique prompt(s); %d need encoding", len(prompts), len(pending))
    logger.info("Cache directory: %s", cache_dir)
    logger.info("Filename encoder id: %s", enc_id)
    if not pending:
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA is not available; falling back to CPU")
        args.device = "cpu"
    from loongforge.embodied.model.fastwam.wan.loader import load_wan_text_encoder
    from loongforge.embodied.model.fastwam.wan.text_encoder import encode_batch, resolve_dtype

    text_encoder, tokenizer = load_wan_text_encoder(
        model_id=args.model_id,
        tokenizer_model_id=args.tokenizer_model_id,
        context_len=args.context_len,
        device=args.device,
        dtype=resolve_dtype(args.dtype),
    )

    for start in range(0, len(pending), args.batch_size):
        batch_prompts = pending[start:start + args.batch_size]
        context, mask = encode_batch(text_encoder, tokenizer, batch_prompts, args.device)
        for prompt, prompt_context, prompt_mask in zip(batch_prompts, context, mask, strict=True):
            path = wan_text_cache.cache_path(cache_dir, prompt, args.context_len, enc_id)
            payload = wan_text_cache.text_cache_payload(
                prompt_context, prompt_mask, prompt=prompt, model_id=args.model_id,
                tokenizer_model_id=args.tokenizer_model_id, context_len=args.context_len,
            )
            torch.save(payload, path)
        logger.info("Encoded %d/%d prompt(s)", min(start + len(batch_prompts), len(pending)), len(pending))


if __name__ == "__main__":
    main()
else:
    # Keep the original module exports without loading the model package for standalone cache hits.
    from loongforge.embodied.model.fastwam.wan.text_encoder import encode_batch as encode_batch
    from loongforge.embodied.model.fastwam.wan.text_encoder import resolve_dtype as resolve_dtype

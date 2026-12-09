# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Precompute Wan T5 text embedding caches for embodied LeRobot datasets."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import torch

from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import (
    cache_path,
    encode_batch,
    load_text_encoder,
    model_id_to_enc_id,
    resolve_dtype,
)

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _read_tasks(root: Path, version: str) -> dict[int, str]:
    from loongforge.embodied.data.datasets.internw0_delta.pretrain_dataset import read_source_tasks

    return read_source_tasks(root, version)


def _source_prompts(args):
    if args.manifest:
        from loongforge.embodied.data.datasets.internw0_delta.pretrain_dataset import load_pretrain_manifest

        _, sources = load_pretrain_manifest(args.manifest)
        for source in sources:
            tasks = _read_tasks(source.root, source.version)
            if not tasks:
                raise ValueError(f"No tasks found for source {source.name}")
            for task in tasks.values():
                yield (
                    source.prompt_template.format(task=task),
                    Path(source.text_embedding_cache_dir),
                    source.text_embedding_cache_tag,
                )
    else:
        for root in args.dataset_root:
            root = Path(root).expanduser()
            info = json.loads((root / "meta/info.json").read_text())
            tasks = _read_tasks(root, info.get("codebase_version", "v2.1"))
            if not tasks:
                raise ValueError(f"No tasks found in {root}")
            for task in tasks.values():
                prompt = task if task.startswith("A video recorded") else args.prompt_template.format(task=task)
                yield prompt, Path(args.output_dir).expanduser(), args.cache_tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", help="Native mixed-source pretraining manifest")
    group.add_argument("--dataset-root", action="append", help="Posttraining LeRobot root; may be repeated")
    parser.add_argument("--output-dir", help="Posttraining text embedding cache directory")
    parser.add_argument("--prompt-template", default=DEFAULT_PROMPT)
    parser.add_argument("--cache-tag", default="wan22ti2v5b")
    parser.add_argument("--model-id", default="Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--tokenizer-model-id", default="Wan-AI/Wan2.1-T2V-1.3B")
    parser.add_argument("--context-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.dataset_root and not args.output_dir:
        parser.error("--output-dir is required with --dataset-root")
    if min(args.context_len, args.batch_size) <= 0:
        parser.error("--context-len and --batch-size must be positive")
    destinations = defaultdict(set)
    total = set()
    for prompt, directory, tag in _source_prompts(args):
        path = cache_path(directory, prompt, args.context_len, tag)
        total.add(path)
        canonical = cache_path(directory, prompt, args.context_len, model_id_to_enc_id(args.model_id))
        if args.overwrite or not (path.is_file() or canonical.is_file()):
            destinations[prompt].add(path)
    count = sum(len(paths) for paths in destinations.values())
    print(f"Text cache targets: {len(total)}, missing or requested: {count}", flush=True)
    if args.check_only:
        if count:
            for paths in list(destinations.values())[:10]:
                print(*sorted(map(str, paths)), sep="\n")
            raise SystemExit(1)
        return
    if not destinations:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select --device cpu or run on a GPU host")
    encoder, tokenizer = load_text_encoder(
        model_id=args.model_id,
        tokenizer_model_id=args.tokenizer_model_id,
        context_len=args.context_len,
        device=args.device,
        dtype=resolve_dtype(args.dtype),
    )
    prompts = list(destinations)
    with torch.inference_mode():
        for start in range(0, len(prompts), args.batch_size):
            batch = prompts[start : start + args.batch_size]
            context, masks = encode_batch(encoder, tokenizer, batch, args.device)
            for prompt, value, mask in zip(batch, context, masks, strict=True):
                payload = {
                    "context": value.float(),
                    "mask": mask.bool(),
                    "prompt": prompt,
                    "model_id": args.model_id,
                    "tokenizer_model_id": args.tokenizer_model_id,
                    "context_len": args.context_len,
                }
                for path in destinations[prompt]:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
                        temporary = Path(handle.name)
                    try:
                        torch.save(payload, temporary)
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
            print(f"Encoded {min(start + len(batch), len(prompts))}/{len(prompts)} prompts", flush=True)


if __name__ == "__main__":
    main()

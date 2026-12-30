# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2.5-VL turn-level SFT, episode-synchronized updates and frozen scoring."""

import argparse
import hashlib
import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TEMPLATE = ROOT / "loongforge/data/chat_templates/qwen3_vl_hf_training.jinja"
if not __package__:
    sys.path.insert(0, str(ROOT))


def stage1_batches(index, split, load, batch_size, seed, limit):
    """Shuffle supervised decisions across episodes. A final short batch gets its own denominator."""
    raw = index.read_bytes()
    rows = json.loads(raw)
    selected = range(len(rows))
    if split:
        metadata = json.loads(split.read_bytes())
        if "index_sha256" in metadata and metadata["index_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("Split references a different index")
        selected = metadata["train"]
        val = metadata.get("val", [])
        if (
            not set(selected).isdisjoint(val)
            or len(set(selected)) != len(selected)
            or any(type(i) is not int or not 0 <= i < len(rows) for i in [*selected, *val])
        ):
            raise ValueError("Invalid or overlapping train/val indices")

    pairs = []
    seen = set()
    for i in selected:
        row = rows[i]
        if not row.get("output") or row.get("success") is False:
            continue
        path = (index.parent / row["output"] / "fast_rua/decisions.jsonl").resolve()
        if path in seen:
            raise ValueError(f"Repeated decisions file: {path}")
        seen.add(path)
        ds = load(path)
        pairs.extend((ds, j) for j in ds.supervised_indices())
    if not pairs:
        raise ValueError("No supervised decisions in the training split")
    random.Random(seed).shuffle(pairs)
    stop = min(len(pairs), limit * batch_size) if limit else len(pairs)
    for start in range(0, stop, batch_size):
        yield None, pairs[start : start + batch_size]


def paired_batches(entries, load):
    """Keep plan order and fail if the decision mask has changed since conversion."""
    seen = set()
    for row in entries:
        path = Path(row["decisions"]).resolve()
        if path in seen:
            raise ValueError(f"Repeated decisions file: {path}")
        seen.add(path)
        ds = load(path)
        indices = ds.supervised_indices()
        if not indices or indices != row["supervised"]:
            raise ValueError(f"Supervised decisions do not match the plan: {path}")
        if row.get("task") and any(r["meta"]["task"] != row["task"] for r in ds.rows):
            raise ValueError(f"Task does not match the plan: {path}")
        yield row["episode"], [(ds, i) for i in indices]


def turn_loss(model, pairs, prepare, device, weight, train):
    """Mean token CE per response, averaged over responses. Free each turn's graph immediately."""
    import torch
    from examples.embodied.hier_distill.preference import response_ce

    total = torch.zeros((), device=device)
    tokens = 0
    with torch.set_grad_enabled(train):
        for ds, i in pairs:
            batch = prepare(ds[i])
            labels = batch.pop("labels")[0]
            positions = (labels[1:] != -100).nonzero(as_tuple=True)[0]
            if not positions.numel() or labels[0].item() != -100:
                raise ValueError(f"Invalid response labels at decision {i}")
            target = labels[positions + 1]
            ce = response_ce(model, (batch, positions, target), device) / target.numel()
            if train:
                (ce * (weight / len(pairs))).backward()
            total += ce.detach()
            tokens += target.numel()
    return total.item() / len(pairs), tokens


class StagedAdamW:
    """Keep FP32 moments in pinned host memory between steps, staging one parameter bucket at a time."""

    def __init__(self, params, lr, max_elements=100_000_000):
        import torch

        self.device = params[0].device
        self.groups = []
        bucket, size = [], 0
        for p in params:
            if p.device != self.device or p.dtype != torch.float32:
                raise ValueError("Staging requires FP32 parameters on one device")
            if bucket and size + p.numel() > max_elements:
                self._add(bucket, size, lr)
                bucket, size = [], 0
            bucket.append(p)
            size += p.numel()
        self._add(bucket, size, lr)

    def _add(self, group, size, lr):
        import torch

        cuda = self.device.type == "cuda"
        opt = torch.optim.AdamW(group, lr=lr, fused=cuda)
        for p in group:
            opt.state[p]["step"] = torch.zeros((), dtype=torch.float32, device=self.device)
        host = torch.zeros(2 * size, device="cpu", dtype=torch.float32, pin_memory=cuda)
        self.groups.append((opt, group, host))

    def step(self):
        import torch

        # Both copies and all optimizer kernels are ordered on the same stream.
        scratch = torch.empty(max(h.numel() for _, _, h in self.groups), dtype=torch.float32, device=self.device)
        for opt, group, host in self.groups:
            slab = scratch[: host.numel()]
            slab.copy_(host, non_blocking=True)
            avg, square = slab.chunk(2)
            offset = 0
            for p in group:
                end = offset + p.numel()
                opt.state[p]["exp_avg"] = avg[offset:end].view_as(p)
                opt.state[p]["exp_avg_sq"] = square[offset:end].view_as(p)
                offset = end
            opt.step()
            host.copy_(slab, non_blocking=True)
            for p in group:
                del opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]
                p.grad = None


def load_model(args, device):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    train = args.mode != "frozen"
    lora = bool(args.adapter or args.lora_rank)
    if (args.model / "adapter_config.json").exists():
        raise ValueError("--model must be a full checkpoint. Supply a separate LoRA with --adapter")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16 if lora else torch.float32,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)
    model.requires_grad_(train and not lora)
    if lora:
        from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict

        if args.adapter:
            from safetensors.torch import load_file

            saved = load_file(str(args.adapter / "adapter_model.safetensors"))
            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=train, local_files_only=True)
            actual = get_peft_model_state_dict(model, save_embedding_layers=False)
            if (
                not saved
                or actual.keys() != saved.keys()
                or any(not torch.equal(v.cpu(), saved[k]) for k, v in actual.items())
            ):
                raise ValueError("Qwen LoRA weights do not match the adapter")
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=args.lora_rank,
                    lora_alpha=2 * args.lora_rank,
                    target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
                ),
            )
        if any(
            p.requires_grad
            and (
                not name.endswith((".lora_A.default.weight", ".lora_B.default.weight"))
                or ".language_model.layers." not in name
                or ".self_attn." not in name
            )
            for name, p in model.named_parameters()
        ):
            raise ValueError("Expected only Qwen attention LoRA parameters")
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.requires_grad_(False)
    return model.train(train)


def save_model(out, model, processor, lora):
    import torch

    if lora:
        model.save_pretrained(out / "adapter", safe_serialization=True, save_embedding_layers=False)
    else:
        # Converting the model itself preserves embedding/output parameter sharing.
        model.to(device="cpu", dtype=torch.bfloat16)
        model.save_pretrained(out / "model", safe_serialization=True, max_shard_size="4GB")
        processor.save_pretrained(out / "model")


def run_worker(args, run):
    import torch
    from transformers import AutoProcessor
    from examples.embodied.hier_distill.get_distill_batch import Decisions, collate_decisions

    train = args.mode != "frozen"
    lora = bool(args.adapter or args.lora_rank)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU to the Sys2 worker using CUDA_VISIBLE_DEVICES")

    def load(path):
        return Decisions(path, history_observations=args.history_observations)

    if run is None:
        out = args.output_dir / "sys2"
        out.mkdir(parents=True, exist_ok=False)
        weight = 1.0
        batches = stage1_batches(args.index, args.split, load, args.batch_size, args.seed, args.limit)
    else:
        out, weight = run.out, run.weight
        batches = paired_batches(run.entries, load)
    (out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    processor = AutoProcessor.from_pretrained(
        str(args.processor or args.model), max_pixels=args.max_pixels, local_files_only=True
    )
    processor.chat_template = processor.tokenizer.chat_template = TEMPLATE.read_text()
    model = load_model(args, device)
    params = [p for p in model.parameters() if p.requires_grad]
    if train:
        if not params or any(p.dtype != torch.float32 for p in params):
            raise ValueError("Expected FP32 trainable parameters")
        opt = (
            StagedAdamW(params, args.lr) if args.offload_moments else torch.optim.AdamW(params, lr=args.lr, fused=True)
        )

    def prepare(sample):
        return collate_decisions([sample], processor)

    with (out / "train.jsonl").open("x") if run is None else nullcontext() as log:
        for step, (episode, pairs) in enumerate(batches, 1):
            model.zero_grad(set_to_none=True)
            loss, tokens = turn_loss(model, pairs, prepare, device, weight, train)
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite Sys2 loss")
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item() if train else 0.0
            extra = dict(sys2_rows=len(pairs), sys2_tokens=tokens)
            if run is not None:
                run.barrier(step, episode, loss, grad, extra)
            if train:
                opt.step()
                if run is not None:
                    # Confirm the update (including staged copies) before acknowledging this episode.
                    torch.cuda.synchronize(device)
            if run is not None:
                run.record(step, episode, loss)
            else:
                print(json.dumps(dict(step=step, sys2_loss=loss, grad_norm=grad, **extra)), file=log, flush=True)
    if train:
        del opt
        model.zero_grad(set_to_none=True)
        save_model(out, model, processor, lora)
        if run is None:
            (out / "complete.json").write_text(json.dumps(dict(updates=step)))


def main():
    from examples.embodied.hier_distill.native.sync import EpisodeRun, add_run_args

    parser = argparse.ArgumentParser(description=__doc__, epilog="In standalone mode --limit counts optimizer steps.")
    add_run_args(parser)
    parser.add_argument("--model", required=True, type=Path, help="Qwen2.5-VL full HF checkpoint")
    parser.add_argument("--processor", type=Path, help="Optional original processor directory")
    tune = parser.add_mutually_exclusive_group()
    tune.add_argument("--adapter", type=Path, help="Continue an existing Qwen attention LoRA")
    tune.add_argument("--lora-rank", type=int, help="Initialize an attention LoRA. Omit both flags for full SFT")
    parser.add_argument("--index", type=Path, help="Standalone Stage 1 decisions index")
    parser.add_argument("--split", type=Path, help="Optional JSON train/val lists of zero-based index positions")
    parser.add_argument("--batch-size", type=int, default=8, help="Standalone decisions per optimizer step")
    parser.add_argument("--lr", type=float, help="Default 2e-6 standalone, 1e-6 joint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pixels", type=int, default=50176)
    parser.add_argument("--history-observations", type=int, default=4)
    parser.add_argument(
        "--offload-moments",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep AdamW moments on CPU. Enabled by default for full joint training",
    )
    args = parser.parse_args()
    standalone = args.mode == "standalone"
    if standalone:
        if not args.index or args.plan:
            parser.error("Standalone Sys2 needs --index instead of --plan")
    elif not args.plan or args.index or args.split:
        parser.error("Paired Sys2 needs --plan without --index or --split")
    if args.lora_rank is not None and (args.lora_rank < 1 or args.mode == "frozen"):
        parser.error("Use a positive --lora-rank only when training")
    if args.lr is None:
        args.lr = 2e-6 if standalone else 1e-6
    if args.offload_moments is None:
        args.offload_moments = args.mode == "joint" and not (args.adapter or args.lora_rank)
    if (
        args.limit < 0
        or args.batch_size < 1
        or args.history_observations < 2
        or args.max_pixels < 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        parser.error("Invalid training settings")
    with nullcontext() if standalone else EpisodeRun(args, "sys2") as run:
        run_worker(args, run)


if __name__ == "__main__":
    main()

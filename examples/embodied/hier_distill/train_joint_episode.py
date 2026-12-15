# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Single-GPU, episode-weighted Qwen2.5-VL + LoongForge pi05 distillation."""

import argparse
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from examples.embodied.hier_distill.get_distill_batch import Decisions, collate_decisions
from loongforge.embodied.data.datasets.robodojo_replay import HORIZON, JOINT_DIM, RoboDojoReplayDataset


@dataclass(frozen=True)
class Episode:
    episode_id: str
    decisions: Decisions
    action_indices: tuple[int, ...]


class JointEpisodes(Dataset):
    def __init__(self, manifest_path, split="train"):
        self.replay = RoboDojoReplayDataset(manifest_path, split)
        indices = defaultdict(list)
        for i, (shard, _) in enumerate(self.replay.rows):
            indices[shard].append(i)
        self.episodes = []
        self.skipped = []
        seen = set()
        manifest = json.loads(manifest_path.read_text())
        for entry in manifest["episodes"]:
            if entry["split"] != split:
                continue
            episode_id = entry["episode"]
            if episode_id in seen:
                raise ValueError(f"Duplicate episode ID: {episode_id}")
            seen.add(episode_id)
            shard = (manifest_path.parent / entry["path"]).resolve()
            decisions = Decisions(shard.parents[1] / "fast_rua/decisions.jsonl")
            if not len(decisions) or not indices[shard]:
                self.skipped.append(episode_id)
                continue
            self.episodes.append(Episode(episode_id, decisions, tuple(indices[shard])))
        if not self.episodes:
            raise ValueError(f"No episodes with both Sys2 and Sys1 supervision in {split}")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        return self.episodes[index]


class JointEpisodeTrainer:
    def __init__(self, dataset, sys2, sys1, prepare_decision, prepare_actions, optimizer,
                 sys2_weight, sys1_weight, sys1_microbatch, device):
        self.dataset = dataset
        self.sys2, self.sys1 = sys2, sys1
        self.prepare_decision, self.prepare_actions = prepare_decision, prepare_actions
        self.optimizer = optimizer
        self.sys2_weight, self.sys1_weight = sys2_weight, sys1_weight
        self.sys1_microbatch, self.device = sys1_microbatch, device

    def get_batch(self, index):
        """One episode; separate decision and action sample references."""
        return self.dataset[index]

    def train_episode(self, episode):
        # Prepare on CPU to obtain the exact episode denominator before backward.
        # Never concatenate decision contexts or send all images to GPU at once.
        decisions = []
        for i in range(len(episode.decisions)):
            batch = self.prepare_decision(episode.decisions[i])
            labels = batch.pop("labels")[0]
            positions = (labels[1:] != -100).nonzero(as_tuple=True)[0]
            if not positions.numel():
                raise ValueError(f"No effective Sys2 labels in {episode.episode_id} decision {i}")
            decisions.append((batch, positions, labels[positions + 1]))
        n_tokens = sum(target.numel() for _, _, target in decisions)
        n_actions = len(episode.action_indices) * HORIZON * JOINT_DIM
        self.optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(2, device=self.device)
        for batch, positions, target in decisions:
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.sys2(**batch, logits_to_keep=positions.to(self.device), use_cache=False).logits
                ce_sum = F.cross_entropy(logits[0].float(), target.to(self.device), reduction="sum")
            (ce_sum * (self.sys2_weight / n_tokens)).backward()
            sums[0] += ce_sum.detach()
            del batch, logits, ce_sum

        for start in range(0, len(episode.action_indices), self.sys1_microbatch):
            indices = episode.action_indices[start:start + self.sys1_microbatch]
            batch = self.prepare_actions([self.dataset.replay[i] for i in indices]).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                mean, _ = self.sys1(batch)
                # Native pi05 mean covers only the physical action dimensions.
                action_sum = mean.float() * (len(indices) * HORIZON * JOINT_DIM)
            (action_sum * (self.sys1_weight / n_actions)).backward()
            sums[1] += action_sum.detach()
            del batch, mean, action_sum

        sys2_loss, sys1_loss = (sums / sums.new_tensor([n_tokens, n_actions])).tolist()
        total = self.sys2_weight * sys2_loss + self.sys1_weight * sys1_loss
        if not math.isfinite(total):
            raise FloatingPointError(f"Non-finite loss in {episode.episode_id}")
        # Clip each branch separately; don't let one branch rescale the other's gradients.
        norms = [torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True).item()
                 for group in self.optimizer.param_groups]
        self.optimizer.step()
        return dict(episode=episode.episode_id, sys2_rows=len(decisions), sys2_tokens=n_tokens,
                    sys1_rows=len(episode.action_indices), sys1_action_elements=n_actions,
                    sys2_loss=sys2_loss, sys1_loss=sys1_loss, episode_loss=total, grad_norm=norms)


def build_trainer(args, dataset):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    from loongforge.embodied.data.datasets.pi05.transforms.data_configuration_pi05 import Pi05DataConfig
    from loongforge.embodied.data.datasets.pi05.transforms.pi05_collator import Pi05Preprocessor
    from loongforge.embodied.data.datasets.pi05.transforms.pi05_transform import build_pi05_transforms
    from loongforge.embodied.data.datasets.transforms.base import ComposedTransform
    from loongforge.embodied.data.datasets.transforms.registry import TransformBuilderContext
    from loongforge.embodied.model.pi05.model_configuration_pi05 import Pi05ModelConfig
    from loongforge.embodied.model.pi05.modeling_pi05 import PI05Policy

    device = torch.device("cuda:0")
    repo = Path(__file__).resolve().parents[3]
    template = (repo / "loongforge/data/chat_templates/qwen3_vl_hf_training.jinja").read_text()
    processor = AutoProcessor.from_pretrained(str(args.sys2_model), max_pixels=args.sys2_max_pixels)
    processor.chat_template = template
    processor.tokenizer.chat_template = template
    sys2 = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.sys2_model), dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    sys2 = get_peft_model(sys2, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_rank, lora_alpha=2 * args.lora_rank,
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    ))
    sys2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    sys2.train()
    print("Loaded Sys2 Qwen2.5-VL + LoRA", flush=True)

    cfg = Pi05ModelConfig(action_horizon=HORIZON, action_dim=JOINT_DIM, state_dim=JOINT_DIM,
                          max_action_dim=32, train_expert_only=True, compile_model=False)
    data = Pi05DataConfig(num_images=3)
    tf_args = SimpleNamespace(tokenizer_path=str(args.sys1_tokenizer))
    transform = ComposedTransform(build_pi05_transforms(
        TransformBuilderContext(cfg, data, tf_args, dataset.replay, dataset.replay.meta.stats),
    ))
    collate_actions = Pi05Preprocessor.from_config(cfg, data, tf_args)
    sys1 = PI05Policy(cfg)
    sys1.model.load_pretrained(str(args.sys1_checkpoint))
    sys1.to(device).train()
    print("Loaded Sys1 LoongForge pi05 action expert", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in sys2.parameters() if p.requires_grad], "lr": args.sys2_lr},
        {"params": [p for p in sys1.parameters() if p.requires_grad], "lr": args.sys1_lr},
    ], fused=True)
    return JointEpisodeTrainer(
        dataset, sys2, sys1, lambda sample: collate_decisions([sample], processor),
        lambda rows: collate_actions([transform(row) for row in rows]), optimizer,
        args.sys2_weight, args.sys1_weight, args.sys1_microbatch, device,
    )


def save_weights(output, trainer, args, step):
    """Export trained parameters only. This is not an optimizer-resume checkpoint."""
    from safetensors.torch import save_file

    directory = output / f"step-{step:06d}"
    directory.mkdir()
    trainer.sys2.save_pretrained(directory / "sys2_adapter")
    # PI05Policy has tied frozen tensors; save only trainable parameters.
    save_file({name: p.detach().cpu().contiguous() for name, p in trainer.sys1.named_parameters()
               if p.requires_grad}, directory / "sys1_trainable.safetensors")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["step"] = step
    settings["stats"] = json.loads(args.manifest.read_text())["stats"]
    (directory / "recipe.json").write_text(json.dumps(settings, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "sys2-model", "sys1-checkpoint", "sys1-tokenizer", "output-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--episode", help="Restrict to a named training episode for debugging")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sys2-weight", type=float, default=0.5)
    parser.add_argument("--sys1-weight", type=float, default=0.5)
    parser.add_argument("--sys2-lr", type=float, default=2e-5)
    parser.add_argument("--sys1-lr", type=float, default=2.5e-5)
    parser.add_argument("--sys1-microbatch", type=int, default=2)
    parser.add_argument("--sys2-max-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=0, help="Periodic weight export; 0 disables periodic saves")
    parser.add_argument("--no-save", action="store_true", help="Do not export weights, including at end")
    parser.add_argument("--verify-update", action="store_true", help="Check both models change on the first step")
    args = parser.parse_args()
    positive = (args.epochs, args.sys1_microbatch, args.sys2_max_pixels, args.lora_rank,
                args.sys2_weight, args.sys1_weight, args.sys2_lr, args.sys1_lr)
    if (not all(math.isfinite(v) and v > 0 for v in positive)
            or (args.max_steps is not None and args.max_steps < 1) or args.save_every < 0):
        parser.error("epochs, batch size, pixel limit, LoRA rank, weights, LRs and max steps must be positive")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available():
        parser.error("Use one CUDA training process; distributed training is not supported")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dataset = JointEpisodes(args.manifest)
    order = [i for i, episode in enumerate(dataset.episodes) if args.episode in (None, episode.episode_id)]
    if not order:
        parser.error(f"Not a paired training episode: {args.episode}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Paired training episodes: {len(order)}; skipped missing supervision: {dataset.skipped}", flush=True)
    trainer = build_trainer(args, dataset)
    probes = []
    if args.verify_update:
        probes = [next(p for name, p in model.named_parameters() if name.endswith(suffix))
                  for model, suffix in ((trainer.sys2, "lora_B.default.weight"),
                                        (trainer.sys1, "action_out_proj.weight"))]
    before = [p.detach().clone() for p in probes]
    step = last_save = 0
    with (args.output_dir / "metrics.jsonl").open("x") as log:
        for _ in range(args.epochs):
            rng.shuffle(order)
            for index in order:
                metrics = trainer.train_episode(trainer.get_batch(index))
                step += 1
                if step == 1 and args.verify_update:
                    changed = [not torch.equal(p, old) for p, old in zip(probes, before)]
                    if not all(changed):
                        raise RuntimeError(f"Expected both models to update (Sys2, Sys1): {changed}")
                    metrics.update(sys2_updated=True, sys1_updated=True)
                record = json.dumps(dict(step=step, **metrics), allow_nan=False)
                print(record, flush=True)
                log.write(record + "\n")
                log.flush()
                if not args.no_save and args.save_every and step % args.save_every == 0:
                    save_weights(args.output_dir, trainer, args, step)
                    last_save = step
                if args.max_steps is not None and step >= args.max_steps:
                    break
            if args.max_steps is not None and step >= args.max_steps:
                break
    if not args.no_save and step != last_save:
        save_weights(args.output_dir, trainer, args, step)


if __name__ == "__main__":
    main()

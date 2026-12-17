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
from examples.embodied.hier_distill.preference import paired_samples, preference_loss, read_preferences
from examples.embodied.hier_distill.source_loss import DEFAULT_MIX, SOURCES, add_sources
from examples.embodied.hier_distill.turn_loss import TurnPlan, build_plan, read_credits
from loongforge.embodied.data.datasets.robodojo_replay import HORIZON, JOINT_DIM, RoboDojoReplayDataset


@dataclass(frozen=True)
class Episode:
    episode_id: str
    decisions: Decisions
    action_indices: tuple[int, ...]
    plan: TurnPlan | None = None


class JointEpisodes(Dataset):
    def __init__(self, manifest_path, split="train", reduction="episode", credits_path=None, mix=DEFAULT_MIX,
                 history_observations=None):
        if reduction not in ("episode", "turn", "source") or (credits_path is not None and reduction == "episode"):
            raise ValueError("Turn weights require turn or source reduction")
        credits = read_credits(credits_path)
        used = set()
        self.replay = RoboDojoReplayDataset(manifest_path, split)
        indices = defaultdict(list)
        for i, (shard, _) in enumerate(self.replay.rows):
            indices[shard].append(i)
        self.episodes = []
        self.skipped = []
        seen = set()
        manifest = json.loads(manifest_path.read_text())
        if reduction == "source" and manifest.get("source_format") != "joint14-recovery-v1":
            raise ValueError("Use a manifest built with --with-recovery")
        for entry in manifest["episodes"]:
            if entry["split"] != split:
                continue
            episode_id = entry["episode"]
            if episode_id in seen:
                raise ValueError(f"Duplicate episode ID: {episode_id}")
            seen.add(episode_id)
            shard = (manifest_path.parent / entry["path"]).resolve()
            decisions = Decisions(shard.parents[1] / "fast_rua/decisions.jsonl", history_observations)
            if not decisions.supervised_indices() or not indices[shard]:
                self.skipped.append(episode_id)
                continue
            action_indices = tuple(indices[shard])
            plan = None
            if reduction in ("turn", "source"):
                for row in decisions.rows:
                    if row["id"] in used:
                        raise ValueError(f"Duplicate decision {row['id']}")
                    used.add(row["id"])
                plan = build_plan(decisions.rows, self.replay.rows, action_indices, shard, credits)
                if reduction == "source":
                    plan = add_sources(plan, self.replay.rows, action_indices, shard, mix)
            self.episodes.append(Episode(episode_id, decisions, action_indices, plan))
        if credits.keys() - used:
            raise ValueError(f"Unknown or non-training decisions: {sorted(credits.keys() - used)[:5]}")
        if not self.episodes:
            raise ValueError(f"No episodes with both Sys2 and Sys1 supervision in {split}")

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        return self.episodes[index]


class JointEpisodeTrainer:
    def __init__(self, dataset, sys2, sys1, prepare_decision, prepare_actions, optimizer,
                 sys2_weight, sys1_weight, sys1_microbatch, device, preferences=None, pref_weight=0.1, dpo_beta=0.1):
        self.dataset = dataset
        self.sys2, self.sys1 = sys2, sys1
        self.prepare_decision, self.prepare_actions = prepare_decision, prepare_actions
        self.optimizer = optimizer
        self.sys2_weight, self.sys1_weight = sys2_weight, sys1_weight
        self.sys1_microbatch, self.device = sys1_microbatch, device
        self.preferences = preferences or {}
        self.pref_weight, self.dpo_beta = pref_weight, dpo_beta

    def get_batch(self, index):
        """One episode; separate decision and action sample references."""
        return self.dataset[index]

    def _decision(self, episode, i):
        return self._prepare(episode, i, episode.decisions[i])

    def _prepare(self, episode, i, sample):
        batch = self.prepare_decision(sample)
        labels = batch.pop("labels")[0]
        positions = (labels[1:] != -100).nonzero(as_tuple=True)[0]
        if not positions.numel():
            raise ValueError(f"No effective Sys2 labels in {episode.episode_id} decision {i}")
        return batch, positions, labels[positions + 1]

    def train_episode(self, episode):
        plan = episode.plan
        if plan is None:
            # Preserve the original token and element means.
            rows = episode.decisions
            active = rows.supervised_indices() if isinstance(rows, Decisions) else range(len(rows))
            prepared = [self._decision(episode, i) for i in active]
            denominator = sum(target.numel() for _, _, target in prepared)
            decisions = ((item, 1.0 / denominator) for item in prepared)
            groups = ((episode.action_indices, 1.0),)
        else:
            # Stream histories one at a time. No need to materialize all previous frames on CPU.
            decisions = ((self._decision(episode, i), w) for i, w in enumerate(plan.decisions) if w)
            groups = plan.actions

        self.optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(2, device=self.device)
        n_tokens = n_decisions = n_rows = 0
        for (batch, positions, target), w in decisions:
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.sys2(**batch, logits_to_keep=positions.to(self.device), use_cache=False).logits
                ce_sum = F.cross_entropy(logits[0].float(), target.to(self.device), reduction="sum")
            scale = w / target.numel() if plan is not None else w
            (ce_sum * (self.sys2_weight * scale)).backward()
            sums[0] += ce_sum.detach() * scale
            n_tokens += target.numel()
            n_decisions += 1
            del batch, logits, ce_sum

        pairs = self.preferences.get(episode.episode_id, ()) if self.pref_weight else ()
        pref = sums.new_zeros(())
        for i, rejected in pairs:
            samples = paired_samples(episode.decisions[i], rejected)
            prepared_pair = tuple(self._prepare(episode, i, sample) for sample in samples)
            loss = preference_loss(self.sys2, prepared_pair, self.device, self.dpo_beta)
            (loss * (self.sys2_weight * self.pref_weight / len(pairs))).backward()
            pref += loss.detach() / len(pairs)
            del samples, prepared_pair, loss

        sourced = bool(plan and plan.kinds)
        source_sums = torch.zeros(3, device=self.device)
        masses, counts = [0.0] * 3, [0] * 3
        for g, (group, weight) in enumerate(groups):
            if sourced:
                source = SOURCES.index(plan.kinds[g])
                masses[source] += weight
                counts[source] += len(group)
            # PI05Policy returns a scalar mean over full [batch, 10, 14] labels.
            # Keep each microbatch in one turn, and account for its actual cardinality.
            for start in range(0, len(group), self.sys1_microbatch):
                indices = group[start:start + self.sys1_microbatch]
                batch = self.prepare_actions([self.dataset.replay[i] for i in indices]).to(self.device)
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    mean, _ = self.sys1(batch)
                scale = weight * len(indices) / len(group)
                (mean.float() * (self.sys1_weight * scale)).backward()
                sums[1] += mean.detach().float() * scale
                if sourced:
                    source_sums[source] += mean.detach().float() * scale
                n_rows += len(indices)
                del batch, mean

        sys2_ce, sys1_loss = sums.tolist()
        pref_value = pref.item() if pairs else 0.0
        sys2_loss = sys2_ce + self.pref_weight * pref_value
        total = self.sys2_weight * sys2_loss + self.sys1_weight * sys1_loss
        if not math.isfinite(total):
            raise FloatingPointError(f"Non-finite loss in {episode.episode_id}")
        # Clip each branch separately; don't let one branch rescale the other's gradients.
        norms = [torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True).item()
                 for group in self.optimizer.param_groups]
        self.optimizer.step()
        stats = dict(sys2_ce=sys2_ce, preference_pairs=len(pairs), preference_loss=pref_value if pairs else None)
        if sourced:
            for name, count, mass, value in zip(SOURCES, counts, masses, source_sums.tolist()):
                stats[name + "_rows"] = count
                stats[name + "_weight"] = mass
                stats[name + "_loss"] = value / mass if mass else None
        reduction = "source" if sourced else ("turn" if plan else "episode")
        return dict(episode=episode.episode_id, reduction=reduction, **stats,
                    sys2_rows=n_decisions, sys2_tokens=n_tokens,
                    sys1_rows=n_rows, sys1_action_elements=n_rows * HORIZON * JOINT_DIM,
                    sys1_turns=len(groups) if plan else None,
                    sys2_loss=sys2_loss, sys1_loss=sys1_loss, episode_loss=total, grad_norm=norms)


def build_trainer(args, dataset):
    preferences = read_preferences(getattr(args, "preferences", None), dataset.episodes)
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
        preferences, getattr(args, "pref_weight", 0.1), getattr(args, "dpo_beta", 0.1),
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
    parser.add_argument("--loss-reduction", choices=("episode", "turn", "source"), default="episode")
    parser.add_argument("--history-observations", type=int, help="Keep first and most recent user blocks (min 2)")
    parser.add_argument("--sys1-mix", type=float, nargs=3, default=None, metavar=("NORMAL", "RECOVERY", "HANDOFF"))
    parser.add_argument("--turn-weights", type=Path, help="Optional training-only JSON keyed by decision id")
    parser.add_argument("--preferences", type=Path, help="Reviewed same-state training pairs in JSONL")
    parser.add_argument("--pref-weight", type=float, default=0.1)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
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
                args.sys2_weight, args.sys1_weight, args.sys2_lr, args.sys1_lr, args.dpo_beta)
    if (not all(math.isfinite(v) and v > 0 for v in positive)
            or (args.max_steps is not None and args.max_steps < 1) or args.save_every < 0):
        parser.error("epochs, batch size, pixel limit, LoRA rank, weights, DPO beta, LRs and max steps must be positive")
    if not math.isfinite(args.pref_weight) or args.pref_weight < 0:
        parser.error("--pref-weight must be nonnegative and finite")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available():
        parser.error("Use one CUDA training process; distributed training is not supported")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if args.sys1_mix is not None and args.loss_reduction != "source":
        parser.error("--sys1-mix requires --loss-reduction source")
    args.sys1_mix = args.sys1_mix or DEFAULT_MIX
    dataset = JointEpisodes(args.manifest, reduction=args.loss_reduction, credits_path=args.turn_weights,
                            mix=args.sys1_mix, history_observations=args.history_observations)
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
                    # AdamW weight decay alone can change a probe even with zero task gradient.
                    if not all(changed) or not all(norm > 0 for norm in metrics["grad_norm"]):
                        raise RuntimeError(f"Expected both models to receive gradients and update: {metrics}")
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

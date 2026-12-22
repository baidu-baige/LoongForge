# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run paired Stage 3 trials with common initialization, training order and validation noise."""

import argparse
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from examples.embodied.hier_distill.train_joint_episode import (
    BACKWARD_MODES,
    JointEpisodes,
    add_training_arguments,
    build_trainer,
    save_weights,
    training_order,
    validate_training_arguments,
)

ARMS = {"episode": None, "turn": None, "recovery": (0.7, 0.2, 0.0)}


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    random.seed(seed)


@torch.no_grad()
def evaluate(trainer, val):
    """Score all arms with the same per-turn CE, action rows and flow noise."""
    modes = trainer.sys1.training, trainer.sys2.training
    trainer.sys1.eval()
    trainer.sys2.eval()
    try:
        return _evaluate(trainer, val)
    finally:
        trainer.sys1.train(modes[0])
        trainer.sys2.train(modes[1])


def _evaluate(trainer, val):
    dev = trainer.device
    mixed = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    size = trainer.sys1_microbatch
    out = {}
    for ep in val:
        seed_all(700)
        ce = []
        for i in ep.decisions.supervised_indices():
            batch, pos, target = trainer._decision(ep, i)
            with torch.autocast(**mixed):
                logits = trainer.sys2(**{k: v.to(dev) for k, v in batch.items()},
                                       logits_to_keep=pos.to(dev), use_cache=False).logits
                ce.append(F.cross_entropy(logits[0].float(), target.to(dev)).item())
            del logits, batch
        row = {"ce": float(np.mean(ce)), "decisions": len(ce)}
        for kind in sorted(set(ep.plan.kinds)):
            idx = [i for k, (rows, _) in zip(ep.plan.kinds, ep.plan.actions) if k == kind for i in rows]
            vals = []
            for seed in (701, 702, 703, 704):
                seed_all(seed)
                total = 0.
                for start in range(0, len(idx), size):
                    subset = idx[start:start + size]
                    batch = trainer.prepare_actions([val.replay[i] for i in subset]).to(trainer.device)
                    with torch.autocast(**mixed):
                        total += trainer.sys1(batch)[0].float().item() * len(subset)
                vals.append(total / len(idx))
            row[kind] = {"rows": len(idx), "fm": float(np.mean(vals)), "per_seed": vals}
        out[ep.episode_id] = row
    return out


def reset_arm(optimizer, parameters, initial):
    """Restore the fixed-weight starting point and discard AdamW momentum and step counters."""
    optimizer.zero_grad(set_to_none=True)
    optimizer.state.clear()
    with torch.no_grad():
        for p, v in zip(parameters, initial, strict=True):
            p.copy_(v)


def summarize(results):
    """Average within each episode first, then weight eligible episodes equally."""
    means = {"ce": float(np.mean([row["ce"] for row in results.values()]))}
    for kind in ("normal", "recovery", "handoff"):
        values = [row[kind]["fm"] for row in results.values() if kind in row]
        means[kind] = {"episodes": len(values), "fm": float(np.mean(values)) if values else None}
    return means


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(p)
    p.set_defaults(sys1_microbatch=4, sys2_max_pixels=64 * 28 * 28, history_observations=4)
    p.add_argument("--arms", nargs="+", default=["turn", "recovery", "episode"], choices=ARMS)
    p.add_argument("--backward-mode", nargs="+", choices=BACKWARD_MODES, default=["separate"],
                   help="Run one mode or compare both from the same weights for each arm")
    args = p.parse_args()
    validate_training_arguments(p, args)
    modes = args.backward_mode
    if len(modes) != len(set(modes)) or len(args.arms) != len(set(args.arms)):
        p.error("Specify each arm and backward mode at most once")
    if not 0 <= args.seed < 2**32:
        p.error("Use a 32-bit unsigned seed")
    if args.sys1_mix is not None and "recovery" not in args.arms:
        p.error("--sys1-mix requires the recovery arm")
    recovery_mix = tuple(args.sys1_mix or ARMS["recovery"])
    args.backward_mode = modes[0]
    root = args.output_dir
    val = JointEpisodes(args.manifest, split="val", reduction="source", history_observations=args.history_observations)
    seed_all(args.seed)
    # Check the recovery weights before any GPU work or partial comparison output.
    if "recovery" in args.arms:
        train = JointEpisodes(args.manifest, reduction="source", mix=recovery_mix,
                              history_observations=args.history_observations)
    else:
        train = JointEpisodes(args.manifest, reduction="turn", history_observations=args.history_observations)
    root.mkdir(parents=True)
    trainer = build_trainer(args, train)
    ordered_ids = [ep.episode_id for ep in train]
    del train
    params = [p for group in trainer.optimizer.param_groups for p in group["params"]]
    initial = [p.detach().cpu().clone() for p in params]
    probes = [next(p for name, p in m.named_parameters() if name.endswith(s))
              for m, s in ((trainer.sys2, "lora_B.default.weight"), (trainer.sys1, "action_out_proj.weight"))]
    before = [p.detach().clone() for p in probes]

    def record(tag, values):
        if "val" in values:
            values["episode_mean"] = summarize(values["val"])
        line = json.dumps({"tag": tag, **values}, allow_nan=False)
        print(line, flush=True)
        with (root / "results.jsonl").open("a") as f:
            print(line, file=f)

    record("init", {"val": evaluate(trainer, val)})
    for arm in args.arms:
        args.sys1_mix = recovery_mix if arm == "recovery" else None
        args.loss_reduction = "source" if arm == "recovery" else arm
        dataset = JointEpisodes(args.manifest, reduction=args.loss_reduction, mix=args.sys1_mix,
                                history_observations=args.history_observations)
        if [ep.episode_id for ep in dataset] != ordered_ids:
            raise RuntimeError("Training episode order differs between arms")
        trainer.dataset = dataset
        for mode in modes:
            args.backward_mode = trainer.backward_mode = mode
            args.output_dir = root / mode / arm if len(modes) > 1 else root / arm
            args.output_dir.mkdir(parents=True)
            reset_arm(trainer.optimizer, params, initial)
            for step, key in enumerate(training_order(range(len(dataset)), args), 1):
                seed_all(args.seed + step)
                metrics = trainer.train_episode(trainer.get_batch(key))
                if step == 1:
                    updated = [not torch.equal(p, v) for p, v in zip(probes, before)]
                    if not all(updated) or min(metrics["grad_norm"]) <= 0:
                        raise RuntimeError("Missing branch gradient or unchanged parameter")
                    metrics.update(sys2_updated=True, sys1_updated=True)
                record(arm, {"step": step, **metrics})
            save_weights(args.output_dir, trainer, args, step)
            record(arm, {"backward_mode": mode, "val": evaluate(trainer, val)})


if __name__ == "__main__":
    main()

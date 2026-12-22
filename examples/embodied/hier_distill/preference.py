# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""One reviewed counterfactual tool call per training decision, with a frozen LoRA base."""

import hashlib
import json
import math
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def state_sha256(row, root):
    """Bind labels to the exported prompt, history, tools and exact image files."""
    hashes = [hashlib.sha256((root / name).read_bytes()).hexdigest() for name in row["images"]]
    text = json.dumps([row["tools"], row["messages"][:-1], hashes], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def read_preferences(path, episodes):
    if path is None:
        return {}
    index = {}
    for ep in episodes:
        for i, row in enumerate(ep.decisions.rows):
            if row["id"] in index:
                raise ValueError(f"Ambiguous decision {row['id']}")
            index[row["id"]] = ep, i, row

    pairs = defaultdict(list)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if set(item) != {"id", "state_sha256", "chosen", "rejected"}:
            raise ValueError("Expected id, state_sha256, chosen and rejected")
        key = item["id"]
        if key not in index:
            raise ValueError(f"Duplicate or non-training preference: {key}")
        ep, i, row = index.pop(key)
        if item["state_sha256"] != state_sha256(row, ep.decisions.root):
            raise ValueError(f"Preference state mismatch: {key}")
        if row.get("meta", {}).get("skip_sys2") or (ep.plan and not ep.plan.decisions[i]):
            raise ValueError(f"Preference for masked Sys2 decision: {key}")
        last = row["messages"][-1]
        call, = last["tool_calls"]
        good, bad = item["chosen"], item["rejected"]
        if last.get("content") or good != call["function"] or good == bad:
            raise ValueError(f"Expected chosen to match the recorded tool-only target and differ from rejected: {key}")
        if (not isinstance(bad, dict) or set(bad) != {"name", "arguments"}
                or bad["name"] not in [t["function"]["name"] for t in row["tools"]]
                or not isinstance(bad["arguments"], dict)):
            raise ValueError(f"Expected one alternative tool call for {key}")
        json.dumps(bad, allow_nan=False)
        pairs[ep.episode_id].append((i, bad))
    if not pairs:
        raise ValueError("Empty preference file")
    return dict(pairs)


def paired_samples(sample, rejected):
    """Retain the original tool call id and identical context for both completions."""
    row, images = sample
    last = row["messages"][-1]
    call, = last["tool_calls"]
    other = dict(last, tool_calls=[dict(call, function=rejected)])
    return sample, (dict(row, messages=[*row["messages"][:-1], other]), images)


def dpo_loss(policy_gap, reference_gap, beta):
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    return -F.logsigmoid(beta * (policy_gap - reference_gap.detach()))


def response_ce(model, item, device, *, checkpointed=False):
    """Sum cross-entropy over one final response, including EOS."""
    def forward(inputs, positions, target):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**inputs, logits_to_keep=positions, use_cache=False).logits
            return F.cross_entropy(logits[0].float(), target, reduction="sum")

    batch, positions, target = item
    args = ({k: v.to(device) for k, v in batch.items()}, positions.to(device), target.to(device))
    if checkpointed:
        return checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=True)
    return forward(*args)


def preference_loss(model, prepared, device, beta, *, checkpointed=False):
    """Only recompute policy activations. The reference never requires grad."""
    def logp(item):
        return -response_ce(model, item, device, checkpointed=checkpointed and torch.is_grad_enabled())

    chosen, rejected = prepared
    if torch.equal(chosen[2], rejected[2]):
        raise ValueError("Preference targets tokenize identically")
    training = model.training
    try:
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            reference = logp(chosen) - logp(rejected)
    finally:
        model.train(training)
    return dpo_loss(logp(chosen) - logp(rejected), reference, beta)

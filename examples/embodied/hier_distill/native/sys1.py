# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Train or score RoboDojo's native OpenPI action projection on executed commands."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

DEFAULT_CONFIG = "pi05_base_aloha_full_sim_arx-x5_seed_0"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
IMAGE_KEYS = ("head_image", "left_wrist_image", "right_wrist_image")
SOURCES = ("normal", "recovery")
HORIZON, CHUNK, JOINTS = 50, 10, 14


def load_policy(checkpoint, config=DEFAULT_CONFIG, action_head=None):
    """Restore the native policy together with the checkpoint's normalization assets."""
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    root = Path(checkpoint).resolve(strict=True)
    if not (root / "params").is_dir() or not (root / "assets").is_dir():
        raise ValueError(f"Expected RoboDojo params/ and assets/ in {root}")
    policy = create_trained_policy(get_config(config), str(root))
    if action_head is not None:
        apply_action_head(policy, action_head)
    return policy


def read_head(path, original):
    """Accept the Stage 2 kernel/bias format and reject changes in unused channels."""
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        values = tuple(archive[k].astype(np.float32) for k in ("kernel", "bias"))
    for arr, ref in zip(values, original, strict=True):
        if arr.shape != ref.shape or not np.isfinite(arr).all():
            raise ValueError(f"Invalid action projection in {path}")
        if not np.array_equal(arr[..., JOINTS:], ref[..., JOINTS:]):
            raise ValueError(f"Frozen output channels do not match the base checkpoint in {path}")
    return values


def apply_action_head(policy, path):
    """Install an exported head, rebuilding the JIT closure that captures model state."""
    import jax.numpy as jnp
    import numpy as np
    from openpi.shared import nnx_utils

    proj = policy._model.action_out_proj
    original = tuple(np.asarray(p.value, dtype=np.float32) for p in (proj.kernel, proj.bias))
    kernel, bias = read_head(path, original)
    proj.kernel.value = jnp.asarray(kernel, dtype=proj.kernel.value.dtype)
    proj.bias.value = jnp.asarray(bias, dtype=proj.bias.value.dtype)
    policy._sample_actions = nnx_utils.module_jit(policy._model.sample_actions)


def stage2_batches(entries, batch_size):
    """Batch ordinary windows across episodes, independently of Stage 3's episode order."""
    rows = [(e["episode"], row) for e in entries for row in e["normal"]]
    if not rows:
        raise ValueError("Stage 2 needs at least one normal action window")
    if any("stage2_order" in r for _, r in rows):
        order = [r.get("stage2_order") for _, r in rows]
        if None in order or len(set(order)) != len(rows):
            raise ValueError("Missing or repeated stage2_order")
        rows.sort(key=lambda x: x[1]["stage2_order"])
    for i in range(0, len(rows), batch_size):
        ids, batch = zip(*rows[i : i + batch_size])
        yield dict(episode=ids, normal=batch, recovery=[])


def load_episode(entry, policy, encode_obs):
    """Use only the first observation of each window and never pad from a later call."""
    import numpy as np

    groups = defaultdict(list)
    for src, name in enumerate(SOURCES):
        for row in entry[name]:
            groups[row["path"]].append((src, row))
    samples = []
    for path, rows in groups.items():
        with np.load(path, allow_pickle=False) as data:
            actions, states = data["actions"], data["state"]
            executed, prompts, anchors = data["executed"], data["prompt"], data.get("anchor")
            if actions.shape[1:] != (CHUNK, JOINTS) or states.shape != (len(actions), JOINTS):
                raise ValueError(f"Expected 10-step joint14 replay in {path}")
            # Read each compressed camera column once and retain only selected starting frames.
            indices = [row["k"] for _, row in rows]
            images = [data[name][indices] for name in IMAGE_KEYS]
            for idx, (src, row) in enumerate(rows):
                k, n = row["k"], row["n"]
                chunks = math.ceil(n / CHUNK)
                if not (0 < n <= HORIZON and (src or n == HORIZON) and 0 <= k <= len(actions) - chunks):
                    raise ValueError(f"Invalid {SOURCES[src]} window in {path} at {k}")
                sl = slice(k, k + chunks)
                if row.get("chunks", chunks) != chunks or list(prompts[sl]) != [row["prompt"]] * chunks:
                    raise ValueError(f"Window length or instruction mismatch in {path} at {k}")
                if list(executed[sl]) != [min(CHUNK, n - i) for i in range(0, n, CHUNK)]:
                    raise ValueError(f"Window includes unexecuted or truncated commands in {path} at {k}")
                if anchors is not None and list(anchors[sl]) != list(range(row["start"], row["start"] + n, CHUNK)):
                    raise ValueError(f"Non-contiguous control steps in {path} at {k}")
                y = actions[sl].reshape(-1, JOINTS)[:n]
                if n < HORIZON:
                    y = np.pad(y, ((0, HORIZON - n), (0, 0)), mode="edge")
                views = {name: im[idx] for name, im in zip(CAMERAS, images)}
                obs = encode_obs(dict(images=views, instruction=row["prompt"], state=states[k].copy()), "joint", None)
                inputs = policy._input_transform(dict(obs, actions=y.copy()))
                restored = policy._output_transform(
                    dict(actions=inputs["actions"].copy(), state=inputs["state"].copy())
                )["actions"]
                if inputs["actions"].shape != (HORIZON, 32) or restored.shape != y.shape:
                    raise ValueError("Expected OpenPI 50 x 32 targets and 50 x 14 restored commands")
                if not np.allclose(restored, y, rtol=0, atol=5e-5) or not np.isfinite(y).all():
                    raise ValueError(f"Action normalization did not round-trip in {path} at {k}")
                samples.append((src, n, inputs))
    return samples


def weights(counts, mix):
    """Each non-empty source gets its relative mass, shared equally across its windows."""
    if len(mix) != 2 or any(not math.isfinite(w) or w < 0 for w in mix):
        raise ValueError("Expected two finite, nonnegative source weights")
    total = sum(w for w, count in zip(mix, counts) if count)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("No positively weighted action source in this episode")
    return [w / total / count if count else 0.0 for w, count in zip(mix, counts)]


def masks(rows, coefficients, batch_size):
    """Normalize by each window's executed length, with zero mass for padded batch rows."""
    import numpy as np

    mask = np.zeros((batch_size, HORIZON), dtype=np.float32)
    scales = np.zeros(batch_size, dtype=np.float32)
    for i, (src, n, _) in enumerate(rows):
        mask[i, :n] = 1.0 / n
        scales[i] = coefficients[src]
    return mask, scales


def train(args, run):
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax import nnx
    from openpi.models.model import Observation
    from XPolicyLab.policy.Pi_05.model import encode_obs

    standalone, frozen = args.mode == "standalone", args.mode == "frozen"
    batch_size = args.batch_size
    seed = args.seed if args.seed is not None else (20261224 if standalone else 20261228)
    policy = load_policy(args.checkpoint, args.config, args.action_head)
    model = policy._model
    graph, base = nnx.split(model)
    proj = model.action_out_proj
    head = tuple(jnp.asarray(p.value, jnp.float32) for p in (proj.kernel, proj.bias))
    if not frozen:
        optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
        opt_state = optimizer.init(head)

    @jax.jit
    def compute(state, head, inputs, key, mask, scales):
        obs = Observation.from_dict(inputs)

        def objective(params):
            net = nnx.merge(graph, state)
            net.action_out_proj.kernel.value = params[0].astype(jnp.bfloat16)
            net.action_out_proj.bias.value = params[1].astype(jnp.bfloat16)
            errors = net.compute_loss(key, obs, inputs["actions"], train=False)
            if errors.shape != (batch_size, HORIZON):
                raise ValueError(f"Expected per-control-step loss, got {errors.shape}")
            windows = jnp.sum(errors * mask, axis=1)
            return run.weight * jnp.sum(windows * scales), windows

        if frozen:
            return objective(head)[1], None
        (_, windows), grads = jax.value_and_grad(objective, has_aux=True)(head)
        return windows, tuple(x.at[..., JOINTS:].set(0) for x in grads)

    @jax.jit
    def update(head, state, grads):
        delta, state = optimizer.update(grads, state, head)
        return optax.apply_updates(head, delta), state

    key = jax.random.key(seed)
    for step, entry in enumerate(run.entries, 1):
        counts = [len(entry[src]) for src in SOURCES]
        coefficients = weights(counts, (1, 0) if standalone else args.sys1_mix)
        samples = load_episode(entry, policy, encode_obs)
        parts = [[], []]
        grads = None
        for i in range(0, len(samples), batch_size):
            rows = samples[i : i + batch_size]
            batch = [inputs for _, _, inputs in rows]
            batch += [batch[-1]] * (batch_size - len(batch))
            inputs = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *batch)
            if standalone:
                subkey = jax.random.key(seed + step)
            else:
                key, subkey = jax.random.split(key)
            windows, delta = compute(base, head, inputs, subkey, *masks(rows, coefficients, batch_size))
            if not frozen:
                grads = delta if grads is None else tuple(x + y for x, y in zip(grads, delta))
            for (src, _, _), loss in zip(rows, np.asarray(windows)):
                parts[src].append(float(loss))
        loss = sum(sum(values) * coeff for values, coeff in zip(parts, coefficients))
        norm = 0.0 if frozen else float(optax.global_norm(grads))
        if not math.isfinite(loss) or not math.isfinite(norm):
            raise FloatingPointError(f"Non-finite Sys1 loss or gradient at step {step}")
        extra = {}
        for src, values in zip(SOURCES, parts):
            extra[src + "_count"] = len(values)
            extra[src + "_loss"] = sum(values) / len(values) if values else None
        run.barrier(step, entry["episode"], loss, norm, extra)
        if not frozen:
            head, opt_state = update(head, opt_state, grads)
        run.record(step, entry["episode"], loss)

    if not frozen:
        kernel, bias = (np.asarray(v.astype(jnp.bfloat16), dtype=np.float32) for v in head)
        if not np.isfinite(kernel).all() or not np.isfinite(bias).all():
            raise FloatingPointError("Non-finite Sys1 projection")
        np.savez(run.out / "native.npz", kernel=kernel, bias=bias)


def main():
    if __package__:
        from .sync import EpisodeRun, add_run_args
    else:
        from sync import EpisodeRun, add_run_args

    parser = argparse.ArgumentParser(description=__doc__)
    add_run_args(parser)
    parser.add_argument("--checkpoint", type=Path, required=True, help="RoboDojo OpenPI checkpoint with assets/")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--action-head", type=Path, help="Optional native.npz from an earlier stage")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8, help="Windows per JAX forward pass")
    parser.add_argument("--sys1-mix", type=float, nargs=2, default=(0.7, 0.2), metavar=("NORMAL", "RECOVERY"))
    parser.add_argument("--seed", type=int, help="Default 20261224 for standalone, 20261228 otherwise")
    args = parser.parse_args()
    if args.batch_size <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected a positive batch size and learning rate")
    run = EpisodeRun(args, "sys1")
    if args.mode == "standalone":
        run.entries = list(stage2_batches(run.entries, args.batch_size))
    with run:
        (run.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
        train(args, run)


if __name__ == "__main__":
    main()

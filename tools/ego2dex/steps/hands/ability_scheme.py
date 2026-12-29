# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ability experiment output routing and physical-solution cache receipts.

Set EGO2ROBOT_ABILITY_SCHEME inside the solver process to opt in. Each
experiment starts from its named seed. v28 and v29 use the existing recovery
policies (v29 follows v28 on rejection). Only continue enables placement
retries. With no scheme the entrypoint uses its original output and policy.
"""

import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np


SCHEMES = ("source", "rigid_track", "palm_out", "palm_in", "v28", "v29", "continue")
FILES = ("solved_scene.xml", "solved_track.npz", "task_tcp_mapping_result.json", "task_tcp_goals.npz")
RECEIPT = "ability_solution_cache.json"
HAND_RECEIPT = "hand_solution_receipt.json"
HAND_FILES = ("solved_scene.xml", "solved_track.npz", "task_tcp_mapping_result.json", "task_tcp_goals.npz")


def scheme_name(hand):
    name = os.environ.get("EGO2ROBOT_ABILITY_SCHEME") if hand == "ability" else None
    if name == "baseline":
        return "source"
    if name and name not in SCHEMES:
        raise ValueError(f"Unknown EGO2ROBOT_ABILITY_SCHEME {name!r}. Choose one of {SCHEMES}")
    return name or None


def scheme_root(output, hand):
    name = scheme_name(hand)
    return Path(output) / "ability_schemes" / name if name else Path(output)


def solver_options(scheme, seed, policy, retries):
    if not scheme:
        return seed, policy, retries
    if (scheme == "v28" and policy == "off") or (scheme == "v29" and policy != "v28-v29"):
        raise ValueError(f"Ability scheme {scheme} conflicts with hand initializer {policy}")
    seed = scheme if scheme in ("rigid_track", "palm_out", "palm_in") else "source"
    recovery = {"v28": "v28", "v29": "v28-v29"}.get(scheme, "off")
    return seed, recovery, retries if scheme == "continue" else 0


def file_hash(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_hash(array):
    array = np.ascontiguousarray(array)
    return [array.dtype.str, array.shape, hashlib.sha256(memoryview(array).cast("B")).hexdigest()]


def fingerprint(
    manifest,
    case,
    scheme,
    seed,
    policy,
    retries,
    arm,
    model,
    rows,
    times,
    points,
    valid,
    seed_path,
    reference_path,
    before,
    initializer_files,
    *,
    hand="ability",
):
    binary = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=binary)
    identity = dict(
        version=1,
        hand=hand,
        scheme=scheme or "legacy",
        manifest=manifest,
        case=case,
        seed=seed,
        recovery=policy,
        retries=retries,
        arm=arm,
        model=array_hash(binary),
        before=before,
        rows=array_hash(rows),
        times=array_hash(times),
        points={s: array_hash(points[s]) for s in ("left", "right")},
        valid={s: array_hash(valid[s]) for s in ("left", "right")},
        inputs=[file_hash(seed_path), file_hash(reference_path)],
        initializer_files={str(p): file_hash(p) if p.is_file() else None for p in initializer_files},
        parameters={
            k: v for k, v in os.environ.items() if k.startswith("EGO2ROBOT_") and k != "EGO2ROBOT_ABILITY_SCHEME"
        },
    )
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def matches(root, key):
    try:
        receipt = json.loads((root / RECEIPT).read_text())
        return (
            isinstance(receipt, dict)
            and receipt.get("fingerprint") == key
            and receipt.get("files") == {f: file_hash(root / f) for f in FILES}
        )
    except (OSError, ValueError):
        return False


def record_solution(root, key):
    if key is not None:
        receipt = dict(fingerprint=key, files={f: file_hash(root / f) for f in FILES})
        temporary = root / (RECEIPT + ".tmp")
        temporary.write_text(json.dumps(receipt, indent=2))
        temporary.replace(root / RECEIPT)


def hand_result_files(hand):
    if hand == "sharpa":
        return ("scene.xml", "trajectory.npz", "task_tcp_mapping_result.json", "task_tcp_goals.npz")
    return HAND_FILES


def matches_hand_solution(root, fingerprint, *, hand=None):
    try:
        receipt = json.loads((Path(root) / HAND_RECEIPT).read_text())
        return (
            isinstance(receipt, dict)
            and receipt.get("fingerprint") == fingerprint
            and receipt.get("files") == {f: file_hash(Path(root) / f) for f in hand_result_files(hand)}
        )
    except (OSError, ValueError):
        return False


def record_hand_solution(root, fingerprint, *, hand=None):
    receipt = dict(
        fingerprint=fingerprint,
        files={f: file_hash(Path(root) / f) for f in hand_result_files(hand)},
    )
    temporary = Path(root) / (HAND_RECEIPT + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2))
    temporary.replace(Path(root) / HAND_RECEIPT)

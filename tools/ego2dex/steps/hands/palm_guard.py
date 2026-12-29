# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Palm-facing diagnostics in each hand model’s anatomical frame."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")


def summarize(actual, reference, observed, *, normal_axis=1):
    """Use only frames with valid wrist and MCP geometry. Use the model’s palm-normal axis."""
    result = {}
    for i, side in enumerate(SIDES):
        use = observed[:, i]
        count = int(use.sum())
        if not count:
            result[side] = dict(count=0, reversed_count=0, mean_deg=None, max_deg=None)
            continue
        a, b = actual[use, i], reference[use, i]
        reversed_count = int(np.count_nonzero((a[:, :, normal_axis] * b[:, :, normal_axis]).sum(axis=1) < 0))
        angles = np.degrees(Rotation.from_matrix(b.transpose(0, 2, 1) @ a).magnitude())
        result[side] = dict(
            count=count, reversed_count=reversed_count, mean_deg=float(angles.mean()), max_deg=float(angles.max())
        )
    return result


def measure(model, q, desired, observed, anatomy):
    """FK alone suffices. Do not change model flags, joint values or source goals."""
    data = mujoco.MjData(model)
    ids = [model.body(f"{s}_hand_{s}_hand_C_MC").id for s in SIDES]
    actual = np.empty((len(q), 2, 3, 3))
    for t, row in enumerate(q):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        actual[t] = data.xmat[ids].reshape(2, 3, 3)
    return summarize(actual @ anatomy, desired @ anatomy, observed)


def needs_reseed(stats):
    # Avoid extrapolating a bimanual placement from a missing hand or a single outlier.
    return all(s["count"] >= 3 for s in stats.values()) and any(
        2 * s["reversed_count"] > s["count"] for s in stats.values()
    )


def improves(initial, candidate):
    """Compare identical sample indices, with a per-side non-regression check."""
    return all(
        initial[s]["count"] == candidate[s]["count"] > 0
        and candidate[s]["reversed_count"] <= initial[s]["reversed_count"]
        and candidate[s]["mean_deg"] <= initial[s]["mean_deg"]
        for s in SIDES
    ) and not needs_reseed(candidate)

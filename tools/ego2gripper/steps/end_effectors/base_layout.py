# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Static dual-arm mount half-planes in the episode's horizontal camera frame."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class BaseLayout:
    center: np.ndarray
    right: np.ndarray
    # Minimum signed center-to-midline distance, shared by every morphology.
    margin: float = 0.09

    @classmethod
    def from_head(cls, poses):
        poses = np.asarray(poses, dtype=float).reshape(-1, 7)
        rotations = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
        axes = rotations[:, :, 0].copy()
        axes[:, 2] = 0
        right = axes.mean(axis=0)
        if np.linalg.norm(right) < 1e-6:
            right = axes[np.argmax(np.linalg.norm(axes, axis=1))]
        norm = np.linalg.norm(right)
        if norm < 1e-6:
            # A camera rolled onto its side still has a horizontal viewing direction.
            forward = rotations[0, :, 2]
            right = np.cross(forward, [0.0, 0.0, 1.0])
            norm = np.linalg.norm(right)
        return cls(poses[:, :3].mean(axis=0), right / norm)

    def on_side(self, point, sign):
        depth = sign * ((point - self.center) @ self.right)
        return point + sign * max(0.0, self.margin - depth) * self.right

    def audit(self, positions):
        left, right = (np.asarray(positions) - self.center) @ self.right
        return dict(
            left_m=float(left),
            right_m=float(right),
            margin_m=self.margin,
            center_world_m=self.center.tolist(),
            right_world=self.right.tolist(),
            passed=bool(left <= -self.margin + 1e-7 and right >= self.margin - 1e-7),
        )

    def audit_bases(self, bases):
        return self.audit([bases[s]["pos"] for s in ("left", "right")])

    def project_tensor(self, positions):
        """Project batched world positions (..., left/right, xyz) on the GPU."""
        right = positions.new_tensor(self.right)
        signs = positions.new_tensor([-1.0, 1.0])
        distance = ((positions - positions.new_tensor(self.center)) @ right) * signs
        correction = (self.margin - distance).clamp_min(0.0) * signs
        return positions + correction[..., None] * right

    def prepare_mount_bounds(self, bases):
        """Place initial mounts on their side before linearizing their local slides."""
        for side, sign in (("left", -1), ("right", 1)):
            bases[side]["pos"] = self.on_side(bases[side]["pos"], sign)
        return self.translation_bounds(bases, stride=6)

    def translation_bounds(self, bases, stride):
        """Return A,b for two exact inequalities A @ local_mount_delta <= b."""
        A = np.zeros((2, 2 * stride))
        b = np.zeros(2)
        for i, (name, sign) in enumerate((("left", -1), ("right", 1))):
            base = bases[name]
            world_from_local = Rotation.from_quat(np.asarray(base["quat"])[[1, 2, 3, 0]]).as_matrix()
            A[i, i * stride : i * stride + 3] = -sign * (self.right @ world_from_local)
            b[i] = sign * ((base["pos"] - self.center) @ self.right) - self.margin
        return A, b

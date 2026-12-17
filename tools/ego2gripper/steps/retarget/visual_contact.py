# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Optional image-space cup occlusion using an explicitly approximate proxy.

This is a rendering aid, not an object reconstruction or physics model. Callers
must supply a reviewed object mask and a depth estimate in robot world units.
"""

import cv2
import numpy as np


def cup_visibility(robot_depth, object_mask, center_depth, diameter, transition=0.006):
    """Return robot visibility against the front surface of a cylinder proxy.

    The mask is kept unchanged, so this never moves or repaints object pixels.
    A distance transform rounds the proxy surface near the silhouette. The
    supplied center depth and diameter remain estimates, not measured geometry.
    """
    mask = np.asarray(object_mask, dtype=np.uint8)
    if mask.shape != robot_depth.shape:
        raise ValueError("Cup mask and rendered robot depth must have equal shape")
    if not np.isfinite(center_depth) or center_depth <= 0 or diameter <= 0:
        raise ValueError("Positive finite cup geometry is required")
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    inside = mask > 0
    visibility = np.ones(mask.shape, dtype=np.float32)
    if not inside.any():
        return visibility
    relative = np.clip(distance / max(float(distance.max()), 1.0), 0.0, 1.0)
    front = center_depth - diameter / 2 * np.sqrt(relative * (2 - relative))
    visibility[inside] = np.clip(0.5 + (front[inside] - robot_depth[inside]) / max(transition, 1e-6), 0, 1)
    return visibility

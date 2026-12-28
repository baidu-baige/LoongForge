# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Pixel-to-world geometry: from metric depth, or without depth from the camera pose and a known plane."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from loongforge.embodied.agent.core.types import CameraFrame


def pixel_to_world(
    frame: CameraFrame, pixels: Sequence[Sequence[int]], neighborhood: int = 1
) -> List[Optional[List[float]]]:
    """Back-project ``[row, col]`` pixels of an upright frame to world points (metres).

    Each pixel uses the median valid depth of its ``(2n+1)^2`` window, so a
    point on an object edge does not pick up the background. A pixel outside
    the image or without valid depth maps to None. The result is a point on the
    visible surface, not an object's centre.
    """
    if frame.depth is None or frame.intrinsic is None or frame.cam2world is None:
        raise ValueError("this frame has no depth or calibration; observe with depth=True")
    depth = frame.depth
    height, width = depth.shape
    fx, fy = frame.intrinsic[0, 0], frame.intrinsic[1, 1]
    cx, cy = frame.intrinsic[0, 2], frame.intrinsic[1, 2]
    points: List[Optional[List[float]]] = []
    for row, col in pixels:
        row, col = int(row), int(col)
        if not (0 <= row < height and 0 <= col < width):
            points.append(None)
            continue
        window = depth[
            max(0, row - neighborhood) : row + neighborhood + 1, max(0, col - neighborhood) : col + neighborhood + 1
        ]
        valid = window[np.isfinite(window) & (window > 0)]
        if valid.size == 0:
            points.append(None)
            continue
        z = float(np.median(valid))
        cam = np.array([(col - cx) * z / fx, (row - cy) * z / fy, z, 1.0])
        points.append([round(float(v), 4) for v in (frame.cam2world @ cam)[:3]])
    return points


def world_to_pixel(frame: CameraFrame, point: Sequence[float]) -> Optional[List[int]]:
    """Project a world point into an upright frame as ``[row, col]``; None if behind the camera."""
    if frame.intrinsic is None or frame.cam2world is None:
        raise ValueError("this frame has no calibration; observe with depth=True")
    cam = np.linalg.inv(frame.cam2world) @ np.array([*point, 1.0])
    if cam[2] <= 0:
        return None
    col = frame.intrinsic[0, 0] * cam[0] / cam[2] + frame.intrinsic[0, 2]
    row = frame.intrinsic[1, 1] * cam[1] / cam[2] + frame.intrinsic[1, 2]
    return [int(round(row)), int(round(col))]


def pixels_to_plane(
    intrinsic: np.ndarray, cam2world: np.ndarray, pixels: Sequence[Sequence[float]], z: float
) -> np.ndarray:
    """World points where the rays of ``[row, col]`` pixels meet the horizontal plane at height ``z``.

    Needs no depth image: only the camera's focal length and pose. Returns an
    ``(N, 3)`` array; rays that do not reach the plane in front of the camera are NaN.
    """
    pix = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    cam2world = np.asarray(cam2world, dtype=np.float64)
    rays_cam = np.stack(
        [
            (pix[:, 1] - intrinsic[0, 2]) / intrinsic[0, 0],
            (pix[:, 0] - intrinsic[1, 2]) / intrinsic[1, 1],
            np.ones(len(pix)),
        ],
        axis=1,
    )
    rays = rays_cam @ cam2world[:3, :3].T
    origin = cam2world[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = (float(z) - origin[2]) / rays[:, 2]
    points = origin[None, :] + rays * scale[:, None]
    points[~(np.isfinite(scale) & (scale > 0))] = np.nan
    return points


def _round(values: Sequence[float], digits: int = 4) -> List[float]:
    return [round(float(v), digits) for v in values]


def measure_mask(frame: Any, mask: np.ndarray) -> Optional[Dict[str, Any]]:
    """World-frame extent of the surface under ``mask``, from metric depth; None without usable depth.

    The extent uses the 2nd..98th percentile per axis so a few mask pixels
    that spill onto the background do not stretch it.
    """
    if frame.depth is None or frame.intrinsic is None or frame.cam2world is None:
        return None
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    depth = np.asarray(frame.depth, dtype=np.float64)[rows, cols]
    valid = np.isfinite(depth) & (depth > 0)
    if int(valid.sum()) < 10:
        return None
    rows, cols, depth = rows[valid], cols[valid], depth[valid]
    intrinsic = np.asarray(frame.intrinsic, dtype=np.float64)
    cam = np.stack(
        [
            (cols - intrinsic[0, 2]) * depth / intrinsic[0, 0],
            (rows - intrinsic[1, 2]) * depth / intrinsic[1, 1],
            depth,
            np.ones_like(depth),
        ],
        axis=1,
    )
    world = (cam @ np.asarray(frame.cam2world, dtype=np.float64).T)[:, :3]
    low, high = np.percentile(world, 2, axis=0), np.percentile(world, 98, axis=0)
    return {
        "center": _round((low + high) / 2.0),
        "top_z": round(float(high[2]), 4),
        "min": _round(low),
        "max": _round(high),
        "size": _round(high - low),
        "pixel": [int(round(float(rows.mean()))), int(round(float(cols.mean())))],
        "pixels": int(rows.size),
    }


def measure_mask_on_table(
    mask: np.ndarray,
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    table_z: float,
    height: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Estimate where an object standing on the table is, from its mask in ONE colour image (no depth).

    Every mask pixel is projected along its ray onto a horizontal plane, which gives the
    object's "shadow" as seen from the camera.

    * ``height`` unknown: the plane is the table. The shadow starts at the object's near
      base edge and is stretched away from the camera by the object's height. Assuming an
      upright object whose footprint is as deep as it is wide and the same at the top and
      the bottom (block, can), the stretch yields height and centre. For objects wider at
      the top (bowl, cup, plate) this reads the height too low and the centre too far.
    * ``height`` given (metres above the table): the plane is the object's top. The far
      edge and the sideways extent of the shadow are then the top outline itself, so the
      centre is right for blocks and bowls alike.

    Seen from straight above (``view == "top"``) the shadow is the outline itself: exact
    with ``height``, otherwise enlarged around the point below the camera by
    ``cam_height / (cam_height - object height)``.

    Returns None when the mask is too small or its rays miss the plane.
    """
    rows, cols = np.nonzero(mask)
    if rows.size < 10:
        return None
    known = height is not None
    plane_z = float(table_z) + (float(height) if known else 0.0)
    points = pixels_to_plane(intrinsic, cam2world, np.stack([rows, cols], axis=1), plane_z)
    hit = np.isfinite(points[:, 0])
    if int(hit.sum()) < 10:
        return None
    shadow = points[hit, :2]
    origin = np.asarray(cam2world, dtype=np.float64)[:3, 3]
    cam_height = float(origin[2] - plane_z)
    rel = shadow - origin[None, :2]
    dist = np.linalg.norm(rel, axis=1)
    low, high = np.percentile(shadow, 2, axis=0), np.percentile(shadow, 98, axis=0)
    result: Dict[str, Any] = {
        "pixel": [int(round(float(rows.mean()))), int(round(float(cols.mean())))],
        "pixels": int(rows.size),
        "height_given": known,
    }
    near, far = float(np.percentile(dist, 2)), float(np.percentile(dist, 98))
    if near < 0.25 * (far - near):
        # the camera looks (almost) straight down onto the object
        top = plane_z if known else None
        result.update(
            view="top",
            center=_round([*(low + high) / 2.0, (float(table_z) + plane_z) / 2.0]),
            top_z=None if top is None else round(top, 4),
            size=_round([*(high - low), float(height) if known else 0.0]),
        )
        return result
    mean_dir = rel.mean(axis=0)
    ref = float(np.arctan2(mean_dir[1], mean_dir[0]))
    angle = np.arctan2(rel[:, 1], rel[:, 0]) - ref
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    a_low, a_high = np.percentile(angle, 2), np.percentile(angle, 98)
    half = float(a_high - a_low) / 2.0
    mid = ref + float(a_high + a_low) / 2.0
    if known:
        centre_dist = far / (1.0 + float(np.sin(half)))
        width = 2.0 * centre_dist * float(np.sin(half))
        tall = float(height)
    else:
        centre_dist = near / max(1e-6, 1.0 - float(np.sin(half)))
        width = 2.0 * centre_dist * float(np.sin(half))
        tall = max(0.0, cam_height * (1.0 - (centre_dist + width / 2.0) / far))
    centre_xy = origin[:2] + centre_dist * np.array([np.cos(mid), np.sin(mid)])
    result.update(
        view="side",
        center=_round([*centre_xy, float(table_z) + tall / 2.0]),
        top_z=round(float(table_z) + tall, 4),
        size=_round([width, width, tall]),
    )
    return result


def measure_masks_two_views(
    masks_a: Sequence[np.ndarray],
    model_a: Tuple[np.ndarray, np.ndarray],
    masks_b: Sequence[np.ndarray],
    model_b: Tuple[np.ndarray, np.ndarray],
    table_z: float,
    max_height: float = 0.30,
    max_gap: float = 0.008,
) -> List[Dict[str, Any]]:
    """Objects seen by two cameras, measured without depth: centre AND height.

    For one object, :func:`measure_mask_on_table` gives the right centre only for the
    right height, and a wrong height shifts the centre along each camera's own viewing
    direction. So the height at which the two cameras agree on the centre is the
    object's height (two-view triangulation of the top outline). Masks of camera ``a``
    are paired with masks of camera ``b`` by smallest disagreement; pairs that never
    agree to within ``max_gap`` metres are dropped (different objects).

    Each ``model`` is ``(intrinsic, cam2world)``. Returns one dict per matched object:
    ``center``, ``top_z``, ``height``, ``size``, ``gap_mm`` (remaining disagreement) and
    ``index_a`` / ``index_b`` (positions in the input lists), best agreement first.
    """

    def centres(mask: np.ndarray, model: Tuple[np.ndarray, np.ndarray], heights: np.ndarray) -> List[Optional[Dict[str, Any]]]:
        return [measure_mask_on_table(mask, model[0], model[1], table_z, height=float(h)) for h in heights]

    def gaps(found_a: List[Optional[Dict[str, Any]]], found_b: List[Optional[Dict[str, Any]]]) -> np.ndarray:
        return np.array(
            [
                np.inf if a is None or b is None else float(np.linalg.norm(np.subtract(a["center"][:2], b["center"][:2])))
                for a, b in zip(found_a, found_b)
            ]
        )

    coarse = np.arange(0.0, max_height + 1e-9, 0.01)
    coarse_a = [centres(mask, model_a, coarse) for mask in masks_a]
    coarse_b = [centres(mask, model_b, coarse) for mask in masks_b]
    candidates = []
    for index_a, found_a in enumerate(coarse_a):
        for index_b, found_b in enumerate(coarse_b):
            gap = gaps(found_a, found_b)
            best = int(np.argmin(gap))
            if np.isfinite(gap[best]):
                candidates.append((float(gap[best]), index_a, index_b, float(coarse[best])))
    results: List[Dict[str, Any]] = []
    used_a, used_b = set(), set()
    for _, index_a, index_b, rough in sorted(candidates):
        if index_a in used_a or index_b in used_b:
            continue
        fine = np.arange(max(0.0, rough - 0.01), rough + 0.0101, 0.002)
        fine_a, fine_b = centres(masks_a[index_a], model_a, fine), centres(masks_b[index_b], model_b, fine)
        gap = gaps(fine_a, fine_b)
        best = int(np.argmin(gap))
        if not np.isfinite(gap[best]) or gap[best] > max_gap:
            continue
        used_a.add(index_a)
        used_b.add(index_b)
        first, second, height = fine_a[best], fine_b[best], float(fine[best])
        centre_xy = (np.array(first["center"][:2]) + np.array(second["center"][:2])) / 2.0
        width = (first["size"][0] + second["size"][0]) / 2.0
        results.append(
            {
                "center": _round([*centre_xy, float(table_z) + height / 2.0]),
                "top_z": round(float(table_z) + height, 4),
                "height": round(height, 4),
                "size": _round([width, width, height]),
                "gap_mm": round(float(gap[best]) * 1000.0, 1),
                "index_a": index_a,
                "index_b": index_b,
            }
        )
    return sorted(results, key=lambda item: item["gap_mm"])


def align_depth_to_table(
    depth: np.ndarray,
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    table_z: float,
    *,
    border_frac: float = 0.10,
    min_inliers: int = 250,
    min_inlier_fraction: float = 0.15,
    log_window_width: float = 0.05,
    scale_bounds: Tuple[float, float] = (0.20, 5.0),
    affine: bool = True,
) -> Tuple[np.ndarray, float, bool]:
    """Calibrate monocular camera-Z depth against a known horizontal plane ``z = table_z``.

    Uses only the RGB camera's calibrated intrinsics/extrinsics and the known tabletop height
    (100% RGB-only; no simulator depth). Tabletop pixels share a sharp mode in
    ``ratio = Z_plane / depth_raw``, whereas objects standing on the table sit closer to the
    camera (``ratio > scale``).

    When ``affine=True`` and tabletop inliers span a sufficient depth range (>= 0.15 m), fits
    a guarded 2-parameter depth-affine correction ``d' = a * d_raw + b`` on the tabletop
    inliers to remove both global metric scale drift and residual Z-shift; otherwise applies
    the 1-parameter multiplicative scale ``d' = scale * d_raw``. When the camera does not
    clearly observe the tabletop (e.g. an upward/close-up view without plane support), returns
    the original depth unchanged with ``(depth, 1.0, False)``.
    """
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return arr.copy(), 1.0, False
    H, W = arr.shape
    stride = 4 if max(H, W) >= 640 else 2
    r0, r1 = int(round(H * border_frac)), max(1, int(round(H * (1.0 - border_frac))))
    c0, c1 = int(round(W * border_frac)), max(1, int(round(W * (1.0 - border_frac))))
    sub = arr[r0:r1:stride, c0:c1:stride]
    rows_grid, cols_grid = np.meshgrid(
        np.arange(r0, r1, stride, dtype=np.float64),
        np.arange(c0, c1, stride, dtype=np.float64),
        indexing="ij",
    )
    valid = np.isfinite(sub) & (sub > 0.05) & (sub < 10.0)
    if int(valid.sum()) < min_inliers:
        return arr.copy(), 1.0, False

    d_raw = sub[valid].astype(np.float64)
    rows = rows_grid[valid]
    cols = cols_grid[valid]
    K = np.asarray(intrinsic, dtype=np.float64)
    c2w = np.asarray(cam2world, dtype=np.float64)
    rays_cam = np.stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(rows)], axis=1)
    rays_world_z = rays_cam @ c2w[2, :3]
    origin_z = float(c2w[2, 3])

    downward = rays_world_z < -0.15
    if int(downward.sum()) < min_inliers:
        return arr.copy(), 1.0, False
    d_raw = d_raw[downward]
    z_plane = (float(table_z) - origin_z) / rays_world_z[downward]
    ok_plane = np.isfinite(z_plane) & (z_plane > 0.04) & (z_plane < 3.5)
    if int(ok_plane.sum()) < min_inliers:
        return arr.copy(), 1.0, False

    d_raw = d_raw[ok_plane]
    z_plane = z_plane[ok_plane]
    ratio = z_plane / d_raw
    lo_s, hi_s = float(scale_bounds[0]), float(scale_bounds[1])
    ok_ratio = np.isfinite(ratio) & (ratio >= lo_s * 0.5) & (ratio <= hi_s * 2.0)
    d_raw, z_plane, ratio = d_raw[ok_ratio], z_plane[ok_ratio], ratio[ok_ratio]
    n_total = int(ratio.size)
    req_inliers = max(int(min_inliers), int(round(n_total * float(min_inlier_fraction))))
    if n_total < req_inliers:
        return arr.copy(), 1.0, False

    order = np.argsort(ratio)
    r_sorted = ratio[order]
    log_r = np.log(r_sorted)

    # Two-pointer sliding window in log-ratio space to find dense horizontal plane clusters.
    best_count = 0
    best_span = (0, 0)
    candidates: List[Tuple[int, int, int]] = []
    right = 0
    for left in range(n_total):
        limit = log_r[left] + float(log_window_width)
        while right < n_total and log_r[right] <= limit:
            right += 1
        cnt = right - left
        if cnt > best_count:
            best_count = cnt
            best_span = (left, right)
        if cnt >= req_inliers:
            candidates.append((cnt, left, right))

    if best_count < req_inliers:
        return arr.copy(), 1.0, False

    # Prefer the lowest-ratio strong plane (the tabletop sits below objects on top of it).
    strong_thresh = max(req_inliers, int(0.75 * best_count))
    chosen_l, chosen_r = best_span
    for cnt, left, right in candidates:
        if cnt >= strong_thresh:
            chosen_l, chosen_r = left, right
            break

    scale = float(np.median(r_sorted[chosen_l:chosen_r]))
    if not (lo_s <= scale <= hi_s):
        return arr.copy(), 1.0, False

    if affine:
        inlier = np.abs(np.log(ratio / scale)) <= 0.03
        x_in = d_raw[inlier]
        y_in = z_plane[inlier]
        if x_in.size >= 100 and float(np.percentile(x_in, 90) - np.percentile(x_in, 10)) >= 0.15:
            design = np.stack([x_in, np.ones_like(x_in)], axis=1)
            coef, _, _, _ = np.linalg.lstsq(design, y_in, rcond=None)
            a_fit, b_fit = float(coef[0]), float(coef[1])
            if (
                np.isfinite(a_fit)
                and np.isfinite(b_fit)
                and 0.5 * scale <= a_fit <= 1.5 * scale
                and abs(b_fit) <= 0.25
            ):
                aligned = np.where(np.isfinite(arr), a_fit * arr + b_fit, np.nan).astype(np.float32)
                aligned = np.where(aligned > 0.02, aligned, np.nan).astype(np.float32)
                return aligned, round(scale, 4), True

    return (arr * np.float32(scale)).astype(np.float32), round(scale, 4), True

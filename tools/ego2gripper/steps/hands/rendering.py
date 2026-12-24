# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Retain every rendered geom while assigning dense segmentation IDs."""

from steps.retarget.rendering import make_renderer as original_make_renderer


def make_renderer(model, width, height):
    renderer = original_make_renderer(model, width, height)
    update = renderer.update_scene

    def update_scene(*args, **kwargs):
        result = update(*args, **kwargs)
        # Vendor sensor decorations can leave gaps in MuJoCo's scene segids.
        # The renderer's lookup assumes IDs < scene.ngeom. Dense reassignment
        # changes IDs only; it never changes geometry, visibility or masks.
        for i in range(renderer.scene.ngeom):
            renderer.scene.geoms[i].segid = i
        return result

    renderer.update_scene = update_scene
    return renderer


def visible_category_masks(model, data, renderer, camera, categories):
    import numpy as np

    alpha = model.geom_rgba[:, 3].copy()
    masks = []
    renderer.disable_segmentation_rendering()
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(data, camera=camera)
        full = renderer.render().copy()
        far = float(model.vis.map.zfar * model.stat.extent)
        for ids in categories:
            keep = np.zeros(model.ngeom, bool)
            keep[ids] = True
            model.geom_rgba[:, 3] = np.where(keep, alpha, 0)
            renderer.update_scene(data, camera=camera)
            depth = renderer.render().copy()
            masks.append(np.isfinite(depth) & (depth < far * 0.999) & (abs(depth - full) < 1e-5))
        return masks
    finally:
        model.geom_rgba[:, 3] = alpha
        renderer.disable_depth_rendering()

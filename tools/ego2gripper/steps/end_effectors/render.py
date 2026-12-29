# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Native robot result video in the original Orientation camera."""

from pathlib import Path
import json
import subprocess
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .morphology import get_backend
from steps.hands.rendering import make_renderer
from steps.sharpa.source_camera import render_to_calibrated_pixels
from steps.retarget.calibration import covering_focal, warp_camera
from steps.retarget.rendering import (
    render_rgb_and_mask,
    tone_map_robot,
    patch_arm_holes,
    feather_mask,
    mat_to_quat,
    load_scene_depth,
    depth_visibility_alpha,
    temporal_median_depth_frame,
)


def _background_frames(capture, indices, expected_count, shape):
    """Read source video sequentially, supporting repeated and skipped frames."""
    cursor = -1
    for index in indices:
        while cursor < index:
            ok, frame = capture.read()
            if not ok or frame.shape != shape:
                raise ValueError(f"Missing or invalid background frame {cursor + 1}")
            cursor += 1
        yield frame
    while cursor + 1 < expected_count:
        if not capture.grab():
            raise ValueError(f"Background has fewer than {expected_count} frames")
        cursor += 1
    if capture.grab():
        raise ValueError(f"Background has more than {expected_count} frames")


def render(spec, q, cache, reference, out, target_masks, model_backend=None):
    native = get_backend(model_backend)
    standalone = native.standalone
    cache, reference, out = map(Path, [cache, reference, out])
    ref = np.load(reference / "hand_reference.npz")
    manifest = json.loads((reference / "manifest.json").read_text())
    ep = Path(manifest["episode"]).name
    H, W = manifest["height"], manifest["width"]
    K = ref["intrinsics"]
    head = ref["obs_head_pose"]
    n = len(q)
    background_count = manifest.get("background_frame_count", n)
    background_indices = np.asarray(manifest.get("background_frame_indices", np.arange(n)))
    if (
        background_indices.shape != (n,)
        or background_indices.dtype.kind not in "iu"
        or np.any(background_indices < 0)
        or np.any(background_indices >= background_count)
        or np.any(background_indices[1:] < background_indices[:-1])
    ):
        raise ValueError("Invalid background frame mapping")
    focal = covering_focal(K, (H, W))
    tree = standalone(spec)
    scene_depth = None
    if manifest.get("depth_mode") == "depth-aware":
        depth_path = manifest.get("scene_depth_path")
        if not depth_path:
            raise ValueError("Depth-aware rendering requires aligned scene depth")
        scene_depth, depth_metadata = load_scene_depth(depth_path)
        if len(scene_depth) != background_count or scene_depth.shape[1:] != (H, W):
            raise ValueError("Scene depth must match the background camera dimensions and frames")
        scene_depth = scene_depth[background_indices]

    body = ET.SubElement(tree.find("worldbody"), "body", name="source_camera_mocap", mocap="true")
    ET.SubElement(body, "camera", name="original_ego_camera", fovy=str(np.degrees(2 * np.arctan(H / (2 * focal)))))
    (out / "scene.xml").write_text(ET.tostring(tree, encoding="unicode"))
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mujoco.MjData(m)
    camera = m.camera("original_ego_camera").id
    mc = int(m.body("source_camera_mocap").mocapid[0])
    # The same link0/group3 visibility policy as the original Orientation code.
    for g in range(m.ngeom):
        name = m.body(int(m.geom_bodyid[g])).name or ""
        if m.geom_group[g] == 3:
            m.geom_rgba[g, 3] = 0
        for side, index in [("left", 0), ("right", 1)]:
            if not target_masks[:, index].any() and name.startswith(side + "_"):
                m.geom_rgba[g, 3] = 0
    native.visible(m, {s for i, s in enumerate(native.SIDES) if target_masks[:, i].any()})
    ss = 2
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, W * ss)
    m.vis.global_.offheight = max(m.vis.global_.offheight, H * ss)
    renderer = make_renderer(m, W * ss, H * ss)
    warp = render_to_calibrated_pixels(np.diag([ss, ss, 1]) @ K, (H * ss, W * ss), focal * ss)
    cap = cv2.VideoCapture(str(cache / "04_inpaint" / ep / "bg.mp4"))
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(manifest["fps"]),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "robot_on_bg.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    sheets = []
    chosen = set(np.linspace(0, n - 1, 9).round().astype(int))
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    try:
        for t, bg in enumerate(_background_frames(cap, background_indices, background_count, (H, W, 3))):
            row = q[t]
            d.qpos[:] = row
            R = Rotation.from_quat(head[t, [4, 5, 6, 3]]).as_matrix()
            d.mocap_pos[mc] = head[t, :3]
            d.mocap_quat[mc] = mat_to_quat(R @ np.diag([1.0, -1.0, -1.0]))
            mujoco.mj_forward(m, d)
            robot, mask, robot_depth = render_rgb_and_mask(m, d, renderer, camera, with_depth=scene_depth is not None)
            robot = warp_camera(robot, warp)
            mask = warp_camera(mask, warp, True)
            robot = patch_arm_holes(tone_map_robot(cv2.medianBlur(robot, 3)), mask)
            robot = cv2.resize(robot, (W, H), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            alpha = feather_mask(mask, 5)
            if scene_depth is not None:
                aligned = cv2.resize(warp_camera(robot_depth, warp), (W, H), interpolation=cv2.INTER_LINEAR)
                alpha *= depth_visibility_alpha(
                    mask,
                    aligned,
                    temporal_median_depth_frame(scene_depth, t, int(manifest.get("depth_temporal_window", 5))),
                    margin=float(manifest.get("depth_epsilon", 0.02)),
                    transition_width=float(manifest.get("depth_transition_width", 0.04)),
                )[..., None]
            composite = (alpha * cv2.cvtColor(robot, cv2.COLOR_RGB2BGR) + (1 - alpha) * bg).astype(np.uint8)
            encoder.stdin.write(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB).tobytes())
            if t in chosen:
                sheets.append(composite)
                cv2.imwrite(str(out / f"review_{t:04d}.jpg"), composite)
            if t % 40 == 0:
                print("NATIVE_SOURCE_COMPOSITE", t, n, flush=True)
    finally:
        cap.release()
        renderer.close()
        encoder.stdin.close()
        assert encoder.wait() == 0
    cv2.imwrite(str(out / "contact_sheet.jpg"), np.concatenate(sheets, axis=0))
    times = (ref["timestamps_ns"] - ref["timestamps_ns"][0]) / 1e9
    np.savez_compressed(
        out / "trajectory.npz",
        qpos=q,
        state=q.astype(np.float32),
        state_names=np.asarray([m.joint(j).name for j in range(m.njnt)]),
        timestamp=times,
        timestamps_ns=ref["timestamps_ns"],
        source_frame_indices=ref["source_frame_indices"],
        obs_head_pose=head,
        camera_K=K,
        robot_type=native.name,
        optimization_backend="unified_enhanced",
        orientation_axes=native.orientation_axes,
    )

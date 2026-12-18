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
    mapped = "source_frame_indices" in ref
    source_indices = ref["source_frame_indices"] if mapped else np.arange(n)
    if (
        not n
        or source_indices.shape != (n,)
        or not np.issubdtype(source_indices.dtype, np.integer)
        or source_indices[0] < 0
        or np.any(source_indices[1:] < source_indices[:-1])
    ):
        raise ValueError("Source frame indices must be nonnegative, ordered integers, one per trajectory frame")
    focal = covering_focal(K, (H, W))
    tree = standalone(spec)
    scene_depth = None
    if manifest.get("depth_mode") == "depth-aware":
        depth_path = manifest.get("scene_depth_path")
        if not depth_path:
            raise ValueError("Depth-aware rendering requires aligned scene depth")
        scene_depth, _ = load_scene_depth(depth_path)
        if (
            scene_depth.shape[1:] != (H, W)
            or source_indices[-1] >= len(scene_depth)
            or (not mapped and len(scene_depth) != n)
        ):
            raise ValueError("Scene depth must cover the source frame indices at the reference camera dimensions")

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
    source_index = -1
    try:
        for t, (row, mapped_index) in enumerate(zip(q, source_indices)):
            # Decode each source frame once. Upsampling can reuse the previous
            # frame and downsampling can skip frames without seeking in the MP4.
            while source_index < mapped_index:
                ok, bg = cap.read()
                if not ok or bg.shape != (H, W, 3):
                    raise ValueError(f"Invalid or missing background frame {source_index + 1} for output frame {t}")
                source_index += 1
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
                    temporal_median_depth_frame(
                        scene_depth, source_index, int(manifest.get("depth_temporal_window", 5))
                    ),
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
        if not mapped and cap.read()[0]:
            raise ValueError("Background contains more frames than the unmapped trajectory")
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
        source_frame_indices=source_indices,
        obs_head_pose=head,
        camera_K=K,
        robot_type=native.name,
        optimization_backend="unified_enhanced",
        orientation_axes=native.orientation_axes,
    )

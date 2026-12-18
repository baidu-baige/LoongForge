# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""One static base translation per arm, shared by all trajectory frames."""

import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy import sparse
from .rendering import DUAL_WRAPPER_TMPL
from ..robot_registry import get_model_path


def shared_parameter_map(frames, arm_dofs, base_dofs):
    if min(frames, arm_dofs, base_dofs) <= 0:
        raise ValueError("Positive frame and parameter counts required")
    rows, cols = [], []
    per_frame = arm_dofs + base_dofs
    for t in range(frames):
        rows.extend(t * per_frame + np.arange(arm_dofs))
        cols.extend(t * arm_dofs + np.arange(arm_dofs))
        rows.extend(t * per_frame + arm_dofs + np.arange(base_dofs))
        cols.extend(frames * arm_dofs + np.arange(base_dofs))
    return sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(frames * per_frame, frames * arm_dofs + base_dofs)
    )


def build_translatable_model(positions, quaternions, spec, bound=0.2):
    """Virtual sliders are optimization variables, not exported robot joints."""
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("Positive finite translation bound required")
    xml = DUAL_WRAPPER_TMPL.format(
        xml_path=str(get_model_path(spec)),
        base_body=spec.base_body,
        lp=" ".join(f"{v:.6f}" for v in positions[0]),
        lq=" ".join(f"{v:.6f}" for v in quaternions[0]),
        rp=" ".join(f"{v:.6f}" for v in positions[1]),
        rq=" ".join(f"{v:.6f}" for v in quaternions[1]),
        fovy=80.0,
    )
    tree = ET.fromstring(xml)
    for side in ("left", "right"):
        body = tree.find(f"./worldbody/body[@name='{side}_mount']")
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
        for axis, vector in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
            ET.SubElement(
                body,
                "joint",
                name=f"{side}_static_{axis}",
                type="slide",
                axis=vector,
                limited="true",
                range=f"{-bound} {bound}",
            )
    return mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def build_pose_model(positions, quaternions, spec, translation_bound=0.3, rotation_bound=np.pi / 3, camera_radius=0.12):
    """Six constant mounting parameters per arm; exported model has none.

    Each temporary mount has three local slides followed by three local hinges.
    The actual resulting mount poses are read from FK for export, rather than
    guessing a rotation order. A mocap sphere is a camera proximity diagnostic.
    """
    if (
        not np.isfinite([translation_bound, rotation_bound, camera_radius]).all()
        or min(translation_bound, rotation_bound, camera_radius) <= 0
    ):
        raise ValueError("Finite positive mounting bounds and camera radius required")
    xml = DUAL_WRAPPER_TMPL.format(
        xml_path=str(get_model_path(spec)),
        base_body=spec.base_body,
        # The frozen physical renderer serializes these mounts with six decimals.
        # A nominally more precise temporary model otherwise changes the initial
        # geometry and can flip visible-surface classifications at contact edges.
        lp=" ".join(f"{v:.6f}" for v in positions[0]),
        lq=" ".join(f"{v:.6f}" for v in quaternions[0]),
        rp=" ".join(f"{v:.6f}" for v in positions[1]),
        rq=" ".join(f"{v:.6f}" for v in quaternions[1]),
        fovy=80.0,
    )
    tree = ET.fromstring(xml)
    for side in ("left", "right"):
        body = tree.find(f"./worldbody/body[@name='{side}_mount']")
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia=".01 .01 .01")
        for kind, prefix, bound in (("slide", "t", translation_bound), ("hinge", "r", rotation_bound)):
            for axis, vector in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
                ET.SubElement(
                    body,
                    "joint",
                    name=f"{side}_static_{prefix}{axis}",
                    type=kind,
                    axis=vector,
                    limited="true",
                    range=f"{-bound} {bound}",
                )
    camera = ET.SubElement(tree.find("./worldbody"), "body", name="optimization_camera", mocap="true", pos="0 0 10")
    ET.SubElement(
        camera,
        "geom",
        name="optimization_camera_sphere",
        type="sphere",
        size=str(camera_radius),
        contype="0",
        conaffinity="0",
        rgba="0 0 0 0",
    )
    return mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def pose_parameter_addresses(model):
    return np.array(
        [
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_static_{kind}{axis}")]
            for side in ("left", "right")
            for kind in ("t", "r")
            for axis in "xyz"
        ]
    )

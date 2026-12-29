# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Physical robot interface for the single enhanced gripper pipeline.

Only morphology data live here. Optimizers, recovery, raster review and export
consume this interface for every registered robot, including Panda.
"""

from functools import lru_cache
import hashlib
import os
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from steps.robot_registry import (
    get_model_path,
    get_robot_spec,
    resolve_robot_spec,
    resolve_prefixed_ee_ref,
    _expand_mjcf_includes,
)
from steps.retarget.rendering import gripper_width_to_qpos, hide_non_arm_geoms
from steps.retarget.continuity import _hat, _log_jacobian
from steps.sharpa.task_tcp import angular_metrics as common_angular_metrics

SIDES = ("left", "right")


def _matrix(quat):
    return Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]]).as_matrix()


class MorphologyBackend:
    SIDES = SIDES
    ARM_CAP = 3.0
    FINGER_CAP = 0.1

    def __init__(self, name):
        self.spec = get_robot_spec(name)
        self.name = self.spec.name
        self.model_path = get_model_path(self.spec)
        self.single = mujoco.MjModel.from_xml_path(str(self.model_path))
        root = ET.parse(self.model_path).getroot()
        _expand_mjcf_includes(root, self.model_path.parent)
        compiler = root.find("compiler")
        meshdir = compiler.get("meshdir", "") if compiler is not None else ""
        texturedir = compiler.get("texturedir", meshdir) if compiler is not None else meshdir
        self.asset_files = {}
        for node in root.findall("./asset/*"):
            filename = node.get("file")
            if not filename:
                continue
            candidates = (
                [Path(filename)]
                if Path(filename).is_absolute()
                else [
                    self.model_path.parent / (meshdir if node.tag == "mesh" else texturedir) / filename,
                    self.model_path.parent / filename,
                ]
            )
            asset_path = next((p.resolve() for p in candidates if p.is_file()), None)
            if asset_path is None:
                raise FileNotFoundError((self.name, filename, candidates))
            name = node.get("name", Path(filename).stem)
            node.set("name", name)
            node.set("file", str(asset_path))
            self.asset_files[name] = str(asset_path)
        for node in root.findall("keyframe"):
            root.remove(node)
        contents = ET.tostring(root, encoding="unicode")
        digest = hashlib.sha256(contents.encode()).hexdigest()[:16]
        self.normalized_path = Path("/tmp") / ("unified_asset_" + self.name + "_" + digest + ".xml")
        if not self.normalized_path.exists():
            with tempfile.NamedTemporaryFile(mode="w", dir=self.normalized_path.parent, delete=False) as stream:
                stream.write(contents)
                temporary = stream.name
            os.replace(temporary, self.normalized_path)
        self.tcp_spec = resolve_robot_spec(self.single, self.spec)
        self.joint_count = len(self.spec.arm_joints)
        self.orientation_axes = np.asarray(self.spec.ik_orientation_cost) > 0
        self.jaw_symmetry = bool(getattr(self.spec, "jaw_symmetry", False))
        self._scene_template = None
        self._tool_cache = {}

    def arm_joint_names(self, side=None):
        if side is None:
            return tuple(n for s in SIDES for n in self.arm_joint_names(s))
        return tuple(side + "_" + n for n in self.spec.arm_joints)

    def finger_joint_names(self, side=None):
        names = self.spec.gripper_all_joints or self.spec.finger_joints
        if side is None:
            return tuple(n for s in SIDES for n in self.finger_joint_names(s))
        return tuple(side + "_" + n for n in names)

    def base_body_name(self, side):
        return side + "_" + self.spec.base_body

    def arm_indices(self, model, side=None):
        return np.asarray([int(model.joint(n).qposadr[0]) for n in self.arm_joint_names(side)], dtype=int)

    def finger_indices(self, model, side=None):
        return np.asarray([int(model.joint(n).qposadr[0]) for n in self.finger_joint_names(side)], dtype=int)

    def arm_dofs(self, model, side):
        return np.asarray([int(model.joint(n).dofadr[0]) for n in self.arm_joint_names(side)], dtype=int)

    def bases(self, model, qpos=None):
        data = mujoco.MjData(model)
        if qpos is not None:
            data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        return {
            s: dict(
                pos=data.xpos[model.body(self.base_body_name(s)).id].copy(),
                quat=data.xquat[model.body(self.base_body_name(s)).id].copy(),
            )
            for s in SIDES
        }

    def build(self, base_poses=None, include_floor=False):
        # MJCF attach selects the registered arm subtree, excluding unrelated
        # tables, mobile chassis and other scene bodies in a vendor asset.
        root = ET.Element("mujoco", model="dual_" + self.name + "_enhanced")
        ET.SubElement(root, "compiler", angle="radian", autolimits="true")
        ET.SubElement(root, "option", integrator="implicitfast")
        assets = ET.SubElement(root, "asset")
        ET.SubElement(assets, "model", name="robot", file=str(self.normalized_path))
        world = ET.SubElement(root, "worldbody")
        ET.SubElement(world, "light", pos="0 0 2", dir="0 0 -1")
        if include_floor:
            ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 .1")
        for side, y in (("left", 0.4), ("right", -0.4)):
            pose = base_poses[side] if base_poses else dict(pos=[0, y, 0], quat=[1, 0, 0, 0])
            original_base = self.single.body(self.spec.base_body).id
            mount_rotation = _matrix(pose["quat"]) @ _matrix(self.single.body_quat[original_base]).T
            mount_position = np.asarray(pose["pos"]) - mount_rotation @ self.single.body_pos[original_base]
            mount_quat = Rotation.from_matrix(mount_rotation).as_quat()[[3, 0, 1, 2]]
            mount = ET.SubElement(
                world,
                "body",
                name=side + "_mount",
                pos=" ".join(format(float(x), ".17g") for x in mount_position),
                quat=" ".join(format(float(x), ".17g") for x in mount_quat),
            )
            ET.SubElement(mount, "attach", model="robot", body=self.spec.base_body, prefix=side + "_")
        scene = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        model = scene.compile()
        if model.nq != model.njnt or model.nv != model.nq:
            raise ValueError("The registered arm subtree must contain only scalar hinge/slide coordinates")
        return scene

    def standalone(self, scene, *unused):
        root = ET.fromstring(scene.to_xml())
        model = scene.compile()
        for node in root.findall("keyframe"):
            root.remove(node)
        for node in root.findall("./asset/*"):
            filename = node.get("file")
            if not filename:
                continue
            name = node.get("name", "")
            if name.startswith(("left_", "right_")):
                name = name.split("_", 1)[1]
            if name in self.asset_files:
                node.set("file", self.asset_files[name])
            elif not Path(filename).is_absolute():
                matches = set(p for p in self.asset_files.values() if Path(p).name == Path(filename).name)
                if len(matches) != 1:
                    raise ValueError(("ambiguous exported mesh", name, filename, matches))
                node.set("file", matches.pop())
        # Preserve all vendor fixed transforms and axes at double precision,
        # including the base and TCP calibration, for independent reload.
        for node in root.iter("body"):
            if node.get("name"):
                body = model.body(node.get("name")).id
                node.set("pos", " ".join(format(float(x), ".17g") for x in model.body_pos[body]))
                node.set("quat", " ".join(format(float(x), ".17g") for x in model.body_quat[body]))
        for node in root.iter("site"):
            if node.get("name"):
                site = model.site(node.get("name")).id
                node.set("pos", " ".join(format(float(x), ".17g") for x in model.site_pos[site]))
                node.set("quat", " ".join(format(float(x), ".17g") for x in model.site_quat[site]))
        for node in root.find("worldbody").iter("joint"):
            if node.get("name"):
                joint = model.joint(node.get("name")).id
                node.set("pos", " ".join(format(float(x), ".17g") for x in model.jnt_pos[joint]))
                node.set("axis", " ".join(format(float(x), ".17g") for x in model.jnt_axis[joint]))
                if model.jnt_limited[joint]:
                    node.set("range", " ".join(format(float(x), ".17g") for x in model.jnt_range[joint]))
        return root

    def virtual_model(self, bases, wide=False):
        root = self.standalone(self.build(bases))
        parents = {child: parent for parent in root.iter() for child in parent}
        for side in SIDES:
            body = root.find('.//body[@name="' + self.base_body_name(side) + '"]')
            parent = parents[body]
            mount = ET.Element(
                "body",
                name=side + "_static_mount",
                pos=body.attrib.pop("pos", "0 0 0"),
                quat=body.attrib.pop("quat", "1 0 0 0"),
            )
            parent.remove(body)
            mount.append(body)
            parent.append(mount)
            ET.SubElement(mount, "inertial", mass="1", pos="0 0 0", diaginertia=".01 .01 .01")
            for kind, prefix, limit in (
                ("slide", "t", 0.6 if wide else 0.3),
                ("hinge", "r", np.pi if wide else np.pi / 3),
            ):
                for axis, vector in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
                    bound = (
                        1e-9
                        if self.spec.base_orientation_mode == "upright" and prefix == "r" and axis in "xy"
                        else limit
                    )
                    ET.SubElement(
                        mount,
                        "joint",
                        name=side + "_static_" + prefix + axis,
                        type=kind,
                        axis=vector,
                        limited="true",
                        range=f"{-bound} {bound}",
                    )
        return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    def joint_bounds(self, model, control=None):
        bounds = np.where(model.jnt_limited[:, None], model.jnt_range, np.array([-1e6, 1e6]))
        return bounds.copy() if control is None else bounds[np.asarray(control, int)].copy()

    def home(self, model, side):
        values = model.qpos0[self.arm_indices(model, side)].copy()
        single_indices = [int(self.single.joint(n).qposadr[0]) for n in self.spec.arm_joints]
        if self.single.nkey:
            values = self.single.key_qpos[0, single_indices].copy()
        bounds = self.joint_bounds(model)[self.arm_indices(model, side)]
        return np.clip(values, bounds[:, 0] + 1e-6, bounds[:, 1] - 1e-6)

    def _gripper_values(self, width):
        values = np.asarray(gripper_width_to_qpos(width, self.spec), float)
        names = self.spec.gripper_all_joints or self.spec.finger_joints
        if len(values) != len(names):
            values = np.resize(values, len(names))
        # Resolve actual vendor joint equalities instead of guessing a slave's
        # sign from the number of fingers or from a Panda naming convention.
        by_name = dict(zip(names, values))
        for _ in range(len(names)):
            for e in range(self.single.neq):
                if self.single.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                    continue
                a, b = int(self.single.eq_obj1id[e]), int(self.single.eq_obj2id[e])
                name = self.single.joint(a).name
                if name not in by_name:
                    continue
                driver = self.single.joint(b).name if b >= 0 else None
                x = by_name.get(driver, float(self.single.qpos0[int(self.single.jnt_qposadr[b])]) if b >= 0 else 0.0)
                by_name[name] = float(np.polynomial.polynomial.polyval(x, self.single.eq_data[e, :5]))
        return np.asarray([by_name[n] for n in names])

    def set_openings(self, model, q, widths):
        result = np.asarray(q).copy()
        for si, side in enumerate(SIDES):
            indices = self.finger_indices(model, side)
            for t in range(len(result)):
                result[t, indices] = self._gripper_values(float(widths[t, si]))
        return result

    def whole_affine(self, model, control=None):
        control = np.arange(model.nq) if control is None else np.asarray(control, int)
        lookup = {int(a): i for i, a in enumerate(control)}
        offset = model.qpos0[control].copy()
        columns, names = [], []
        for side in SIDES:
            for name in self.arm_joint_names(side):
                address = int(model.joint(name).qposadr[0])
                column = np.zeros(len(control))
                column[lookup[address]] = 1.0
                offset[lookup[address]] = 0.0
                columns.append(column)
                names.append(name)
            if self.spec.independent_gripper_joints:
                for joint_name in self.spec.independent_gripper_joints:
                    name = side + "_" + joint_name
                    address = int(model.joint(name).qposadr[0])
                    column = np.zeros(len(control))
                    column[lookup[address]] = 1.0
                    offset[lookup[address]] = 0.0
                    columns.append(column)
                    names.append(name)
                continue
            closed, opened = self._gripper_values(0.0), self._gripper_values(self.spec.gripper_max)
            delta = opened - closed
            reference = int(np.argmax(np.abs(delta)))
            slope = delta / delta[reference]
            indices = self.finger_indices(model, side)
            positions = [lookup[int(a)] for a in indices]
            offset[positions] = closed - slope * closed[reference]
            column = np.zeros(len(control))
            column[positions] = slope
            columns.append(column)
            names.append(side + "_gripper_command")
        return offset, np.stack(columns, axis=1), names

    def speed_limits(self, model, control=None):
        caps = np.full(model.nq, self.ARM_CAP)
        for address in self.finger_indices(model):
            caps[address] = 0.1 if model.jnt_type[address] == mujoco.mjtJoint.mjJNT_SLIDE else 3.0
        return caps if control is None else caps[control]

    def coupling_error(self, model, q):
        offset, matrix, _ = self.whole_affine(model)
        motors = np.linalg.lstsq(matrix, (np.asarray(q) - offset).T, rcond=None)[0].T
        return float(np.max(np.abs(offset + motors @ matrix.T - q)))

    def project_seed(self, model, q, times, fixed_rows=None):
        import clarabel

        offset, matrix, _ = self.whole_affine(model)
        n = len(q)
        C = sparse.kron(sparse.eye(n), sparse.csc_matrix(matrix), format="csc")
        b = np.tile(offset, n)
        D = sparse.kron(
            sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)),
            sparse.eye(model.nq),
            format="csc",
        )
        cap = (np.diff(times)[:, None] * self.speed_limits(model)[None, :] - 1e-8).ravel()
        bounds = self.joint_bounds(model)
        lower, upper = np.tile(bounds[:, 0], n), np.tile(bounds[:, 1], n)
        for frame in fixed_rows or []:
            lower[frame * model.nq : (frame + 1) * model.nq] = q[frame]
            upper[frame * model.nq : (frame + 1) * model.nq] = q[frame]
        G = sparse.vstack([C, -C, D @ C, -D @ C], format="csc")
        h = np.r_[upper - b, b - lower, cap - D @ b, cap + D @ b]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 500
        settings.tol_feas = 1e-9
        solution = clarabel.DefaultSolver(
            sparse.triu(C.T @ C, format="csc"),
            np.asarray(C.T @ (b - q.ravel())).ravel(),
            G,
            h,
            [clarabel.NonnegativeConeT(len(h))],
            settings,
        ).solve()
        if str(solution.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(self.name + " coordinate projection failed: " + str(solution.status))
        return (b + C @ np.asarray(solution.x)).reshape(q.shape)

    def opening_and_jac(self, model, data, side, vadr):
        # closed/opened depend only on the spec and the joint lookup only on
        # the model; both were recomputed on every call (per frame, per side).
        cache = getattr(self, "_opening_cache", None)
        if cache is None or cache[0] is not model:
            cache = self._opening_cache = (model, {})
        if side not in cache[1]:
            indices = self.finger_indices(model, side)
            closed, opened = self._gripper_values(0.0), self._gripper_values(self.spec.gripper_max)
            pick = int(np.argmax(np.abs(opened - closed)))
            joint = next(j for j in range(model.njnt) if model.jnt_qposadr[j] == indices[pick])
            cache[1][side] = indices, pick, int(model.jnt_dofadr[joint])
        indices, pick, dof = cache[1][side]
        if not hasattr(self, "_opening_curve"):
            widths = np.linspace(0.0, self.spec.gripper_max, 257)
            commands = np.asarray([self._gripper_values(w)[pick] for w in widths])
            order = np.argsort(commands, kind="stable")
            commands, widths = commands[order], widths[order]
            unique, starts, counts = np.unique(commands, return_index=True, return_counts=True)
            self._opening_curve = unique, widths[starts + counts - 1]
        commands, widths = self._opening_curve
        command = data.qpos[indices[pick]]
        at = int(np.clip(np.searchsorted(commands, command) - 1, 0, len(commands) - 2))
        gain = (widths[at + 1] - widths[at]) / (commands[at + 1] - commands[at])
        width = np.interp(command, commands, widths)
        jac = np.zeros(model.nv)
        jac[dof] = gain
        return float(width), jac[np.asarray(vadr, int)]

    def pose_and_jac(self, model, data, side, vadr, *, jacobian=True):
        kind, ref = resolve_prefixed_ee_ref(model, self.tcp_spec, side + "_")
        if jacobian:
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        if kind == "site":
            position = data.site_xpos[ref].copy()
            rotation = data.site_xmat[ref].reshape(3, 3).copy()
            if jacobian:
                mujoco.mj_jacSite(model, data, jp, jr, ref)
            offset = np.asarray(self.tcp_spec.tcp_pos_site).copy()
            gain = np.asarray(self.tcp_spec.tcp_pos_site_width_gain)
            width, jw = self.opening_and_jac(model, data, side, np.arange(model.nv))
            offset += width * gain
            tcp_quat = self.tcp_spec.tcp_rot_site_left if side == "left" else self.tcp_spec.tcp_rot_site_right
            tcp_quat = self.tcp_spec.tcp_rot_site if tcp_quat is None else tcp_quat
        else:
            position = data.xpos[ref].copy()
            rotation = data.xmat[ref].reshape(3, 3).copy()
            if jacobian:
                mujoco.mj_jacBody(model, data, jp, jr, ref)
            offset = np.asarray(self.tcp_spec.tcp_pos_body)
            gain, jw = np.zeros(3), np.zeros(model.nv)
            tcp_quat = self.tcp_spec.tcp_rot_body
        world_offset = rotation @ offset
        if not jacobian:
            return position + world_offset, rotation @ _matrix(tcp_quat), None, None
        jp = jp - _hat(world_offset) @ jr + np.outer(rotation @ gain, jw)
        return (
            position + world_offset,
            rotation @ _matrix(tcp_quat),
            jp[:, np.asarray(vadr, int)],
            jr[:, np.asarray(vadr, int)],
        )

    def track(self, model, q):
        data = mujoco.MjData(model)
        positions, rotations = [], []
        for row in q:
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            poses = [self.pose_and_jac(model, data, s, [], jacobian=False) for s in SIDES]
            positions.append([p[0] for p in poses])
            rotations.append([p[1] for p in poses])
        return np.asarray(positions), np.asarray(rotations)

    def rotation_error(self, target, actual):
        return Rotation.from_matrix(np.asarray(target).T @ np.asarray(actual)).as_rotvec() * self.orientation_axes

    def rotation_jacobian(self, target, actual, jac):
        raw = Rotation.from_matrix(np.asarray(target).T @ np.asarray(actual)).as_rotvec()
        return self.orientation_axes[:, None] * (_log_jacobian(raw) @ np.asarray(target).T @ jac)

    def rotation_errors(self, target, actual):
        shape = np.asarray(target).shape[:-2]
        raw = (
            Rotation.from_matrix((np.asarray(target).swapaxes(-1, -2) @ actual).reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(*shape, 3)
        )
        return np.linalg.norm(raw * self.orientation_axes, axis=-1)

    def angular_metrics(self, actual, target, masks):
        if not self.orientation_axes.all():
            raw = Rotation.from_matrix((target.swapaxes(-1, -2) @ actual).reshape(-1, 3, 3)).as_rotvec()
            projected = Rotation.from_rotvec(raw * self.orientation_axes).as_matrix().reshape(actual.shape)
            actual = target @ projected
        return common_angular_metrics(actual, target, masks)

    def tool_body_names(self, model):
        key = id(model)
        if key in self._tool_cache and self._tool_cache[key][0] is model:
            return self._tool_cache[key][1]
        tools = set()
        for side in SIDES:
            kind, ref = resolve_prefixed_ee_ref(model, self.tcp_spec, side + "_")
            roots = [int(model.site_bodyid[ref]) if kind == "site" else ref]
            roots += [int(model.jnt_bodyid[model.joint(n).id]) for n in self.finger_joint_names(side)]
            chains = []
            for body in roots:
                chain = []
                while body:
                    chain.append(body)
                    body = int(model.body_parentid[body])
                chains.append(chain)
            root = next(b for b in chains[0] if all(b in chain for chain in chains))
            for body in range(1, model.nbody):
                b = body
                while b and b != root:
                    b = int(model.body_parentid[b])
                if b == root:
                    tools.add(model.body(body).name)
        self._tool_cache[key] = model, tools
        while len(self._tool_cache) > 8:
            self._tool_cache.pop(next(iter(self._tool_cache)))
        return tools

    def proximal_body_indices(self, model, side):
        roots = [model.body(self.base_body_name(side)).id]
        roots += [int(model.jnt_bodyid[model.joint(n).id]) for n in self.arm_joint_names(side)[:-2]]
        return roots

    def visible(self, model, active_sides=None):
        return hide_non_arm_geoms(model, self.spec, active_sides=active_sides)

    def allowed_contact(self, model, contact):
        names = [model.body(int(model.geom_bodyid[g])).name or "" for g in (contact.geom1, contact.geom2)]
        if not all(n.startswith(("left_", "right_")) for n in names):
            return False
        bodies = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
        if (
            bodies[0] == bodies[1]
            or model.body_parentid[bodies[0]] == bodies[1]
            or model.body_parentid[bodies[1]] == bodies[0]
        ):
            return False
        if names[0].split("_")[0] == names[1].split("_")[0] and all(n in self.tool_body_names(model) for n in names):
            return False
        return True

    def configure_search_model(self, model, qpos, output):
        import json

        report = dict(
            applied=False,
            robot_type=self.name,
            search_only=True,
            reason="native vendor collision masks retained",
            native_ccd_enabled=True,
            physical_acceptance_masks_unchanged=True,
        )
        Path(output).mkdir(parents=True, exist_ok=True)
        (Path(output) / "search_contact_mask_equivalence.json").write_text(json.dumps(report, indent=2))
        return report

    def arm_contacts(self, model, q):
        data = mujoco.MjData(model)
        bad = []
        internal = 0
        tools = self.tool_body_names(model)
        for index in range(2 * len(q) - 1):
            half = bool(index % 2)
            t = index // 2
            data.qpos[:] = 0.5 * (q[t] + q[t + 1]) if half else q[t]
            mujoco.mj_forward(model, data)
            pairs = []
            finger = False
            for contact in data.contact:
                if contact.dist >= 0:
                    continue
                names = [model.body(int(model.geom_bodyid[g])).name for g in (contact.geom1, contact.geom2)]
                same_side = names[0].split("_")[0] == names[1].split("_")[0]
                if all(n in tools for n in names) and same_side:
                    finger = True
                    continue
                if not self.allowed_contact(model, contact):
                    continue
                pairs.append(dict(bodies=names, penetration_m=-float(contact.dist)))
            if pairs:
                bad.append(dict(frame=t, midpoint=half, pairs=pairs))
            internal += int(finger and not half)
        return dict(
            arm_collision_samples=len(bad),
            arm_collisions=bad,
            internal_hand_collision_frames=internal,
            hand_contact_quality_passed=False,
            frame_and_midpoint_samples=2 * len(q) - 1,
        )

    def audit_connection(self, model, q):
        # All non-base fixed transforms must match the vendor model. No
        # free/floating tool root may be inserted downstream of an arm.
        maximum_position, maximum_rotation = 0.0, 0.0
        joint_geometry_error = 0.0
        for side in SIDES:
            for original in range(1, self.single.nbody):
                name = self.single.body(original).name
                if not name or name == self.spec.base_body:
                    continue
                index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side + "_" + name)
                if index < 0:
                    continue
                maximum_position = max(
                    maximum_position, float(np.linalg.norm(model.body_pos[index] - self.single.body_pos[original]))
                )
                maximum_rotation = max(
                    maximum_rotation,
                    float(np.linalg.norm(_matrix(model.body_quat[index]) - _matrix(self.single.body_quat[original]))),
                )
            for original in range(self.single.njnt):
                name = self.single.joint(original).name
                if not name:
                    continue
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, side + "_" + name)
                if joint < 0:
                    continue
                joint_geometry_error = max(
                    joint_geometry_error,
                    float(np.linalg.norm(model.jnt_axis[joint] - self.single.jnt_axis[original])),
                    float(np.linalg.norm(model.jnt_pos[joint] - self.single.jnt_pos[original])),
                )
        coupling = self.coupling_error(model, q)
        data = mujoco.MjData(model)
        equality_error = 0.0
        flags = int(model.opt.disableflags)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        try:
            for row in q:
                data.qpos[:] = row
                mujoco.mj_forward(model, data)
                error = np.abs(data.efc_pos[np.asarray(data.efc_type) == mujoco.mjtConstraint.mjCNSTR_EQUALITY])
                equality_error = max(equality_error, float(error.max(initial=0.0)))
        finally:
            model.opt.disableflags = flags
        # The native Robotiq geometric loop has a sub-0.1 mm model/calibration
        # residual. Evaluate it independently in addition to motor coupling.
        passed = (
            maximum_position < 1e-8
            and maximum_rotation < 1e-8
            and joint_geometry_error < 1e-8
            and coupling < 1e-8
            and equality_error <= 1e-4
        )
        if not passed:
            raise ValueError(
                dict(
                    robot=self.name,
                    mount_position_error=maximum_position,
                    mount_rotation_error=maximum_rotation,
                    joint_geometry_error=joint_geometry_error,
                    coupling_error=coupling,
                    native_equality_error=equality_error,
                )
            )
        return dict(
            passed=passed,
            native_mount_preserved=True,
            no_free_tool_root=True,
            root_position_error_max_m=maximum_position,
            root_rotation_error_max=maximum_rotation,
            coupling_residual_max_m=coupling,
            source_frames=len(q),
            native_equality_residual_max=equality_error,
            native_equality_tolerance=1e-4,
            native_joint_geometry_max_error=joint_geometry_error,
        )

    def view_constraints(self, *args, **kwargs):
        from .view import ViewConstraints

        return ViewConstraints(*args, model_backend=self, **kwargs)


@lru_cache(maxsize=32)
def _backend(name):
    return MorphologyBackend(name)


def get_backend(value=None):
    if isinstance(value, MorphologyBackend):
        return value
    if value is None or not isinstance(value, str):
        value = "panda"
    for suffix in ("_parallel_gripper_shared_independent_commands", "_parallel_gripper_shared"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return _backend(value)

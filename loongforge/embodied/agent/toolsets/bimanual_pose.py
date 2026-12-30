# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Bimanual world-frame grasp-point toolset for dual-arm embodiments (e.g. RoboDojo ARX X5).

Aligns with RoboDojo's official direct-EEF agent surface (``GPT_6_Astra_Direct_EEF``):
- Single motion/gripper tool ``move_eef(targets, note)`` with flat 14-dimension names
  matching the observation text 1:1.
- Only ``give_up`` (no ``finish``/``done``) so the model cannot forfeit an episode via a
  hallucinated completion; the benchmark evaluator terminates immediately upon success.
- RGB-only by default; when ``enable_depth=True`` and the embodiment provides metric
  depth and calibration, ``pixel_to_world`` is also exposed.
"""

from __future__ import annotations

from dataclasses import replace
from numbers import Real
from typing import Annotated, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import Field

from loongforge.embodied.agent.core import perception
from loongforge.embodied.agent.core.depth_estimator import (
    DepthEstimatorClient,
    DepthEstimatorUnavailable,
    fov_x_from_intrinsic,
)
from loongforge.embodied.agent.core.embodiment import BimanualEmbodiment
from loongforge.embodied.agent.core.segmenter import Instance, SegmenterClient, SegmenterUnavailable
from loongforge.embodied.agent.core.tool import collect_tools, tool
from loongforge.embodied.agent.core.types import ArmTarget, CameraFrame, MoveResult, Obs, ToolResult
from loongforge.embodied.agent.embodiments.robodojo import pose as rd_pose
from loongforge.embodied.agent.embodiments.robodojo.recipes import load_task_recipe

Pixel = Annotated[List[int], Field(min_length=2, max_length=2)]

DELTA_TO_ABS_AXIS: Dict[str, str] = {
    "dx": "x",
    "dy": "y",
    "dz": "z",
    "dpitch_deg": "pitch_deg",
    "droll_deg": "roll_deg",
    "dyaw_deg": "yaw_deg",
}


def canonical_target_axis(label: str) -> Tuple[str, str, bool]:
    """Map a ``move_eef`` target key to ``(arm, physical_axis, is_delta)``."""
    arm, sep, axis = str(label).partition("_")
    if not sep:
        return "", str(label), False
    if axis in DELTA_TO_ABS_AXIS:
        return arm, DELTA_TO_ABS_AXIS[axis], True
    return arm, axis, False

SYSTEM_PROMPT = """You control a dual-arm robot embodiment (`robodojo-arx-x5`) through tools to complete a manipulation task.

## HOW TO ACT

- You receive RGB camera images, the current world-frame grasp-point state of both arms in the exact 14 dimensions `move_eef` takes, read-only arm joint angles, and a task instruction.
- Respond with one tool call per turn. Call `move_eef` with a `targets` dict naming only the dimensions you want to change (unnamed pose dimensions hold their current value; gripper values stay latched at your last command). For lifts, pushes, or fine adjustments, you can use relative delta keys (`left_dx`, `left_dy`, `left_dz`, `left_dpitch_deg`, `left_droll_deg`, `left_dyaw_deg`, and `right_*` equivalents) instead of computing absolute coordinates manually; do not pass both an absolute and a relative key for the same arm and axis in one call (use `ground_offset` instead of `x/y/z` or `dx/dy/dz` on `ground_arm`).
- Valid dimension names: {labels}.
- Per-dimension bounds: {bounds}.
- Positions are metres; orientation angles (`pitch_deg`, `roll_deg`, `yaw_deg`) are degrees relative to a straight-down grasp (all zeros = straight down). Gripper is 0.0 (closed) to 1.0 (open).
- Naming dimensions for both arms moves them simultaneously along time-aligned paths. A gripper value named alongside a pose moves the jaw only after the arm arrives, so naming both in one call is a safe way to grasp or release at a pose.
- {perception_note}
- After each accepted motion you receive fresh camera frames, the updated state, remaining env steps, and a measured arrival check. A partial_arrival means a 50% midpoint fallback (gripper held unchanged) or a shortfall from the planned joint target consistent with physical contact (gripper command still runs).
- Steps are spent proportionally to joint travel, not per turn, so small corrections are cheap and long reaches are expensive.
- There is no "done" button: the environment detects success automatically as soon as the task (including returning home, when required) is satisfied. Only call `give_up` if the task is genuinely unrecoverable.

## ENVIRONMENT

{environment}

## TASK

{instruction}"""


def bimanual_pose_summary(obs: Obs) -> Dict[str, Any]:
    """Structured dual-arm grasp-point state (used for JSON transcripts and logs)."""
    flat: Dict[str, Any] = {}
    joints: Dict[str, float] = {}
    for arm, state in obs.arms.items():
        pitch, roll, yaw = rd_pose.quat_xyzw_to_angles(state.eef_quat)
        gripper = state.gripper_open if state.gripper_open is not None else state.gripper_gap
        flat[f"{arm}_x"] = round(float(state.eef_pos[0]), 4)
        flat[f"{arm}_y"] = round(float(state.eef_pos[1]), 4)
        flat[f"{arm}_z"] = round(float(state.eef_pos[2]), 4)
        flat[f"{arm}_pitch_deg"] = round(float(pitch), 1)
        flat[f"{arm}_roll_deg"] = round(float(roll), 1)
        flat[f"{arm}_yaw_deg"] = round(float(yaw), 1)
        flat[f"{arm}_gripper"] = round(float(gripper), 2)
        if state.joint_pos is not None:
            for idx, val in enumerate(state.joint_pos, start=1):
                joints[f"{arm}_joint{idx}"] = round(float(val), 4)
    return {
        "state": flat,
        "joints_rad": joints,
        "steps_used": obs.steps,
        "steps_left": obs.remaining_steps,
        "task_success": obs.success,
    }


def format_bimanual_state_text(obs: Obs, arrival_text: Optional[str] = None) -> str:
    """Render flat 1:1 aligned dimension text matching ``move_eef`` parameter names."""
    lines = [
        "World-frame grasp-point state, named as move_eef takes them "
        "(metres; degrees from the straight-down reference):"
    ]
    joints_lines: List[str] = []
    for arm, state in obs.arms.items():
        pitch, roll, yaw = rd_pose.quat_xyzw_to_angles(state.eef_quat)
        gripper = state.gripper_open if state.gripper_open is not None else state.gripper_gap
        lines.append(f"{arm}_x={float(state.eef_pos[0]):.4f}")
        lines.append(f"{arm}_y={float(state.eef_pos[1]):.4f}")
        lines.append(f"{arm}_z={float(state.eef_pos[2]):.4f}")
        lines.append(f"{arm}_pitch_deg={float(pitch):.1f}")
        lines.append(f"{arm}_roll_deg={float(roll):.1f}")
        lines.append(f"{arm}_yaw_deg={float(yaw):.1f}")
        lines.append(f"{arm}_gripper={float(gripper):.2f}")
        if state.joint_pos is not None:
            for idx, val in enumerate(state.joint_pos, start=1):
                joints_lines.append(f"{arm}_joint{idx}={float(val):.4f}")
    if joints_lines:
        lines.append("Arm joint angles, radians, for context; not commandable:")
        lines.extend(joints_lines)
    lines.append(f"Env steps remaining before the episode ends: {obs.remaining_steps} (used: {obs.steps})")
    if arrival_text:
        lines.append(arrival_text)
    return "\n".join(lines)


DEFAULT_MONOCULAR_DEPTH_CAMERAS: Tuple[str, ...] = ("cam_head",)


class BimanualPoseToolset:
    """Dual-arm grasp-point tools for one episode."""

    def __init__(
        self,
        embodiment: BimanualEmbodiment,
        obs: Obs,
        *,
        enable_depth: bool = False,
        task_name: Optional[str] = None,
        segmenter: Optional[SegmenterClient] = None,
        depth_estimator: Optional[DepthEstimatorClient] = None,
        align_monocular_depth: bool = True,
        expose_pixel_to_world: bool = False,
        monocular_depth_cameras: Optional[Sequence[str]] = DEFAULT_MONOCULAR_DEPTH_CAMERAS,
        max_consecutive_empty_locate: int = 0,
    ) -> None:
        self.embodiment = embodiment
        self.obs = obs
        self.enable_depth = bool(enable_depth)
        self.task_name = task_name or getattr(embodiment, "task_name", None)
        self.segmenter = segmenter
        self.depth_estimator = depth_estimator
        self.align_monocular_depth = bool(align_monocular_depth)
        self.expose_pixel_to_world = bool(expose_pixel_to_world)
        self.monocular_depth_cameras: Optional[Tuple[str, ...]] = (
            None if monocular_depth_cameras is None else tuple(monocular_depth_cameras)
        )
        self._segment_cache: Dict[Any, Any] = {}
        self._depth_cache: Dict[Any, Any] = {}
        self._locate_obs_steps: Optional[int] = None
        self._empty_locate_streak_on_obs: int = 0
        self._max_consecutive_empty_locate: int = int(max_consecutive_empty_locate)
        self.finished: Optional[str] = None
        self._give_up_warned = False
        self._arms = tuple(getattr(embodiment, "arms", rd_pose.ARMS))
        self._valid_labels = set(rd_pose.dimension_labels(self._arms))
        self._pending_arrival_text: Optional[str] = None

    def system_prompt(self) -> str:
        """System prompt with embodiment facts, dimension bounds, task instruction and optional task recipe."""
        notes = getattr(self.embodiment, "environment_notes", "")
        instruction = self.obs.detailed_instruction or self.obs.instruction
        if self.segmenter is not None:
            perception_note = (
                "When using direct `move_eef`, prefer 1-step grounded reaching via `move_eef(ground_arm=..., "
                "ground_query=..., ground_offset=[dx, dy, dz], targets={...})` (e.g. `ground_offset=[0, 0, 0.08]` "
                "for pre-grasp) instead of calling `locate` and manually adding coordinates. "
                "When computing a direct `move_eef` target on a tabletop object, you can call "
                '`locate(text, camera="cam_head", second_camera=None)` (0 env steps) with a short '
                '1-3 word noun phrase (e.g. "blue block", "shovel") to measure its 3D world '
                "coordinates in metres instead of guessing from RGB; pass `second_camera` only for "
                "stacked or elevated tabletop objects (within ~0.30 m above the table, never for an "
                "object held high in the air). If `locate` returns empty `found` or a table-sized box "
                "(> 0.5 m), retry at most once with a simpler noun, then act without further `locate` "
                "calls. Re-measure after an object moves."
            )
            if self.enable_depth:
                perception_note += (
                    " Single-camera `locate` uses metric depth when available; `pixel_to_world` is "
                    "also available for [row, col] surface pixels."
                )
            elif self.depth_estimator is not None:
                p2w_clause = (
                    "; `pixel_to_world` is also available for [row, col] surface pixels"
                    if self.expose_pixel_to_world
                    else ""
                )
                cam_desc = (
                    ", ".join(f'`"{c}"`' for c in self.monocular_depth_cameras)
                    if self.monocular_depth_cameras is not None
                    else "any camera"
                )
                wrist_clause = (
                    " Single-camera queries on other (wrist) cameras stay on table-plane RGB."
                    if self.monocular_depth_cameras is not None
                    else ""
                )
                perception_note += (
                    f" Single-camera `locate` on {cam_desc} and `move_eef(ground_query=...)` use "
                    f"calibrated monocular metric depth from RGB as an approximate (~1-2 cm) 3D "
                    f"estimate{p2w_clause}.{wrist_clause} Because monocular depth is coarse, keep "
                    "passing `second_camera` to `locate` for exact millimeter-accurate two-view "
                    "triangulation (`two_view_rgb`, verified by `gap_mm`) whenever precision "
                    "alignment is needed (small fasteners/parts, narrow slots, tight stacking or pouring)."
                )
        elif self.enable_depth or self.depth_estimator is not None:
            perception_note = (
                "To locate a visible surface point in 3D, pick [row, col] pixels in any camera frame "
                "and call `pixel_to_world`."
            )
        else:
            perception_note = (
                "Cartesian targets must be estimated from RGB camera images and proprioception; "
                "no depth or world-coordinate query is available."
            )
        prompt = (
            SYSTEM_PROMPT.replace("{environment}", notes)
            .replace("{labels}", ", ".join(rd_pose.dimension_labels(self._arms)))
            .replace("{bounds}", rd_pose.bounds_summary(self._arms))
            .replace("{perception_note}", perception_note)
            .replace("{instruction}", instruction)
        )
        recipe = load_task_recipe(
            self.task_name,
            robodojo_root=getattr(self.embodiment, "robodojo_root", None),
        )
        if recipe:
            prompt = f"{prompt}\n\n## TASK RECIPE\n\n{recipe}"
        return prompt

    def state_summary(self, obs: Obs) -> Dict[str, Any]:
        """Structured state summary."""
        return bimanual_pose_summary(obs)

    def format_state_text(self, obs: Obs) -> str:
        """Plain-text state block with one-shot arrival check for the user frame message."""
        arrival, self._pending_arrival_text = self._pending_arrival_text, None
        return format_bimanual_state_text(obs, arrival_text=arrival)

    def tools(self):
        """Tools bound to this episode, with perception enabled only when configured."""
        show_p2w = self.enable_depth or (
            self.depth_estimator is not None and (self.expose_pixel_to_world or self.segmenter is None)
        )
        return [
            t for t in collect_tools(self)
            if (t.name != "pixel_to_world" or show_p2w)
            and (t.name != "locate" or self.segmenter is not None)
        ]

    def _camera_model(self, camera: str) -> Tuple[np.ndarray, np.ndarray]:
        frame = self.obs.cameras[camera]
        if frame.intrinsic is not None and frame.cam2world is not None:
            return frame.intrinsic, frame.cam2world
        cal = getattr(self.embodiment, "camera_model", None)
        model = cal(camera, self.obs) if cal is not None else None
        if model is None:
            raise ValueError(f"no camera model for {camera!r}")
        return model

    def _table_z(self) -> float:
        table_z = getattr(self.embodiment, "table_z", None)
        if table_z is None:
            raise ValueError("the table height is unknown for this embodiment")
        return float(table_z)

    def _monocular_depth_allowed(self, camera: str) -> bool:
        return self.depth_estimator is not None and (
            self.monocular_depth_cameras is None or camera in self.monocular_depth_cameras
        )

    def _frame_with_depth(
        self, camera: str
    ) -> Tuple[Optional[CameraFrame], str, Optional[float], Optional[str]]:
        """Return ``(frame_with_depth, mode, scale, error)`` using native depth or monocular depth."""
        frame = self.obs.cameras[camera]
        if frame.depth is not None:
            return frame, "depth", None, None
        if not self._monocular_depth_allowed(camera):
            return None, "table_plane_rgb", None, None
        if self._depth_cache.get("obs") is not self.obs:
            self._depth_cache = {"obs": self.obs}
        if camera in self._depth_cache:
            return self._depth_cache[camera]
        try:
            intrinsic, cam2world = self._camera_model(camera)
        except ValueError as exc:
            return None, "table_plane_rgb", None, str(exc)
        table_z = getattr(self.embodiment, "table_z", None) if self.align_monocular_depth else None
        if self.align_monocular_depth and table_z is None:
            entry = (None, "table_plane_rgb", None, None)
            self._depth_cache[camera] = entry
            return entry
        fov_x = fov_x_from_intrinsic(intrinsic, int(frame.rgb.shape[1]))
        try:
            raw_depth = self.depth_estimator.estimate(frame.rgb, fov_x=fov_x)
        except DepthEstimatorUnavailable as exc:
            return None, "table_plane_rgb", None, f"monocular depth service unavailable: {exc}"
        depth = raw_depth
        scale: Optional[float] = None
        if self.align_monocular_depth:
            aligned, s, applied = perception.align_depth_to_table(
                raw_depth, intrinsic, cam2world, float(table_z)
            )
            if not applied:
                entry = (None, "table_plane_rgb", None, None)
                self._depth_cache[camera] = entry
                return entry
            depth = aligned
            scale = s
        enriched = replace(frame, depth=depth, intrinsic=intrinsic, cam2world=cam2world)
        entry = (enriched, "monocular_depth", scale, None)
        self._depth_cache[camera] = entry
        return entry

    def _segment_cached(self, query: str, camera: str, threshold: float) -> List[Instance] | Dict[str, str]:
        if self._segment_cache.get("obs") is not self.obs:
            self._segment_cache = {"obs": self.obs}
        key = (query, camera, threshold)
        if key not in self._segment_cache:
            try:
                self._segment_cache[key] = self.segmenter.segment(
                    self.obs.cameras[camera].rgb, query, threshold=threshold
                )
            except SegmenterUnavailable as exc:
                return {"error": f"segmentation service unavailable: {exc}"}
        return self._segment_cache[key]

    @tool
    def locate(
        self,
        text: str,
        camera: str = "cam_head",
        second_camera: Optional[str] = None,
        object_height_m: Optional[float] = None,
        threshold: float = 0.3,
    ) -> ToolResult:
        """Measure visible tabletop objects in metres in move_eef's world frame (0 env steps).

        Use only before planning a direct move_eef target, with a short 1-3 word visual noun
        phrase (e.g. "blue block", "shovel"). If `found` is empty, retry at most once with a
        simpler noun and then act directly; do not chain repeated `locate` queries.

        Args:
            text: Short visual noun phrase for SAM3, e.g. "red block" or "dustbin".
            camera: Camera that sees the object.
            second_camera: Second camera for millimeter-accurate two-view RGB triangulation (returns gap_mm); use for precision alignment (small parts, narrow slots, fasteners) or stacked/elevated tabletop objects (up to ~0.30 m above table), even when monocular depth is enabled.
            object_height_m: Optional height above the table (metres) for single-view RGB measurement.
            threshold: Minimum segmentation confidence, finite and in (0, 1].
        """
        if text is not None and not isinstance(text, str):
            return ToolResult({"error": "text must be a nonempty string"})
        query = (text or "").strip()
        if not query:
            return ToolResult({"error": "text must be a nonempty string"})
        if (
            isinstance(threshold, bool) or not isinstance(threshold, Real)
            or not np.isfinite(threshold) or not 0.0 < threshold <= 1.0
        ):
            return ToolResult({"error": "threshold must be finite and in (0, 1]"})
        if object_height_m is not None and (
            isinstance(object_height_m, bool) or not isinstance(object_height_m, Real)
            or not np.isfinite(object_height_m) or object_height_m < 0.0
        ):
            return ToolResult({"error": "object_height_m must be a finite nonnegative number"})
        for cam in [camera] + ([] if second_camera is None else [second_camera]):
            if not isinstance(cam, str) or cam not in self.obs.cameras:
                return ToolResult({"error": f"unknown camera {cam!r}", "cameras": list(self.obs.cameras)})
        if second_camera == camera:
            return ToolResult({"error": "second_camera must differ from camera"})
        if self.segmenter is None:
            return ToolResult({"error": "segmentation service is not configured"})
        if self._locate_obs_steps != self.obs.steps:
            self._locate_obs_steps = self.obs.steps
            self._empty_locate_streak_on_obs = 0
        if (
            self._max_consecutive_empty_locate > 0
            and self._empty_locate_streak_on_obs >= self._max_consecutive_empty_locate
        ):
            return ToolResult({
                "error": "locate_empty_limit_reached",
                "message": (
                    f"Already received {self._empty_locate_streak_on_obs} consecutive empty locate results "
                    "on the current observation; execute move_eef (with relative deltas or explicit targets)"
                    + (" or vla_act now." if hasattr(self, "vla_act") else " now.")
                ),
            })

        if second_camera is not None:
            try:
                model_a = self._camera_model(camera)
                model_b = self._camera_model(second_camera)
                table_z = self._table_z()
            except ValueError as exc:
                return ToolResult({"error": str(exc)})
            first = self._segment_cached(query, camera, float(threshold))
            if isinstance(first, dict):
                return ToolResult(first)
            second = self._segment_cached(query, second_camera, float(threshold))
            if isinstance(second, dict):
                return ToolResult(second)
            matched = perception.measure_masks_two_views(
                [i.mask for i in first], model_a, [i.mask for i in second], model_b, table_z
            )
            found_two = [
                {
                    "score": round(first[item["index_a"]].score, 3),
                    **{key: item[key] for key in ("center", "top_z", "size", "height", "gap_mm")},
                }
                for item in matched
            ]
            self._empty_locate_streak_on_obs = (
                self._empty_locate_streak_on_obs + 1 if not found_two else 0
            )
            return ToolResult({
                "query": query,
                "mode": "two_view_rgb",
                "cameras": [camera, second_camera],
                "found": found_two,
            })

        depth_frame, mode, depth_scale, depth_err = self._frame_with_depth(camera)
        if depth_err is not None:
            return ToolResult({"error": depth_err})
        model_a = None
        table_z = None
        if depth_frame is None:
            try:
                model_a = self._camera_model(camera)
                table_z = self._table_z()
            except ValueError as exc:
                return ToolResult({"error": str(exc)})

        first = self._segment_cached(query, camera, float(threshold))
        if isinstance(first, dict):
            return ToolResult(first)

        found = []
        for inst in first:
            if depth_frame is not None:
                measured = perception.measure_mask(depth_frame, inst.mask)
            else:
                measured = perception.measure_mask_on_table(
                    inst.mask, *model_a, table_z,
                    None if object_height_m is None else float(object_height_m),
                )
            if measured is not None:
                found.append({
                    "score": round(inst.score, 3),
                    **{key: measured[key] for key in ("center", "top_z", "size")},
                })
        self._empty_locate_streak_on_obs = (
            self._empty_locate_streak_on_obs + 1 if not found else 0
        )
        payload: Dict[str, Any] = {
            "query": query,
            "mode": mode,
            "camera": camera,
            "found": found,
        }
        if depth_scale is not None:
            payload["depth_scale"] = depth_scale
        elif mode == "table_plane_rgb" and self._monocular_depth_allowed(camera) and self.align_monocular_depth:
            payload["depth_calibrated"] = False
        return ToolResult(payload)

    def _after_motion(
        self, result: MoveResult, requested: Dict[str, Tuple[np.ndarray, np.ndarray]]
    ) -> ToolResult:
        self.obs = self.embodiment.observe(depth=self.enable_depth)
        if result.outcome == "refused":
            self._pending_arrival_text = None
            return ToolResult(
                {
                    "outcome": "refused",
                    "executed_steps": 0,
                    "message": result.message or "motion refused; robot did not move",
                }
            )

        arrival_parts: List[str] = []
        arrival_map: Dict[str, Dict[str, float]] = {}
        for arm, (wanted_pos, wanted_quat) in sorted(requested.items()):
            if arm not in self.obs.arms:
                continue
            cur = self.obs.arms[arm]
            measured = result.arrival_error.get(arm)
            if measured is None:
                measured = {
                    "pos_error_mm": float(np.linalg.norm(cur.eef_pos - wanted_pos)) * 1000.0,
                    "ori_error_deg": rd_pose.orientation_error_deg(cur.eef_quat, wanted_quat),
                }
            arrival_map[arm] = measured
            pos_mm = measured["pos_error_mm"]
            ori_deg = measured["ori_error_deg"]
            arrival_parts.append(f"{arm} {pos_mm:.0f} mm and {ori_deg:.1f} deg away")
        gripper_state: Dict[str, Dict[str, float]] = {}
        for arm, command in sorted(result.gripper_commands.items()):
            state = self.obs.arms[arm]
            opening = state.gripper_open if state.gripper_open is not None else state.gripper_gap
            commanded = round(command, 3)
            measured = round(float(opening), 3)
            gripper_state[arm] = {"commanded": commanded, "measured": measured}
            arrival_parts.append(f"{arm} gripper commanded {commanded:.3f}, measured {measured:.3f}")
        self._pending_arrival_text = (
            "Previous move_eef feedback. " + ". ".join(arrival_parts) + "."
            if arrival_parts
            else None
        )

        payload: Dict[str, Any] = {
            "outcome": result.outcome,
            "executed_steps": result.executed,
            "steps_used": self.obs.steps,
            "steps_left": self.obs.remaining_steps,
            "task_success": self.obs.success,
        }
        if arrival_map:
            payload["arrival_error"] = arrival_map
        if gripper_state:
            payload["gripper_state"] = gripper_state
        if result.message:
            payload["message"] = result.message
        return ToolResult(payload)

    def _ground_target_xyz(
        self, query: str, camera: str, offset: Optional[List[float]]
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        if self.segmenter is None:
            return None, {"outcome": "localization_failed", "executed_steps": 0, "message": "segmentation service is not configured"}
        if camera not in self.obs.cameras:
            return None, {"outcome": "localization_failed", "executed_steps": 0, "message": f"unknown camera {camera!r}"}
        depth_frame, mode, depth_scale, depth_err = self._frame_with_depth(camera)
        if depth_err is not None:
            return None, {"outcome": "localization_failed", "executed_steps": 0, "error": depth_err}
        try:
            model_a = self._camera_model(camera) if depth_frame is None else None
            table_z = self._table_z() if depth_frame is None else None
        except ValueError as exc:
            return None, {"outcome": "localization_failed", "executed_steps": 0, "message": str(exc)}
        instances = self._segment_cached(query.strip(), camera, 0.3)
        if isinstance(instances, dict):
            return None, {"outcome": "localization_failed", "executed_steps": 0, **instances}
        measured_list = []
        for inst in instances:
            if depth_frame is not None:
                m = perception.measure_mask(depth_frame, inst.mask)
            else:
                m = perception.measure_mask_on_table(inst.mask, *model_a, table_z, None)
            if m is not None:
                measured_list.append((inst.score, m))
        if not measured_list:
            return None, {
                "outcome": "localization_failed",
                "executed_steps": 0,
                "query": query,
                "message": f"Target {query!r} not found; retry with a simpler noun or use relative delta targets.",
            }
        non_table = [x for x in measured_list if max(x[1]["size"][:2]) <= 0.5]
        pool = sorted(non_table or measured_list, key=lambda x: x[0], reverse=True)
        _, best = pool[0]
        off = np.zeros(3, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
        if off.shape != (3,) or not np.all(np.isfinite(off)):
            return None, {"error": "ground_offset must be a 3-element finite [dx, dy, dz] list"}
        meta: Dict[str, Any] = {
            "matches": len(pool),
            "selected_center": [round(float(v), 4) for v in best["center"]],
        }
        if mode == "monocular_depth":
            meta["mode"] = mode
            if depth_scale is not None:
                meta["depth_scale"] = depth_scale
        elif self._monocular_depth_allowed(camera) and self.align_monocular_depth:
            meta["depth_calibrated"] = False
        if len(pool) > 1:
            meta["candidates"] = [
                {"score": round(float(sc), 3), "center": [round(float(v), 4) for v in m["center"]]}
                for sc, m in pool[:4]
            ]
            meta["note"] = "Multiple matches found; moved to highest-score match. Call locate() if you need a specific other instance."
        return np.asarray(best["center"], dtype=np.float64) + off, meta

    @tool(advances=True)
    def move_eef(
        self,
        targets: Optional[Dict[str, float]] = None,
        note: str = "",
        ground_arm: Optional[str] = None,
        ground_query: Optional[str] = None,
        ground_offset: Optional[List[float]] = None,
        ground_camera: str = "cam_head",
    ) -> ToolResult:
        """Move one or both arms using absolute targets, relative deltas, and/or 1-step semantic grounding.

        Mixed-coordinate rules:
            - Different axes may freely mix absolute and relative keys (e.g. ``left_x`` with ``left_dz``).
            - Specifying both an absolute key and a relative delta key for the same arm and physical axis
              (e.g. ``left_z`` and ``left_dz``) is rejected before execution regardless of key order.
            - When ``ground_arm`` / ``ground_query`` is provided, grounded reaching owns ``(x, y, z)`` of
              ``ground_arm``; passing explicit ``x/y/z`` or ``dx/dy/dz`` for ``ground_arm`` in ``targets``
              is rejected (use ``ground_offset`` instead). Orientation, gripper, and the other arm may be
              combined freely in ``targets``.

        Args:
            targets: Optional map of dimension to value. Supports absolute keys (e.g. left_x, left_z,
                left_yaw_deg, left_gripper, right_y) AND relative delta keys (left_dx, left_dy, left_dz,
                left_dpitch_deg, left_droll_deg, left_dyaw_deg, and right_* equivalents).
            note: Optional brief observation/intent note.
            ground_arm: Arm ("left" or "right") for 1-step semantic grounded reaching (requires ground_query).
            ground_query: Short 1-3 word noun phrase resolved via SAM3 into a 3D target for ground_arm.
            ground_offset: Optional [dx, dy, dz] metres offset added to grounded object center (default [0, 0, 0.08]).
            ground_camera: Camera view for ground_query (default "cam_head").
        """
        del note
        targets = dict(targets) if targets is not None else {}
        use_grounding = ground_query is not None or ground_arm is not None
        if use_grounding:
            if not ground_query or not isinstance(ground_query, str) or not ground_query.strip():
                return ToolResult({"error": "ground_query must be a nonempty noun phrase when using grounded reaching"})
            if ground_arm not in self._arms:
                return ToolResult({"error": f"ground_arm must be one of {list(self._arms)}, got {ground_arm!r}"})

        if not targets and not use_grounding:
            return ToolResult({"error": "targets or ground_query must specify at least one motion"})

        # Validate all targets and check physical-axis conflicts before running grounding or motion.
        parsed_targets: List[Tuple[str, str, bool, float, str]] = []
        seen_axes: Dict[Tuple[str, str], str] = {}
        for label, raw_val in targets.items():
            if isinstance(raw_val, bool) or not isinstance(raw_val, Real):
                return ToolResult({"error": f"{label} must be a finite number, got {raw_val!r}"})
            val = float(raw_val)
            if not np.isfinite(val):
                return ToolResult({"error": f"{label} must be finite"})
            arm, phys_axis, is_delta = canonical_target_axis(label)
            if is_delta:
                if arm not in self._arms:
                    return ToolResult(
                        {
                            "error": f"unknown dimension {label!r}",
                            "valid_dimensions": list(rd_pose.dimension_labels(self._arms)),
                        }
                    )
            else:
                if label not in self._valid_labels:
                    return ToolResult(
                        {
                            "error": f"unknown dimension {label!r}",
                            "valid_dimensions": list(rd_pose.dimension_labels(self._arms)),
                        }
                    )
                lo, hi = rd_pose.dimension_bounds(label)
                if not (lo <= val <= hi):
                    return ToolResult({"error": f"{label}={val} out of bounds [{lo}, {hi}]"})
            axis_key = (arm, phys_axis)
            if axis_key in seen_axes:
                first_label, second_label = sorted((seen_axes[axis_key], label))
                return ToolResult(
                    {
                        "error": (
                            f"conflicting targets on {arm}_{phys_axis}: "
                            f"cannot specify both {first_label!r} and {second_label!r} in one call"
                        )
                    }
                )
            if use_grounding and arm == ground_arm and phys_axis in ("x", "y", "z"):
                return ToolResult(
                    {
                        "error": (
                            f"conflicting targets on {arm}_{phys_axis}: "
                            f"cannot combine grounded reaching with {label!r}; use ground_offset instead"
                        )
                    }
                )
            seen_axes[axis_key] = label
            parsed_targets.append((arm, phys_axis, is_delta, val, label))

        by_arm: Dict[str, Dict[str, float]] = {}
        ground_meta: Optional[Dict[str, Any]] = None
        if use_grounding:
            eff_offset = [0.0, 0.0, 0.08] if ground_offset is None else ground_offset
            xyz, err_or_meta = self._ground_target_xyz(ground_query, ground_camera, eff_offset)
            if xyz is None:
                return ToolResult(err_or_meta)
            ground_meta = err_or_meta
            for axis, coord in zip(("x", "y", "z"), xyz):
                lo, hi = rd_pose.dimension_bounds(f"{ground_arm}_{axis}")
                by_arm.setdefault(ground_arm, {})[axis] = float(np.clip(coord, lo, hi))

        for arm, phys_axis, is_delta, val, label in parsed_targets:
            if is_delta:
                abs_label = f"{arm}_{phys_axis}"
                cur = self.obs.arms[arm]
                cur_pitch, cur_roll, cur_yaw = rd_pose.quat_xyzw_to_angles(cur.eef_quat)
                cur_map = {
                    "x": float(cur.eef_pos[0]), "y": float(cur.eef_pos[1]), "z": float(cur.eef_pos[2]),
                    "pitch_deg": float(cur_pitch), "roll_deg": float(cur_roll), "yaw_deg": float(cur_yaw),
                }
                lo, hi = rd_pose.dimension_bounds(abs_label)
                by_arm.setdefault(arm, {})[phys_axis] = float(np.clip(cur_map[phys_axis] + val, lo, hi))
            else:
                by_arm.setdefault(arm, {})[phys_axis] = val

        arm_targets: Dict[str, ArmTarget] = {}
        requested_poses: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for arm, overrides in by_arm.items():
            cur = self.obs.arms[arm]
            has_pose = any(k != "gripper" for k in overrides)
            pos = None
            quat = None
            if has_pose:
                cur_pitch, cur_roll, cur_yaw = rd_pose.quat_xyzw_to_angles(cur.eef_quat)
                pos = np.array(
                    [
                        overrides.get("x", float(cur.eef_pos[0])),
                        overrides.get("y", float(cur.eef_pos[1])),
                        overrides.get("z", float(cur.eef_pos[2])),
                    ],
                    dtype=np.float64,
                )
                quat = rd_pose.angles_to_quat_xyzw(
                    overrides.get("pitch_deg", cur_pitch),
                    overrides.get("roll_deg", cur_roll),
                    overrides.get("yaw_deg", cur_yaw),
                )
                requested_poses[arm] = (pos, quat)
            gripper = overrides.get("gripper")
            arm_targets[arm] = ArmTarget(pos=pos, quat=quat, gripper=gripper)

        result = self.embodiment.move_arms(arm_targets)
        res = self._after_motion(result, requested_poses)
        if ground_meta is not None and isinstance(res.data, dict):
            res.data["grounded"] = ground_meta
        return res

    @tool
    def pixel_to_world(self, camera: str, pixels: List[Pixel]) -> ToolResult:
        """World points of [row, col] pixels in the latest frame of a camera.

        Args:
            camera: Camera name, as labelled on the frames.
            pixels: Up to 16 pixels as [row, col]; row 0 is the top of the image.
        """
        if camera not in self.obs.cameras:
            return ToolResult({"error": f"unknown camera {camera!r}", "cameras": list(self.obs.cameras)})
        if len(pixels) > 16:
            return ToolResult({"error": "at most 16 pixels per call"})
        depth_frame, mode, depth_scale, depth_err = self._frame_with_depth(camera)
        if depth_err is not None:
            return ToolResult({"error": depth_err})
        target_frame = depth_frame if depth_frame is not None else self.obs.cameras[camera]
        if target_frame.depth is None:
            if self.depth_estimator is not None and not self._monocular_depth_allowed(camera):
                allowed = list(self.monocular_depth_cameras or ())
                return ToolResult(
                    {
                        "error": (
                            f"monocular depth is disabled on camera {camera!r}; "
                            f"retry with an enabled camera {allowed}"
                        ),
                        "depth_calibrated": False,
                    }
                )
            return ToolResult(
                {
                    "error": (
                        "monocular depth unavailable on this view: tabletop not visible for calibration; "
                        "retry with camera='cam_head'"
                    ),
                    "depth_calibrated": False,
                }
            )
        points = perception.pixel_to_world(target_frame, pixels)
        payload: Dict[str, Any] = {"points": [{"pixel": p, "xyz": xyz} for p, xyz in zip(pixels, points)]}
        if mode == "monocular_depth":
            payload["mode"] = mode
            if depth_scale is not None:
                payload["depth_scale"] = depth_scale
        return ToolResult(payload)

    @tool
    def give_up(self, reason: str, hindsight: str = "") -> ToolResult:
        """Stop an unrecoverable episode after confirmation if steps remain.

        Args:
            reason: Why the task cannot be completed from the current state.
            hindsight: Brief note on what went wrong or what would have worked better.
        """
        remaining_steps = self.obs.remaining_steps
        if remaining_steps > 0 and not self._give_up_warned:
            self._give_up_warned = True
            return ToolResult(
                {
                    "stopped": False,
                    "confirmation_required": True,
                    "remaining_steps": remaining_steps,
                    "task_success": self.obs.success,
                    "message": (
                        f"You still have {remaining_steps} environment steps left and the episode is still active. "
                        "Before giving up, consider a different arm, approach angle, or recovery move. "
                        "If the task is genuinely unrecoverable, call give_up a second time to stop."
                    ),
                }
            )
        self.finished = f"{reason} ({hindsight})" if hindsight else reason
        return ToolResult({"stopped": True, "task_success": self.obs.success})

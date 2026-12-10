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

from numbers import Real
from typing import Annotated, Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import Field

from loongforge.embodied.agent.core import perception
from loongforge.embodied.agent.core.embodiment import BimanualEmbodiment
from loongforge.embodied.agent.core.segmenter import Instance, SegmenterClient, SegmenterUnavailable
from loongforge.embodied.agent.core.tool import collect_tools, tool
from loongforge.embodied.agent.core.types import ArmTarget, MoveResult, Obs, ToolResult
from loongforge.embodied.agent.embodiments.robodojo import pose as rd_pose
from loongforge.embodied.agent.embodiments.robodojo.recipes import load_task_recipe

Pixel = Annotated[List[int], Field(min_length=2, max_length=2)]

SYSTEM_PROMPT = """You control a dual-arm robot embodiment (`robodojo-arx-x5`) through tools to complete a manipulation task.

## HOW TO ACT

- You receive RGB camera images, the current world-frame grasp-point state of both arms in the exact 14 dimensions `move_eef` takes, read-only arm joint angles, and a task instruction.
- Respond with one tool call per turn. Call `move_eef` with a `targets` dict naming only the dimensions you want to change (unnamed pose dimensions hold their current value; gripper values stay latched at your last command).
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
    ) -> None:
        self.embodiment = embodiment
        self.obs = obs
        self.enable_depth = bool(enable_depth)
        self.task_name = task_name or getattr(embodiment, "task_name", None)
        self.segmenter = segmenter
        self._segment_cache: Dict[Any, Any] = {}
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
        elif self.enable_depth:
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
        return [
            t for t in collect_tools(self)
            if (t.name != "pixel_to_world" or self.enable_depth)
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
            second_camera: Second camera seeing a stacked/elevated tabletop object (up to ~0.30 m above table) when RGB-only.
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

        frame = self.obs.cameras[camera]
        try:
            if second_camera is not None or frame.depth is None:
                model_a = self._camera_model(camera)
                table_z = self._table_z()
            if second_camera is not None:
                model_b = self._camera_model(second_camera)
        except ValueError as exc:
            return ToolResult({"error": str(exc)})

        first = self._segment_cached(query, camera, float(threshold))
        if isinstance(first, dict):
            return ToolResult(first)
        if second_camera is not None:
            second = self._segment_cached(query, second_camera, float(threshold))
            if isinstance(second, dict):
                return ToolResult(second)
            matched = perception.measure_masks_two_views(
                [i.mask for i in first], model_a, [i.mask for i in second], model_b, table_z
            )
            return ToolResult({
                "query": query,
                "mode": "two_view_rgb",
                "cameras": [camera, second_camera],
                "found": [
                    {
                        "score": round(first[item["index_a"]].score, 3),
                        **{key: item[key] for key in ("center", "top_z", "size", "height", "gap_mm")},
                    }
                    for item in matched
                ],
            })

        found = []
        for inst in first:
            if frame.depth is not None:
                measured = perception.measure_mask(frame, inst.mask)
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
        return ToolResult({
            "query": query,
            "mode": "depth" if frame.depth is not None else "table_plane_rgb",
            "camera": camera,
            "found": found,
        })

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

    @tool(advances=True)
    def move_eef(self, targets: Dict[str, float], note: str) -> ToolResult:
        """Move one or both arms to absolute world-frame grasp-point targets and/or command grippers.

        Args:
            targets: Map of named dimension (e.g. left_x, left_z, left_yaw_deg, left_gripper, right_y)
                to target value. Omit dimensions you want to hold unchanged.
            note: What you observe right now and why you chose this motion, in one or two plain sentences.
        """
        del note
        if not targets:
            return ToolResult({"error": "targets must specify at least one dimension"})
        by_arm: Dict[str, Dict[str, float]] = {}
        for label, raw_val in targets.items():
            if label not in self._valid_labels:
                return ToolResult(
                    {
                        "error": f"unknown dimension {label!r}",
                        "valid_dimensions": list(rd_pose.dimension_labels(self._arms)),
                    }
                )
            if isinstance(raw_val, bool):
                return ToolResult({"error": f"{label} must be a finite number, got {raw_val!r}"})
            val = float(raw_val)
            if not np.isfinite(val):
                return ToolResult({"error": f"{label} must be finite"})
            lo, hi = rd_pose.dimension_bounds(label)
            if not (lo <= val <= hi):
                return ToolResult({"error": f"{label}={val} out of bounds [{lo}, {hi}]"})
            arm, _, axis = label.partition("_")
            by_arm.setdefault(arm, {})[axis] = val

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
        return self._after_motion(result, requested_poses)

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
        points = perception.pixel_to_world(self.obs.cameras[camera], pixels)
        return ToolResult({"points": [{"pixel": p, "xyz": xyz} for p, xyz in zip(pixels, points)]})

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

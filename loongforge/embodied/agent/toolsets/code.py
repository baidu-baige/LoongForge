# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Instruction set of task programs (``--mode program``).

A task program is one Python file defining ``def run(api)``. It drives the
episode through the :class:`ProgramAPI` object alone: the same motions and
observations the ``pose`` toolset offers a model, text-prompted object
localisation (SAM3 mask, measured from the colour image and the camera pose,
or from metric depth when the simulator provides it) and, optionally, a few
questions per episode to a vision-language model (``api.ask``) and hand-overs
of single sub-goals to it (``api.assist``).

:func:`api_doc` is the reference shown to the model that writes these
programs; keep it in step with the methods below.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from loongforge.embodied.agent.core import perception
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.segmenter import Instance, SegmenterClient, SegmenterUnavailable
from loongforge.embodied.agent.planners.ask import Asker
from loongforge.embodied.agent.planners.assist import Assistant
from loongforge.embodied.agent.planners.llm import LLMError
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset, bimanual_pose_summary

_DOC_HEAD = """The program is one Python file that defines `def run(api):`. It may import `math` and `numpy`.
`print(...)` output is captured and shown to you after the run, so print what the program sees and decides.
The episode ends by itself as soon as the task succeeds or the env-step budget runs out; `run` may also just return.

api.instruction -> str
    The task instruction of this episode.

api.cameras -> list of camera names, e.g. ["cam_head", "cam_left_wrist", "cam_right_wrist"].

api.state() -> dict
    Current grasp-point state of both arms and the step budget:
    {"left_x", "left_y", "left_z", "left_pitch_deg", "left_roll_deg", "left_yaw_deg", "left_gripper",
     "right_x", ..., "right_gripper", "steps_used", "steps_left", "task_success"}

api.move(**targets) -> dict
    Move one or both arms to absolute world-frame targets and/or command grippers, e.g.
    `api.move(left_x=0.1, left_y=-0.1, left_z=0.95)` or `api.move(right_gripper=0.0)`.
    Unnamed pose dimensions hold their current value. A gripper value named together with a pose
    is applied after the arm arrives.
    Returns {"outcome": "reached" | "refused" | ..., "executed_steps", "steps_left",
             "arrival_error": {arm: {"pos_error_mm", "ori_error_deg"}}, "message"}.
    "refused" means the planner rejected the target and the robot did not move; the program should
    check `outcome` and react (e.g. split the motion into smaller moves, or move one arm at a time).
    A refused call costs no env steps, only a moment of time, so trying a few alternative targets is cheap.
    Unknown dimension names or out-of-bounds values raise ValueError.
"""

_DOC_LOCATE_DEPTH = """
api.locate(text, camera="cam_head", threshold=0.3) -> list of dict, best score first
    Find objects matching a short English noun phrase (e.g. "bowl", "red block") in the latest frame
    of a camera and measure them in the world frame (metres) from the depth image:
    {"score": float,               # detector confidence 0..1
     "center": [x, y, z],          # middle of the visible extent
     "top_z": float,               # height of the highest visible part
     "min": [x, y, z], "max": [x, y, z], "size": [dx, dy, dz],   # visible extent
     "pixel": [row, col],          # mask centroid in the image
     "pixels": int}                # mask area
    Returns [] when nothing matches. Only surfaces visible to that camera are measured, and anything
    hidden behind an arm is missed, so move the arms out of the view before locating.

api.pixel_to_world(camera, pixels) -> list of [x, y, z] or None
    World points under [row, col] pixels of the latest frame of a camera.
"""

_DOC_LOCATE_RGB = """
api.locate(text, camera="cam_head", threshold=0.3, height=None) -> list of dict, best score first
    Find objects matching a short English noun phrase (e.g. "bowl", "red block") in the latest colour
    image of a camera and estimate where they are in the world frame (metres). There is NO depth image:
    the estimate comes from the object's outline in that one image, the known camera pose and the table
    plane (z = {table_z}), and it assumes the object stands on the table.
    {"score": float,               # detector confidence 0..1
     "center": [x, y, z],          # estimated centre of the object
     "top_z": float or None,       # estimated height of its top (None: cannot be read in this view)
     "size": [dx, dy, dz],         # estimated width (dx == dy, across the view) and height
     "view": "side" | "top",       # "top": the camera looks almost straight down on the object
     "height_given": bool,
     "pixel": [row, col],          # mask centroid in the image
     "pixels": int}                # mask area
    How good the estimate is depends on what is known about the object's height:
    - height=None, view "side": right to about a centimetre for upright objects with the same footprint
      at the top and the bottom (blocks, cans). For objects wider at the top (bowls, cups, plates) and
      for anything not standing on the table (held, stacked) the centre comes out 2-3 cm too far from
      the camera and the height too low.
    - height=<metres from the table top to the object's top>: only the top outline is used, so the
      centre is right to a few millimetres for blocks and bowls alike, provided the height is right
      (from cam_head an error of 1 cm in height shifts the centre by about 1 cm along the viewing
      direction). For an object resting on another one, pass the height of its top above the table.
    - view "top": the centre is the middle of the outline. It is exact when height is given or when
      the camera is right above the object; otherwise it is pushed away from the point below the
      camera by a factor cam_height / (cam_height - object height). "top_z" is None without height.
    cam_head is fixed. Each wrist camera rides on its gripper (about 6.5 cm behind the grasp point
    and 5 cm off the tool axis) and its pose is taken from the arm state, so it can be used at any arm pose. It
    looks 30 deg below the tool axis: with the tool horizontal (pitch 90) it looks forward and 30 deg
    down, at pitch 30 it looks straight down, and at pitch 0 (straight-down grasp) it looks down and
    30 deg back towards the robot (all for yaw 0, roll 0).
    Returns [] when nothing matches. Anything hidden behind an arm is missed, so move the arms out
    of the view before locating with cam_head. Segmenting the same image again is free (cached), so
    `locate` may be called repeatedly with other heights.

api.locate_two_views(text, cameras=("cam_head", "cam_left_wrist"), threshold=0.3) -> list of dict
    Measure objects that BOTH named cameras see, without knowing their height: the height is found as
    the one at which the two cameras agree on the object's centre (a wrong height shifts the centre
    along each camera's own viewing direction). This is the accurate way to get an object's centre
    and height here: within a few millimetres for bowls and blocks when the two cameras look from
    clearly different directions (e.g. cam_head and a wrist camera raised above the table).
    {{"center": [x, y, z], "top_z": float, "height": float,      # height above the table top
      "size": [dx, dy, dz], "gap_mm": float,                    # remaining disagreement of the two views
      "score": float, "pixel": [row, col]}}                     # of the first camera
    Objects seen by only one of the cameras are left out, and the result is [] when nothing matches,
    so first bring a wrist camera to where it sees the objects (print how many each view finds).
    Right pairs agree to about 3 mm; a "gap_mm" above ~5 means the pairing or an outline is doubtful.

api.pixel_to_world(camera, pixels, z={table_z}) -> list of [x, y, z] or None
    World points where the rays of [row, col] pixels of a camera meet the horizontal plane at height z
    (default: the table top). Right only for things that really lie at that height.
"""

_DOC_ASK = """
api.ask(question, cameras=("cam_head",)) -> dict
    Ask a vision-language model to look at the latest images of the named cameras and answer one
    question. Use it at the few points where geometry alone cannot decide: which object is which, how
    tall an object is, whether the gripper holds something, whether a placement looks right. Besides
    the images the model is told the task instruction and the current state of both arms. Its reply is
    parsed as one JSON object, so name the keys you want in the question, e.g.
    `api.ask('How tall is the bowl nearest to the robot, in metres? Reply {{"height_m": number}}')`.
    Returns {{"error": "..."}} when no JSON object came back or the budget is used up. At most
    {max_asks} asks per episode and each takes 10-60 s, so do not put it in a tight loop. Positions the
    model reads off an image are rough (centimetres); prefer `locate` for positions and use `ask` for
    identities, heights, counts and yes/no checks. Print every answer.
"""

_DOC_ASSIST = """
api.assist(goal, max_calls=None) -> dict
    Hand the robot to the vision-language model for ONE sub-goal the program cannot do by itself (yet).
    The model looks at all cameras after every motion and drives the arms with the same absolute targets
    as `api.move`, one call at a time, until it reports the sub-goal done or gives up; then the program
    continues from the state the model left, so read `api.state()` again afterwards. `goal` is plain
    English and must say all the model needs: which object, which arm, roughly where, and the state to
    leave, e.g. "With the right arm, grasp the red block at about x=0.12, y=-0.05 and lift it to
    z=0.95 with the gripper closed." The model is also shown the latest lines the program printed, so
    print measured positions before handing over.
    Returns {{"outcome": "done" | "gave_up" | "out_of_calls" | "unavailable",
             "summary": str,          # the model's own words on the state it left
             "calls": int,            # model calls this hand-over used
             "moves": [{{"targets": {{...}}, "outcome": "reached" | "refused", "steps": int, "note": str}}, ...],
             "calls_left": int}}
    Every motion of the model is one model call (10-40 s). All model calls of an episode, the motions of
    `api.assist` and the questions of `api.ask` together, come out of one budget: {max_help} per episode
    for this version. `max_calls` caps one hand-over. With nothing left `assist` returns "unavailable" at
    once (and `ask` an error), so the program must go on sensibly by itself. The hand-over and each of the
    model's motions are added to the program's printed output as `[assist n] ...` lines.
    When `run` returns or raises before the task has succeeded and model calls are left, the rest of the
    task is handed to the model automatically (one last hand-over, printed as `[harness] ...`). So the
    program need not do that itself: it returns as soon as it has nothing more to try.

api.help_left() -> int
    Model calls still available in this episode.
"""

_DOC_TAIL = """
api.image(camera="cam_head") -> numpy uint8 array (H, W, 3), the latest RGB frame.

api.log(*values)
    Same as print.
"""


def api_doc(depth: bool = False, max_asks: int = 0, table_z: Optional[float] = None, max_help: int = 0) -> str:
    """The API reference for the given observation mode and run-time model use.

    ``max_asks``: questions per episode (0: no ``api.ask``). ``max_help``:
    model calls per episode shared by ``api.ask`` and ``api.assist`` (0: no
    ``api.assist``); when set it is also the limit on questions.
    """
    locate = _DOC_LOCATE_DEPTH if depth else _DOC_LOCATE_RGB.replace("{table_z}", f"{table_z}").replace("{{", "{").replace("}}", "}")
    asks = max_help if max_help > 0 else max_asks
    ask = _DOC_ASK.format(max_asks=asks) if asks > 0 else ""
    assist = _DOC_ASSIST.format(max_help=max_help) if max_help > 0 else ""
    return _DOC_HEAD + locate + ask + assist + _DOC_TAIL


API_DOC = api_doc(depth=True)


class ProgramStop(BaseException):
    """Ends the running program from inside an API call.

    Derives from ``BaseException`` so a program's own ``except Exception``
    cannot swallow it. ``reason`` is one of ``success``, ``budget``,
    ``timeout`` (task-level endings) or ``error`` (infrastructure failure).
    """

    def __init__(self, reason: str, message: str = "") -> None:
        super().__init__(message or reason)
        self.reason = reason
        self.message = message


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


class ProgramAPI:
    """What a task program can do in one episode; see ``API_DOC``."""

    def __init__(
        self,
        toolset: BimanualPoseToolset,
        recorder: Recorder,
        segmenter: Optional[SegmenterClient] = None,
        *,
        deadline: Optional[float] = None,
        log: Optional[Callable[[str], None]] = None,
        calibration: Optional[Callable[[str, Any], Optional[Tuple[np.ndarray, np.ndarray]]]] = None,
        table_z: Optional[float] = None,
        asker: Optional[Asker] = None,
        assistant: Optional[Assistant] = None,
        log_tail: Optional[Callable[[], str]] = None,
    ) -> None:
        self._toolset = toolset
        self._recorder = recorder
        self._segmenter = segmenter or SegmenterClient()
        self._deadline = deadline
        self._log = log or print
        self._calibration = calibration
        self._table_z = table_z
        self._asker = asker
        self._assistant = assistant
        self._log_tail = log_tail
        self.calls: Dict[str, int] = {}
        self.moves = 0  # the program's own motions; refused ones are counted in ``refused`` as well
        self.refused = 0
        self.assist_moves = 0  # motions the model made during hand-overs
        self.assist_refused = 0
        self._segment_cache: Dict[Any, Any] = {}
        self.skill_calls: List[Dict[str, Any]] = []
        self._active_skill = None

    def track_skill(self, skill_id: str, function: Callable) -> Callable:
        """Wrap a bundled helper and record its measured completion outcome."""
        def invoke(api, *args, **kwargs):
            call = {"id": skill_id, "outcome": "running"}
            self.skill_calls.append(call)
            previous = self._active_skill
            self._active_skill = {"id": skill_id, "call": len(self.skill_calls)}
            try:
                result = function(api, *args, **kwargs)
            except ProgramStop as stop:
                call["outcome"] = "success" if stop.reason == "success" else stop.reason
                raise
            except BaseException:
                call["outcome"] = "error"
                raise
            finally:
                self._active_skill = previous
            completed = bool(result)
            if isinstance(result, dict):
                completed = completed and not result.get("error") and result.get("ok") is not False
                completed = completed and result.get("outcome") not in {"refused", "failed", "error", "unavailable"}
            call["outcome"] = "success" if completed else "failed"
            return result

        return invoke

    # ---- read-only ----

    @property
    def instruction(self) -> str:
        obs = self._toolset.obs
        return obs.detailed_instruction or obs.instruction

    @property
    def cameras(self) -> List[str]:
        return list(self._toolset.obs.cameras)

    def state(self) -> Dict[str, Any]:
        self._enter("state")
        summary = bimanual_pose_summary(self._toolset.obs)
        return {
            **summary["state"],
            "steps_used": summary["steps_used"],
            "steps_left": summary["steps_left"],
            "task_success": summary["task_success"],
        }

    def image(self, camera: str = "cam_head") -> np.ndarray:
        self._enter("image")
        return np.array(self._frame(camera).rgb)

    def pixel_to_world(
        self, camera: str, pixels: Sequence[Sequence[int]], z: Optional[float] = None
    ) -> List[Optional[List[float]]]:
        self._enter("pixel_to_world")
        frame = self._frame(camera)
        pixels = [list(map(int, p)) for p in pixels]
        if frame.depth is not None and z is None:
            return perception.pixel_to_world(frame, pixels)
        intrinsic, cam2world = self._camera_model(camera)
        points = perception.pixels_to_plane(intrinsic, cam2world, pixels, self._plane(z))
        return [None if not np.isfinite(p[0]) else [round(float(v), 4) for v in p] for p in points]

    def log(self, *values: Any) -> None:
        self._log(" ".join(str(v) for v in values))

    # ---- perception ----

    def segment(self, text: str, camera: str = "cam_head", threshold: float = 0.3) -> List[Instance]:
        """Raw instances (score, box, mask) of ``text`` in the latest frame of ``camera``."""
        self._enter("segment")
        return self._segment(text, camera, threshold)

    def locate(
        self, text: str, camera: str = "cam_head", threshold: float = 0.3, height: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        self._enter("locate")
        frame = self._frame(camera)
        found: List[Dict[str, Any]] = []
        for instance in self._segment(text, camera, threshold):
            if frame.depth is not None:
                measured = measure_mask(frame, instance.mask)
            else:
                intrinsic, cam2world = self._camera_model(camera)
                measured = perception.measure_mask_on_table(
                    instance.mask, intrinsic, cam2world, self._plane(None), None if height is None else float(height)
                )
            if measured is not None:
                found.append({"score": round(instance.score, 3), **measured})
        self._recorder.trace({"api": "locate", "text": text, "camera": camera, "height": height, "found": found})
        return found

    def locate_two_views(
        self, text: str, cameras: Sequence[str] = ("cam_head", "cam_left_wrist"), threshold: float = 0.3
    ) -> List[Dict[str, Any]]:
        self._enter("locate_two_views")
        if isinstance(cameras, str) or len(cameras) != 2 or cameras[0] == cameras[1]:
            raise ValueError("locate_two_views needs two different camera names")
        if self._frame(cameras[0]).depth is not None:
            raise ValueError("locate_two_views is for RGB-only observation; with depth use locate")
        first, second = (self._segment(text, camera, threshold) for camera in cameras)
        matched = perception.measure_masks_two_views(
            [i.mask for i in first], self._camera_model(cameras[0]),
            [i.mask for i in second], self._camera_model(cameras[1]), self._plane(None),
        )  # fmt: skip
        found: List[Dict[str, Any]] = []
        for item in matched:
            instance = first[item.pop("index_a")]
            item.pop("index_b")
            rows, cols = np.nonzero(instance.mask)
            pixel = [int(round(float(rows.mean()))), int(round(float(cols.mean())))]
            found.append({"score": round(instance.score, 3), **item, "pixel": pixel})
        self._recorder.trace(
            {"api": "locate_two_views", "text": text, "cameras": list(cameras),
             "seen": [len(first), len(second)], "found": found}
        )  # fmt: skip
        return found

    # ---- questions to a vision-language model ----

    def ask(self, question: str, cameras: Sequence[str] = ("cam_head",)) -> Dict[str, Any]:
        self._enter("ask")
        if self._asker is None:
            return {"error": "api.ask is not available in this run"}
        if isinstance(cameras, str):
            cameras = (cameras,)
        images = [(camera, np.array(self._frame(camera).rgb)) for camera in cameras]
        summary = bimanual_pose_summary(self._toolset.obs)
        situation = f"Task instruction: {self.instruction}\nArm state: {summary['state']}"
        index = self.calls["ask"]
        started = time.time()
        try:
            answer = self._asker.ask(str(question), images, situation)
        except LLMError as exc:
            raise ProgramStop("error", f"api.ask: model endpoint failed: {exc}") from exc
        elapsed = time.time() - started
        if self._deadline is not None:
            self._deadline += elapsed  # waiting for the model does not count against the program's time limit
        frames = [self._recorder.frame(f"ask{index}_{camera}", rgb) for camera, rgb in images]
        self._recorder.trace(
            {"api": "ask", "question": str(question), "cameras": list(cameras), "answer": answer,
             "seconds": round(elapsed, 1), "frames": frames}
        )  # fmt: skip
        self._log(f"[ask {index}] {question!s} -> {answer}")
        return answer

    # ---- hand-overs to a vision-language model ----

    def help_left(self) -> int:
        if self._assistant is not None:
            return self._assistant.budget.left
        return self._asker.budget.left if self._asker is not None else 0

    def assist(self, goal: str, max_calls: Optional[int] = None) -> Dict[str, Any]:
        self._enter("assist")
        index = self.calls["assist"] - 1
        if self._assistant is None:
            self._log(f"[assist {index}] unavailable (no model at run time): {goal}")
            return {"outcome": "unavailable", "summary": "api.assist is not available in this run",
                    "calls": 0, "moves": [], "calls_left": 0}  # fmt: skip
        self._log(f"[assist {index}] handing over ({self._assistant.budget.left} model calls left): {goal}")
        program_log = self._log_tail() if self._log_tail else ""
        steps_before = self._toolset.obs.steps
        started = time.time()
        try:
            result = self._assistant.run(self._toolset, self._recorder, str(goal), program_log, max_calls)
        except LLMError as exc:
            raise ProgramStop("error", f"api.assist: model endpoint failed: {exc}") from exc
        elapsed = time.time() - started
        if self._deadline is not None:
            self._deadline += elapsed  # waiting for the model does not count against the program's time limit
        for move in result["moves"]:
            self.assist_moves += 1
            self.assist_refused += move["outcome"] == "refused"
            answer = "REFUSED" if move["outcome"] == "refused" else f"{move['outcome']}, {move['steps']} steps"
            self._log(f"[assist {index}] model move {move['targets']} -> {answer} | {move['note'][:200]}")
        obs = self._toolset.obs
        self._log(
            f"[assist {index}] {result['outcome']}: {result['summary']} "
            f"({result['calls']} model calls, {obs.steps - steps_before} env steps, {result['calls_left']} calls left)"
        )
        self._recorder.trace(
            {"api": "assist", "index": index, "goal": str(goal), "outcome": result["outcome"],
             "summary": result["summary"], "calls": result["calls"], "moves": result["moves"],
             "env_steps": obs.steps - steps_before, "seconds": round(elapsed, 1)}
        )  # fmt: skip
        if obs.success:
            raise ProgramStop("success")
        if obs.remaining_steps <= 0:
            raise ProgramStop("budget", "env-step budget exhausted")
        return result

    # ---- motion ----

    def move(self, targets: Optional[Dict[str, float]] = None, **named: float) -> Dict[str, Any]:
        self._enter("move")
        merged = {**(targets or {}), **named}
        before = bimanual_pose_summary(self._toolset.obs)["state"]
        data = dict(self._toolset.move_eef(merged, note="program").data)
        obs = self._toolset.obs
        self._recorder.trace({
            "api": "move", "targets": merged, "result": data, "steps": obs.steps,
            "before": before, "measured": bimanual_pose_summary(obs)["state"], "skill": self._active_skill,
        })
        if "error" in data:
            raise ValueError(f"api.move({merged}): {data['error']}")
        self.moves += 1
        self.refused += data.get("outcome") == "refused"
        head = "cam_head" if "cam_head" in obs.cameras else next(iter(obs.cameras), None)
        if head is not None:
            self._recorder.frame(head, obs.cameras[head].rgb)
        if obs.success:
            raise ProgramStop("success")
        if obs.remaining_steps <= 0:
            raise ProgramStop("budget", "env-step budget exhausted")
        return data

    # ---- internals ----

    def _enter(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if self._deadline is not None and time.time() > self._deadline:
            raise ProgramStop("timeout", "program exceeded its wall-clock limit")

    def _camera_model(self, camera: str) -> Tuple[np.ndarray, np.ndarray]:
        frame = self._frame(camera)
        if frame.intrinsic is not None and frame.cam2world is not None:
            return frame.intrinsic, frame.cam2world
        model = self._calibration(camera, self._toolset.obs) if self._calibration else None
        if model is None:
            raise ValueError(f"no camera model for {camera!r}: neither camera matrices nor built-in constants")
        return model

    def _plane(self, z: Optional[float]) -> float:
        if z is not None:
            return float(z)
        if self._table_z is None:
            raise ValueError("the table height is unknown for this embodiment; pass z explicitly")
        return float(self._table_z)

    def _frame(self, camera: str) -> Any:
        cameras = self._toolset.obs.cameras
        if camera not in cameras:
            raise ValueError(f"unknown camera {camera!r}; available: {list(cameras)}")
        return cameras[camera]

    def _segment(self, text: str, camera: str, threshold: float) -> List[Instance]:
        frame = self._frame(camera)
        obs = self._toolset.obs
        if self._segment_cache.get("obs") is not obs:  # a new observation: forget the old images
            self._segment_cache = {"obs": obs}
        key = (camera, str(text), float(threshold))
        if key not in self._segment_cache:
            try:
                self._segment_cache[key] = self._segmenter.segment(frame.rgb, str(text), threshold=float(threshold))
            except SegmenterUnavailable as exc:
                raise ProgramStop("error", str(exc)) from exc
        return self._segment_cache[key]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Per-episode artifacts: metadata, tool trace, LLM transcript, key frames, Sys1 steps, and result."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from loongforge.embodied.agent.core.types import Obs

TRACER_SCHEMA_VERSION = "tracer-v2"


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return str(value)


def _extract_q14_and_eef14(obs: Obs) -> tuple[List[float], List[float]]:
    """Extract 14D bimanual joint+gripper state and 14D EEF pose+gripper state."""
    q14: List[float] = []
    eef14: List[float] = []
    arm_names = ("left", "right") if ("left" in obs.arms or "right" in obs.arms) else tuple(obs.arms)
    for arm in arm_names[:2]:
        state = obs.arms.get(arm)
        if state is None:
            q14.extend([0.0] * 7)
            eef14.extend([0.0] * 7)
            continue
        joints = (
            np.asarray(state.joint_pos, dtype=np.float32).reshape(-1).tolist()[:6]
            if state.joint_pos is not None
            else [0.0] * 6
        )
        if len(joints) < 6:
            joints.extend([0.0] * (6 - len(joints)))
        grip = float(state.gripper_open if state.gripper_open is not None else state.gripper_gap)
        q14.extend(joints)
        q14.append(grip)

        pos = np.asarray(state.eef_pos, dtype=np.float32).reshape(-1).tolist()[:3]
        quat = np.asarray(state.eef_quat, dtype=np.float32).reshape(-1).tolist()[:4]
        eef14.extend(pos[:3] + [0.0] * max(0, 3 - len(pos)))
        eef14.extend(quat[:4] + [0.0] * max(0, 4 - len(quat)))
    while len(q14) < 14:
        q14.append(0.0)
    while len(eef14) < 14:
        eef14.append(0.0)
    return q14[:14], eef14[:14]


class _CameraVideoSink:
    """Stream RGB frames to an MP4 video, falling back to PNG frames when no codec is available."""

    def __init__(self, sys1_dir: Path, camera: str, fps: int) -> None:
        self._sys1_dir = sys1_dir
        self._camera = camera
        self._fps = fps
        self._cv2_writer: Any = None
        self._imageio_writer: Any = None
        self._mode: Optional[str] = None
        self._frame_count = 0

    @property
    def mode(self) -> str:
        return self._mode or "png"

    def _init_writer(self, rgb: np.ndarray) -> None:
        h, w = rgb.shape[:2]
        mp4_path = self._sys1_dir / f"{self._camera}.mp4"
        try:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(mp4_path), fourcc, float(self._fps), (w, h))
            if writer.isOpened():
                self._cv2_writer = writer
                self._mode = "mp4"
                return
            writer.release()
        except Exception:
            pass
        try:
            import imageio.v2 as imageio

            self._imageio_writer = imageio.get_writer(str(mp4_path), fps=self._fps)
            self._mode = "mp4"
            return
        except Exception:
            pass
        (self._sys1_dir / "frames").mkdir(parents=True, exist_ok=True)
        self._mode = "png"

    def write(self, step_idx: int, rgb: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if self._mode is None:
            self._init_writer(arr)
        if self._cv2_writer is not None:
            self._cv2_writer.write(arr[:, :, ::-1])
        elif self._imageio_writer is not None:
            self._imageio_writer.append_data(arr)
        else:
            from PIL import Image

            out = self._sys1_dir / "frames" / f"{step_idx:05d}_{self._camera}.png"
            Image.fromarray(arr).save(out)
        self._frame_count += 1

    def close(self) -> None:
        if self._cv2_writer is not None:
            self._cv2_writer.release()
            self._cv2_writer = None
        if self._imageio_writer is not None:
            self._imageio_writer.close()
            self._imageio_writer = None


class Sys1StepWriter:
    """Record 25 Hz native environment steps (both ``vla_act`` and ``move_eef``) under ``sys1/``."""

    def __init__(self, episode_dir: Path, *, fps: int = 25) -> None:
        self._dir = episode_dir / "sys1"
        self._fps = fps
        self._rows: List[Dict[str, Any]] = []
        self._sinks: Dict[str, _CameraVideoSink] = {}
        self._closed = False

    def record_step(
        self,
        *,
        step_idx: int,
        obs_before: Obs,
        action_q14: Sequence[float] | np.ndarray,
        obs_after: Obs,
        context: Dict[str, Any],
    ) -> None:
        if self._closed:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        state_q14, eef_pose14 = _extract_q14_and_eef14(obs_before)
        act_list = [float(x) for x in np.asarray(action_q14, dtype=np.float32).reshape(-1).tolist()]
        for cam, frame in obs_before.cameras.items():
            sink = self._sinks.get(cam)
            if sink is None:
                sink = _CameraVideoSink(self._dir, cam, self._fps)
                self._sinks[cam] = sink
            sink.write(step_idx, frame.rgb)
        self._rows.append(
            {
                "step_idx": int(step_idx),
                "turn_idx": int(context.get("turn_idx", -1)),
                "source": str(context.get("source", "")),
                "instruction": str(context.get("instruction", obs_before.instruction or "")),
                "rpc_chunk_id": int(context.get("rpc_chunk_id", -1)),
                "state_q14": state_q14,
                "eef_pose14": eef_pose14,
                "action_q14": act_list,
                "score": float(obs_after.score),
                "delta_score": float(obs_after.score - obs_before.score),
                "success": bool(obs_after.success),
                "done": bool(obs_after.done),
            }
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        video_formats: Dict[str, str] = {}
        for cam, sink in self._sinks.items():
            video_formats[cam] = sink.mode
            sink.close()
        if not self._rows:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        steps_file = self._write_steps()
        manifest = {
            "schema_version": TRACER_SCHEMA_VERSION,
            "steps_file": steps_file,
            "num_steps": len(self._rows),
            "cameras": sorted(self._sinks),
            "video_format": (
                "mp4" if video_formats and all(v == "mp4" for v in video_formats.values()) else "png"
            ),
            "camera_formats": video_formats,
            "fps": self._fps,
        }
        tmp = self._dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(self._dir / "manifest.json")

    def _write_steps(self) -> str:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pylist(self._rows)
            pq.write_table(table, self._dir / "steps.parquet")
            return "steps.parquet"
        except Exception:
            out = self._dir / "steps.jsonl.gz"
            with gzip.open(out, "wt", encoding="utf-8") as handle:
                for row in self._rows:
                    handle.write(json.dumps(row, default=_jsonable, ensure_ascii=False) + "\n")
            return "steps.jsonl.gz"


class Recorder:
    """Write one episode's files under ``out_dir``.

    Layout: ``meta.json``, ``result.json``, ``trace.jsonl`` (one line per tool
    call or env action), ``transcript.jsonl`` (LLM messages, images replaced by
    frame file names), ``frames/<index>_<label>.png``, and optionally ``sys1/``
    when ``record_sys1=True``.
    """

    def __init__(
        self,
        out_dir: os.PathLike | str,
        *,
        record_sys1: bool = False,
        sys1_fps: int = 25,
    ) -> None:
        self.dir = Path(out_dir)
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._frame_index = 0
        self.record_sys1 = bool(record_sys1)
        self._step_context: Dict[str, Any] = {
            "turn_idx": -1,
            "source": "",
            "instruction": "",
            "rpc_chunk_id": -1,
        }
        self._sys1_writer: Optional[Sys1StepWriter] = (
            Sys1StepWriter(self.dir, fps=sys1_fps) if self.record_sys1 else None
        )

    @property
    def step_context(self) -> Dict[str, Any]:
        """Current Sys2 turn/tool context applied to recorded Sys1 steps."""
        return dict(self._step_context)

    def set_step_context(
        self,
        *,
        turn_idx: int,
        source: str,
        instruction: str = "",
        rpc_chunk_id: int = -1,
    ) -> None:
        """Tag subsequent native environment steps with their owning Sys2 turn."""
        self._step_context = {
            "turn_idx": int(turn_idx),
            "source": str(source),
            "instruction": str(instruction),
            "rpc_chunk_id": int(rpc_chunk_id),
        }

    def update_chunk_context(self, rpc_chunk_id: int, instruction: Optional[str] = None) -> None:
        """Update the active VLA RPC chunk id (and resolved instruction) mid-turn."""
        self._step_context["rpc_chunk_id"] = int(rpc_chunk_id)
        if instruction is not None:
            self._step_context["instruction"] = str(instruction)

    def meta(self, data: Dict[str, Any]) -> None:
        """Write episode-level static metadata (including tool schemas) to ``meta.json``."""
        payload = {"schema_version": TRACER_SCHEMA_VERSION, **data}
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2, default=_jsonable, ensure_ascii=False))
        tmp.replace(self.dir / "meta.json")

    def goal_spec(self, data: Dict[str, Any]) -> None:
        """Write Turn-(-1) initial-frame goal anchor audit record to ``goal_spec.json``."""
        tmp = self.dir / "goal_spec.json.tmp"
        tmp.write_text(json.dumps(data, indent=2, default=_jsonable, ensure_ascii=False))
        tmp.replace(self.dir / "goal_spec.json")

    def trace(self, record: Dict[str, Any]) -> None:
        """Append one tool call or action record."""
        self._append("trace.jsonl", record)

    def transcript(self, record: Dict[str, Any]) -> None:
        """Append one LLM message or response record."""
        self._append("transcript.jsonl", record)

    def frame(self, label: str, rgb: np.ndarray) -> str:
        """Save an RGB frame and return its path relative to the episode directory."""
        from PIL import Image

        name = f"frames/{self._frame_index:04d}_{label}.png"
        self._frame_index += 1
        Image.fromarray(np.ascontiguousarray(rgb)).save(self.dir / name)
        return name

    def record_sys1_step(
        self,
        *,
        step_idx: int,
        obs_before: Obs,
        action_q14: Sequence[float] | np.ndarray,
        obs_after: Obs,
    ) -> None:
        """Record one native 25 Hz environment step when ``record_sys1=True``."""
        if self._sys1_writer is None:
            return
        self._sys1_writer.record_step(
            step_idx=step_idx,
            obs_before=obs_before,
            action_q14=action_q14,
            obs_after=obs_after,
            context=self._step_context,
        )

    def result(self, data: Dict[str, Any]) -> None:
        """Write result.json atomically."""
        tmp = self.dir / "result.json.tmp"
        tmp.write_text(json.dumps(data, indent=2, default=_jsonable))
        tmp.replace(self.dir / "result.json")

    def close(self) -> None:
        """Flush any buffered Sys1 step/video writers (safe to call multiple times)."""
        if self._sys1_writer is not None:
            self._sys1_writer.close()

    def _append(self, name: str, record: Dict[str, Any]) -> None:
        with open(self.dir / name, "a") as handle:
            handle.write(json.dumps(record, default=_jsonable, ensure_ascii=False) + "\n")

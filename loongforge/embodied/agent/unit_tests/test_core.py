# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Tool declaration, toolkit execution, geometry and perception."""

from __future__ import annotations

from typing import Annotated, List, Literal, Optional

import numpy as np
import pytest
from pydantic import Field

from loongforge.embodied.agent.core import geometry, perception
from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.tool import collect_tools, tool
from loongforge.embodied.agent.core.toolkit import Toolkit
from loongforge.embodied.agent.core.types import CameraFrame, ToolResult
from loongforge.embodied.agent.unit_tests.fakes import CAM2WORLD, K


class Arm:
    @tool(advances=True)
    def move(
        self,
        xyz: Annotated[List[float], Field(min_length=3, max_length=3)],
        gripper: Optional[Literal["open", "close"]] = None,
    ) -> ToolResult:
        """Move somewhere.

        Args:
            xyz: Target in metres,
                world frame.
            gripper: Gripper command.
        """
        return ToolResult({"xyz": xyz, "gripper": gripper})

    @tool
    def broken(self) -> ToolResult:
        """Always fails."""
        raise RuntimeError("boom")


def test_schema_comes_from_annotations_and_docstring() -> None:
    move, broken = collect_tools(Arm())
    schema = move.openai_schema()["function"]
    assert schema["name"] == "move" and schema["description"] == "Move somewhere."
    assert schema["parameters"]["required"] == ["xyz"]
    assert schema["parameters"]["properties"]["xyz"]["description"] == "Target in metres, world frame."
    assert move.advances and not broken.advances


def test_toolkit_reports_errors_instead_of_raising(tmp_path) -> None:
    toolkit = Toolkit(collect_tools(Arm()), Recorder(tmp_path))
    assert toolkit.execute("move", {"xyz": [1, 2, 3]}).data == {"xyz": [1.0, 2.0, 3.0], "gripper": None}
    assert "bad arguments" in toolkit.execute("move", {"xyz": [1, 2]}).data["error"]
    assert "bad arguments" in toolkit.execute("move", {"xyz": ["1", 2, 3]}).data["error"]  # strict: no str -> float
    assert "bad arguments" in toolkit.execute("move", {"xyz": [1, 2, 3], "speed": 1}).data["error"]
    assert "unknown tool" in toolkit.execute("fly", {}).data["error"]
    assert "boom" in toolkit.execute("broken", {}).data["error"]
    assert len((tmp_path / "trace.jsonl").read_text().splitlines()) == 6


def test_duplicate_tool_names_are_rejected() -> None:
    with pytest.raises(ValueError):
        Toolkit(collect_tools(Arm()) * 2)


@pytest.mark.parametrize("rpy", [(0.1, -0.4, 2.0), (np.pi, 0.0, 0.3), (0.0, 0.0, 0.0)])
def test_rotation_roundtrips(rpy) -> None:
    rot = geometry.rpy_to_matrix(rpy)
    assert np.allclose(geometry.rpy_to_matrix(geometry.matrix_to_rpy(rot)), rot)
    assert np.allclose(geometry.quat_to_matrix(geometry.matrix_to_quat(rot)), rot)


def test_rotation_error_is_world_axis_angle() -> None:
    q0 = geometry.matrix_to_quat(np.eye(3))
    q1 = geometry.matrix_to_quat(geometry.rpy_to_matrix((0.0, 0.0, 0.5)))
    assert np.allclose(geometry.rotation_error(q1, q0), [0.0, 0.0, 0.5])
    assert np.allclose(geometry.rotation_error(q0, q0), 0.0)


def test_pixel_world_roundtrip() -> None:
    depth = np.full((64, 64), 1.0, dtype=np.float32)
    depth[0, 0] = 0.0  # invalid
    frame = CameraFrame(np.zeros((64, 64, 3), np.uint8), depth, K, CAM2WORLD)
    center, offset, invalid, outside = perception.pixel_to_world(
        frame, [[32, 32], [32, 42], [0, 0], [99, 0]], neighborhood=0
    )
    assert np.allclose(center, [0.0, 0.0, 0.0]) and np.allclose(offset, [0.1, 0.0, 0.0])
    assert invalid is None and outside is None
    assert perception.world_to_pixel(frame, offset) == [32, 42]


def test_pixel_to_world_needs_depth() -> None:
    with pytest.raises(ValueError):
        perception.pixel_to_world(CameraFrame(np.zeros((4, 4, 3), np.uint8)), [[0, 0]])


def test_measure_mask_is_reexported_and_rejects_unusable_depth():
    from loongforge.embodied.agent.toolsets.code import measure_mask

    assert measure_mask is perception.measure_mask
    rgb = np.zeros((64, 64, 3), np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[22:43, 22:43] = True
    depth = np.full((64, 64), 0.8)
    # Sparse background depth must not stretch the measured extent.
    depth[22, 22] = 10.0
    result = measure_mask(CameraFrame(rgb, depth, K, CAM2WORLD), mask)
    np.testing.assert_allclose(result["center"], [0, 0, 0.2], atol=1e-4)
    np.testing.assert_allclose(result["size"], [0.16, 0.16, 0], atol=1e-4)
    for frame in (
        CameraFrame(rgb), CameraFrame(rgb, depth, None, CAM2WORLD), CameraFrame(rgb, depth, K, None),
        CameraFrame(rgb, np.full((64, 64), np.nan), K, CAM2WORLD),
        CameraFrame(rgb, np.zeros((64, 64)), K, CAM2WORLD),
    ):
        assert measure_mask(frame, mask) is None
    assert measure_mask(CameraFrame(rgb, depth, K, CAM2WORLD), np.zeros_like(mask)) is None
    small_mask = np.zeros_like(mask)
    small_mask[:3, :3] = True
    assert measure_mask(CameraFrame(rgb, depth, K, CAM2WORLD), small_mask) is None


def test_sam3_image_cache_reuses_features_without_cross_prompt_mutation(monkeypatch):
    import base64
    import io
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    from PIL import Image

    from loongforge.embodied.agent.services.sam3_server import Sam3Segmenter

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class Processor:
        def __init__(self, model, device, confidence_threshold):
            self.confidence_threshold = confidence_threshold
            self.images = []
            self.prompts = []

        def set_image(self, image):
            assert self.lock.locked()
            state = {
                "original_height": image.height, "original_width": image.width,
                "backbone_out": {"vision_features": object()},
            }
            self.images.append(state)
            return state

        def set_text_prompt(self, *, prompt, state):
            assert self.lock.locked()
            cached = self.images[-1]
            assert state is not cached and state["backbone_out"] is not cached["backbone_out"]
            assert state["backbone_out"]["vision_features"] is cached["backbone_out"]["vision_features"]
            assert set(state) == {"original_height", "original_width", "backbone_out"}
            assert set(state["backbone_out"]) == {"vision_features"}
            # Match the real processor's nested update and top-level output assignments.
            state["backbone_out"].update(language_features=prompt, language_mask=prompt, language_embeds=prompt)
            state["geometric_prompt"] = object()
            self.prompts.append((prompt, self.confidence_threshold))
            h, w = state["original_height"], state["original_width"]
            state.update(
                masks=Tensor(np.ones((1, 1, h, w))), boxes=Tensor([[0, 0, w, h]]),
                scores=Tensor([0.8 if prompt == "blue block" else 0.9]), masks_logits=object(),
            )
            return state

    model = object()
    builder = Mock(return_value=model)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        inference_mode=nullcontext, autocast=lambda *a, **k: nullcontext(), bfloat16=object(),
    ))
    for name in ("sam3", "sam3.model"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sam3.model.sam3_image_processor", SimpleNamespace(Sam3Processor=Processor))
    monkeypatch.setitem(sys.modules, "sam3.model_builder", SimpleNamespace(build_sam3_image_model=builder))
    segmenter = Sam3Segmenter("fake-checkpoint")
    processor = segmenter._processor
    processor.lock = segmenter._lock
    builder.assert_called_once_with(device="cuda", checkpoint_path="fake-checkpoint", load_from_HF=False)
    rgb = np.zeros((4, 6, 3), np.uint8)
    blue = segmenter.segment(Image.fromarray(rgb), "blue block", 0.3, 8)
    yellow = segmenter.segment(Image.fromarray(rgb.copy()), "yellow block", 0.5, 8)
    assert len(processor.images) == 1  # different PIL objects with identical bytes hit the cache
    assert blue[0]["score"] == 0.8 and yellow[0]["score"] == 0.9
    assert processor.prompts == [("blue block", 0.3), ("yellow block", 0.5)]
    decoded = Image.open(io.BytesIO(base64.b64decode(yellow[0]["mask"])))
    assert decoded.size == (6, 4) and np.asarray(decoded).all()
    rgb[0, 0, 0] = 1
    segmenter.segment(Image.fromarray(rgb), "blue block", 0.3, 8)
    assert len(processor.images) == 2
    # Dimensions are part of the key, even if the raw bytes happen to be identical.
    segmenter.segment(Image.fromarray(rgb.reshape(6, 4, 3)), "blue block", 0.3, 8)
    assert len(processor.images) == 3
    segmenter.segment(Image.fromarray(np.zeros((4, 6, 3), np.uint8)), "blue block", 0.3, 8)
    assert len(processor.images) == 4  # only the latest image is retained
    for cached in processor.images:
        assert set(cached) == {"original_height", "original_width", "backbone_out"}
        assert set(cached["backbone_out"]) == {"vision_features"}

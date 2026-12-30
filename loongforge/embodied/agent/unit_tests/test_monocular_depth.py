# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the RGB-only monocular metric depth service, alignment, and toolset integration."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from loongforge.embodied.agent import run as agent_run
from loongforge.embodied.agent.core import perception
from loongforge.embodied.agent.core.depth_estimator import (
    DepthEstimatorClient,
    DepthEstimatorUnavailable,
    fov_x_from_intrinsic,
)
from loongforge.embodied.agent.core.segmenter import Instance
from loongforge.embodied.agent.core.types import ArmState, ArmTarget, CameraFrame, MoveResult, Obs
from loongforge.embodied.agent.services.depth_server import _resolve_moge_checkpoint, make_handler
from loongforge.embodied.agent.toolsets.bimanual_pose import BimanualPoseToolset
from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset


def _make_camera_setup(
    width: int = 160,
    height: int = 120,
    table_z: float = 0.76,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a downward-looking pinhole camera over a tabletop + an elevated 8 cm bowl.

    Returns ``(intrinsic, cam2world, gt_depth, bowl_mask)``.
    """
    fx = fy = 140.0
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Camera at (0, -0.55, 1.40) looking toward (0, 0.0, 0.76)
    origin = np.array([0.0, -0.55, 1.40], dtype=np.float64)
    target = np.array([0.0, 0.0, table_z], dtype=np.float64)
    z_axis = target - origin
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = x_axis
    c2w[:3, 1] = y_axis
    c2w[:3, 2] = z_axis
    c2w[:3, 3] = origin

    rows, cols = np.meshgrid(np.arange(height, dtype=np.float64), np.arange(width, dtype=np.float64), indexing="ij")
    rays_cam = np.stack([(cols - cx) / fx, (rows - cy) / fy, np.ones_like(rows)], axis=-1)
    rays_world = rays_cam @ c2w[:3, :3].T
    # Analytic camera-Z depth to the tabletop plane z = table_z
    gt_depth = (table_z - origin[2]) / rays_world[..., 2]

    # Put a solid elevated object (bowl top at z = table_z + 0.08 = 0.84 m, radius 0.055 m around (0.05, 0.02))
    obj_z = table_z + 0.08
    z_obj = (obj_z - origin[2]) / rays_world[..., 2]
    pts_obj = origin[None, None, :] + rays_world * z_obj[..., None]
    bowl_mask = ((pts_obj[..., 0] - 0.05) ** 2 + (pts_obj[..., 1] - 0.02) ** 2) <= 0.055**2
    gt_depth = np.where(bowl_mask, z_obj, gt_depth).astype(np.float32)

    # Simulate a few floor pixels in top corners below the tabletop (z = 0.0)
    floor_mask = rows < 8
    z_floor = (0.0 - origin[2]) / rays_world[..., 2]
    gt_depth = np.where(floor_mask, z_floor.astype(np.float32), gt_depth)
    return K, c2w, gt_depth, bowl_mask


class _FakeDepthServerBackend:
    backend = "moge2"
    model_id = "fake/moge-2"

    def __init__(self, depth: np.ndarray, fail: bool = False) -> None:
        self.depth = depth
        self.fail = fail
        self.calls: List[Optional[float]] = []

    def estimate(self, image, fov_x: Optional[float] = None) -> np.ndarray:
        self.calls.append(fov_x)
        if self.fail:
            raise RuntimeError("boom")
        return self.depth.copy()


class _FakeDepthClient:
    def __init__(self, depth: np.ndarray, fail: bool = False) -> None:
        self.depth = depth
        self.fail = fail
        self.calls: List[Optional[float]] = []

    def healthy(self) -> bool:
        return not self.fail

    def estimate(self, rgb: np.ndarray, fov_x: Optional[float] = None) -> np.ndarray:
        self.calls.append(fov_x)
        if self.fail:
            raise DepthEstimatorUnavailable("depth down")
        return self.depth.copy()


class _FakeSegmenter:
    def __init__(self, mask: np.ndarray) -> None:
        self.mask = mask
        self.calls: List[str] = []

    def segment(self, rgb: np.ndarray, query: str, threshold: float = 0.3) -> List[Instance]:
        self.calls.append(query)
        return [Instance(mask=self.mask.copy(), score=0.92, box=[10, 10, 50, 50])]


class _FakeBimanualEmbodiment:
    arms = ("left", "right")
    table_z = 0.76
    environment_notes = "Test bench."

    def __init__(self, K: np.ndarray, c2w: np.ndarray, native_depth: Optional[np.ndarray] = None) -> None:
        self._K = K
        self._c2w = c2w
        self._native_depth = native_depth
        self._steps = 0
        self.last_targets: Optional[Dict[str, ArmTarget]] = None

    def camera_model(self, camera: str, obs: Obs):
        if camera in ("cam_head", "cam_left_wrist"):
            return self._K, self._c2w
        return None

    def observe(self, depth: bool = False) -> Obs:
        h, w = 120, 160
        frame = CameraFrame(
            rgb=np.zeros((h, w, 3), dtype=np.uint8),
            depth=self._native_depth if depth else None,
            intrinsic=self._K if depth else None,
            cam2world=self._c2w if depth else None,
        )
        arms = {
            "left": ArmState(
                eef_pos=np.array([-0.25, -0.10, 0.98]),
                eef_quat=np.array([0.0, 1.0, 0.0, 0.0]),
                gripper_gap=0.08,
                gripper_open=1.0,
            ),
            "right": ArmState(
                eef_pos=np.array([0.25, -0.10, 0.98]),
                eef_quat=np.array([0.0, 1.0, 0.0, 0.0]),
                gripper_gap=0.08,
                gripper_open=1.0,
            ),
        }
        return Obs(
            instruction="stack the bowl",
            steps=self._steps,
            step_limit=200,
            success=False,
            cameras={"cam_head": frame, "cam_left_wrist": frame},
            eef_pos=arms["left"].eef_pos,
            eef_quat=arms["left"].eef_quat,
            gripper_gap=arms["left"].gripper_gap,
            arms=arms,
        )

    def move_arms(self, targets: Dict[str, ArmTarget]) -> MoveResult:
        self.last_targets = targets
        self._steps += 10
        return MoveResult(outcome="reached", executed=10)


class _DummyVLA:
    model_type = "pi05"


def test_fov_x_and_resolve_moge_checkpoint(tmp_path: Path) -> None:
    K = np.array([[80.0, 0.0, 80.0], [0.0, 80.0, 60.0], [0.0, 0.0, 1.0]])
    assert fov_x_from_intrinsic(K, 160) == pytest.approx(90.0, abs=1e-4)
    assert fov_x_from_intrinsic(np.zeros((2, 2)), 160) is None

    ckpt_dir = tmp_path / "moge-2-vitl"
    ckpt_dir.mkdir()
    ckpt_file = ckpt_dir / "model.pt"
    ckpt_file.write_bytes(b"stub")
    assert _resolve_moge_checkpoint(str(ckpt_dir)) == str(ckpt_file)
    assert _resolve_moge_checkpoint("microsoft/moge-2-vitl") == "microsoft/moge-2-vitl"


def test_depth_http_roundtrip_and_errors() -> None:
    depth = np.linspace(0.5, 1.5, 12 * 16, dtype=np.float32).reshape(12, 16)
    depth[0, 0] = np.nan
    backend = _FakeDepthServerBackend(depth)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(backend))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        client = DepthEstimatorClient(endpoint)
        assert client.healthy() is True

        rgb = np.zeros((12, 16, 3), dtype=np.uint8)
        out = client.estimate(rgb, fov_x=58.25)
        assert out.shape == (12, 16)
        assert out.dtype == np.float32
        assert np.isnan(out[0, 0])
        assert np.allclose(out[1:], depth[1:], atol=1e-6)
        assert backend.calls == [pytest.approx(58.25, abs=1e-4)]

        # Shape mismatch raises DepthEstimatorUnavailable
        with pytest.raises(DepthEstimatorUnavailable, match="does not match"):
            client.estimate(np.zeros((20, 20, 3), dtype=np.uint8))

        # Server 500 surfaces as DepthEstimatorUnavailable
        backend.fail = True
        with pytest.raises(DepthEstimatorUnavailable, match="500"):
            client.estimate(rgb)
    finally:
        server.shutdown()
        server.server_close()


def test_align_depth_to_table_recovers_scale_and_skips_non_tabletop() -> None:
    K, c2w, gt_depth, _ = _make_camera_setup()
    # Predict raw monocular depth 15% too close (true multiplicative factor = 1.15)
    raw_depth = (gt_depth / 1.15).astype(np.float32)

    aligned, scale, applied = perception.align_depth_to_table(raw_depth, K, c2w, table_z=0.76)
    assert applied is True
    assert scale == pytest.approx(1.15, abs=0.01)
    assert np.median(np.abs(aligned - gt_depth)) < 0.005

    # Synthetic wide-FOV overshoot (scale ~0.55) + residual affine Z-shift (+0.04 m)
    shifted_raw = ((gt_depth - 0.04) / 0.55).astype(np.float32)
    aligned_aff, scale_aff, applied_aff = perception.align_depth_to_table(shifted_raw, K, c2w, table_z=0.76)
    assert applied_aff is True
    assert 0.50 <= scale_aff <= 0.65
    assert np.median(np.abs(aligned_aff - gt_depth)) < 0.005

    # Upward-looking camera (no downward tabletop rays) must safely skip alignment
    c2w_up = c2w.copy()
    c2w_up[:3, 2] = np.array([0.0, 0.0, 1.0])
    c2w_up[:3, 1] = np.array([0.0, 1.0, 0.0])
    c2w_up[:3, 0] = np.array([1.0, 0.0, 0.0])
    unchanged, s_skip, app_skip = perception.align_depth_to_table(raw_depth, K, c2w_up, table_z=0.76)
    assert app_skip is False
    assert s_skip == 1.0
    assert np.allclose(unchanged, raw_depth)


def test_bimanual_toolset_default_off_and_monocular_depth_integration() -> None:
    K, c2w, gt_depth, bowl_mask = _make_camera_setup()
    raw_depth = (gt_depth / 1.15).astype(np.float32)

    # 1. Default-OFF: RGB-only without depth_estimator hides pixel_to_world and uses table_plane_rgb
    emb_off = _FakeBimanualEmbodiment(K, c2w)
    ts_off = BimanualPoseToolset(emb_off, emb_off.observe(depth=False), segmenter=_FakeSegmenter(bowl_mask))
    assert "pixel_to_world" not in {t.name for t in ts_off.tools()}
    res_off = ts_off.locate("bowl").data
    assert res_off["mode"] == "table_plane_rgb"

    # 2. Monocular depth ON alongside SAM3: pixel_to_world is hidden by default, opt-in via expose_pixel_to_world=True
    emb_default = _FakeBimanualEmbodiment(K, c2w)
    ts_default = BimanualPoseToolset(
        emb_default,
        emb_default.observe(depth=False),
        enable_depth=False,
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=_FakeDepthClient(raw_depth),
        align_monocular_depth=True,
    )
    assert "pixel_to_world" not in {t.name for t in ts_default.tools()}
    assert "pixel_to_world" not in ts_default.system_prompt()
    assert ts_default.system_prompt() == ts_off.system_prompt()
    assert ts_default.locate("bowl").data["mode"] == "monocular_depth"

    # 2b. Opt-in expose_pixel_to_world=True exposes pixel_to_world and shares per-obs depth cache
    emb = _FakeBimanualEmbodiment(K, c2w)
    depth_client = _FakeDepthClient(raw_depth)
    seg = _FakeSegmenter(bowl_mask)
    ts = BimanualPoseToolset(
        emb,
        emb.observe(depth=False),
        enable_depth=False,
        segmenter=seg,
        depth_estimator=depth_client,
        align_monocular_depth=True,
        expose_pixel_to_world=True,
    )
    tool_names = {t.name for t in ts.tools()}
    assert "pixel_to_world" in tool_names
    assert "locate" in tool_names
    assert "pixel_to_world" in ts.system_prompt()

    # locate measures true 3D top_z (~0.84 m) and center (0.05, 0.02, 0.84), NOT flat table_z (0.76)
    res = ts.locate("bowl").data
    assert res["mode"] == "monocular_depth"
    assert res["depth_scale"] == pytest.approx(1.15, abs=0.01)
    assert len(res["found"]) == 1
    found = res["found"][0]
    assert found["top_z"] == pytest.approx(0.84, abs=0.01)
    assert found["center"][0] == pytest.approx(0.05, abs=0.01)
    assert found["center"][1] == pytest.approx(0.02, abs=0.01)

    # pixel_to_world reuses the cached monocular depth map for the same obs
    rows, cols = np.nonzero(bowl_mask)
    mid = len(rows) // 2
    p2w = ts.pixel_to_world("cam_head", [[int(rows[mid]), int(cols[mid])]]).data
    assert p2w["mode"] == "monocular_depth"
    assert p2w["points"][0]["xyz"][2] == pytest.approx(0.84, abs=0.01)
    assert len(depth_client.calls) == 1  # cached across locate + pixel_to_world!

    # move_eef(ground_query=...) also uses cached monocular depth and advances obs
    mv = ts.move_eef(ground_arm="left", ground_query="bowl", ground_offset=[0.0, 0.0, 0.08]).data
    assert mv["outcome"] == "reached"
    assert mv["grounded"]["mode"] == "monocular_depth"
    assert len(depth_client.calls) == 1
    assert emb.last_targets is not None
    assert emb.last_targets["left"].pos[2] == pytest.approx(0.92, abs=0.01)

    # After motion (new obs), locate queries depth_estimator a second time
    ts.locate("bowl")
    assert len(depth_client.calls) == 2


def test_monocular_depth_unaligned_native_precedence_errors_and_hier() -> None:
    K, c2w, gt_depth, bowl_mask = _make_camera_setup()
    raw_depth = (gt_depth / 1.15).astype(np.float32)

    # Unaligned mode skips depth_scale
    emb_un = _FakeBimanualEmbodiment(K, c2w)
    ts_un = BimanualPoseToolset(
        emb_un,
        emb_un.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=_FakeDepthClient(raw_depth),
        align_monocular_depth=False,
    )
    res_un = ts_un.locate("bowl").data
    assert res_un["mode"] == "monocular_depth"
    assert "depth_scale" not in res_un

    # Native depth takes precedence and never invokes depth_estimator
    emb_gt = _FakeBimanualEmbodiment(K, c2w, native_depth=gt_depth)
    depth_unused = _FakeDepthClient(raw_depth)
    ts_gt = BimanualPoseToolset(
        emb_gt,
        emb_gt.observe(depth=True),
        enable_depth=True,
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=depth_unused,
    )
    assert ts_gt.locate("bowl").data["mode"] == "depth"
    assert depth_unused.calls == []

    # Depth service unavailable returns explicit error instead of silent fallback
    emb_err = _FakeBimanualEmbodiment(K, c2w)
    ts_err = BimanualPoseToolset(
        emb_err,
        emb_err.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=_FakeDepthClient(raw_depth, fail=True),
    )
    assert "error" in ts_err.locate("bowl").data
    assert "error" in ts_err.pixel_to_world("cam_head", [[60, 80]]).data

    # HierBimanualToolset forwards depth_estimator cleanly (pixel_to_world hidden by default with SAM3)
    emb_h = _FakeBimanualEmbodiment(K, c2w)
    ts_h = HierBimanualToolset(
        emb_h,
        emb_h.observe(depth=False),
        vla_policies=_DummyVLA(),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=_FakeDepthClient(raw_depth),
    )
    assert "pixel_to_world" not in {t.name for t in ts_h.tools()}
    assert ts_h.locate("bowl").data["mode"] == "monocular_depth"

    # Depth-only without SAM3 exposes pixel_to_world automatically
    emb_no_sam = _FakeBimanualEmbodiment(K, c2w)
    ts_no_sam = BimanualPoseToolset(
        emb_no_sam,
        emb_no_sam.observe(depth=False),
        segmenter=None,
        depth_estimator=_FakeDepthClient(raw_depth),
    )
    assert "pixel_to_world" in {t.name for t in ts_no_sam.tools()}
    assert "pixel_to_world" in ts_no_sam.system_prompt()

    # CLI flags parse cleanly (default expose_pixel_to_world=False, opt-in via --expose-pixel-to-world)
    args_def = agent_run.build_parser().parse_args(
        ["--mode", "pose", "--out", "/tmp/out", "--depth-endpoint", "http://127.0.0.1:8798"]
    )
    assert args_def.expose_pixel_to_world is False
    args = agent_run.build_parser().parse_args(
        ["--mode", "pose", "--out", "/tmp/out", "--depth-endpoint", "http://127.0.0.1:8798", "--no-depth-table-align", "--expose-pixel-to-world"]
    )
    assert args.depth_endpoint == "http://127.0.0.1:8798"
    assert args.no_depth_table_align is True
    assert args.expose_pixel_to_world is True


def test_monocular_depth_rejects_uncalibrated_view() -> None:
    K, c2w, gt_depth, bowl_mask = _make_camera_setup()
    # Replace depth with constant so log-ratio tabletop calibration fails (applied=False),
    # while the camera still sees the tabletop for table_plane_rgb fallback.
    bad_depth = np.full_like(gt_depth, 0.01, dtype=np.float32)

    emb = _FakeBimanualEmbodiment(K, c2w)
    depth_client = _FakeDepthClient(bad_depth)
    ts = BimanualPoseToolset(
        emb,
        emb.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=depth_client,
        align_monocular_depth=True,
        expose_pixel_to_world=True,
    )

    # locate refuses uncalibrated monocular depth and falls back to table_plane_rgb
    loc = ts.locate("bowl").data
    assert loc["mode"] == "table_plane_rgb"
    assert loc["depth_calibrated"] is False
    assert len(depth_client.calls) == 1

    # pixel_to_world returns explicit error instead of uncalibrated 3D coordinates (and reuses cache)
    p2w = ts.pixel_to_world("cam_head", [[60, 80]]).data
    assert "error" in p2w
    assert p2w["depth_calibrated"] is False
    assert len(depth_client.calls) == 1

    # move_eef(ground_query) also falls back cleanly instead of moving to uncalibrated raw depth
    mv = ts.move_eef(ground_arm="left", ground_query="bowl", ground_offset=[0.0, 0.0, 0.05]).data
    assert mv["grounded"].get("mode") != "monocular_depth"
    assert mv["grounded"]["depth_calibrated"] is False

    # Embodiment without table_z skips depth HTTP call when alignment is required
    emb_no_tbl = _FakeBimanualEmbodiment(K, c2w)
    emb_no_tbl.table_z = None  # type: ignore[assignment]
    depth_skip = _FakeDepthClient(gt_depth)
    ts_no_tbl = BimanualPoseToolset(
        emb_no_tbl,
        emb_no_tbl.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=depth_skip,
        align_monocular_depth=True,
        expose_pixel_to_world=True,
    )
    assert "error" in ts_no_tbl.locate("bowl").data
    p2w_no_tbl = ts_no_tbl.pixel_to_world("cam_head", [[60, 80]]).data
    assert "error" in p2w_no_tbl and p2w_no_tbl["depth_calibrated"] is False
    assert depth_skip.calls == []

    # Explicit --no-depth-table-align still allows raw monocular depth
    emb_raw = _FakeBimanualEmbodiment(K, c2w)
    ts_raw = BimanualPoseToolset(
        emb_raw,
        emb_raw.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=_FakeDepthClient(gt_depth),
        align_monocular_depth=False,
        expose_pixel_to_world=True,
    )
    assert ts_raw.locate("bowl").data["mode"] == "monocular_depth"
    assert ts_raw.pixel_to_world("cam_head", [[60, 80]]).data["mode"] == "monocular_depth"


def test_monocular_depth_head_only_default_and_preserves_two_view_prompt() -> None:
    K, c2w, gt_depth, bowl_mask = _make_camera_setup()
    raw_depth = (gt_depth / 1.15).astype(np.float32)

    emb = _FakeBimanualEmbodiment(K, c2w)
    depth_client = _FakeDepthClient(raw_depth)
    ts = BimanualPoseToolset(
        emb,
        emb.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=depth_client,
        align_monocular_depth=True,
        expose_pixel_to_world=True,
    )

    # Zero-prompt steering: default monocular depth does not alter base RGB prompt or add steering clauses
    ts_base = BimanualPoseToolset(emb, emb.observe(depth=False), segmenter=_FakeSegmenter(bowl_mask))
    ts_default_head = BimanualPoseToolset(
        emb, emb.observe(depth=False), segmenter=_FakeSegmenter(bowl_mask), depth_estimator=depth_client
    )
    assert ts_default_head.system_prompt() == ts_base.system_prompt()
    assert "when RGB-only" not in (ts.locate.__doc__ or "")

    # Default allowlist ('cam_head',) bypasses monocular depth on wrist cameras with zero HTTP calls
    wrist_loc = ts.locate("bowl", camera="cam_left_wrist").data
    assert wrist_loc["mode"] == "table_plane_rgb"
    assert "depth_calibrated" not in wrist_loc
    assert depth_client.calls == []

    wrist_p2w = ts.pixel_to_world("cam_left_wrist", [[60, 80]]).data
    assert "error" in wrist_p2w and "disabled on camera" in wrist_p2w["error"]
    assert depth_client.calls == []

    wrist_mv = ts.move_eef(
        ground_arm="left", ground_query="bowl", ground_camera="cam_left_wrist", ground_offset=[0.0, 0.0, 0.05]
    ).data
    assert wrist_mv["grounded"].get("mode") != "monocular_depth"
    assert "depth_calibrated" not in wrist_mv["grounded"]
    assert depth_client.calls == []

    # Head camera still uses calibrated monocular depth normally
    head_loc = ts.locate("bowl", camera="cam_head").data
    assert head_loc["mode"] == "monocular_depth"
    assert len(depth_client.calls) == 1

    # Opt-in monocular_depth_cameras=None enables all cameras (for ablation)
    emb_all = _FakeBimanualEmbodiment(K, c2w)
    depth_all = _FakeDepthClient(raw_depth)
    ts_all = BimanualPoseToolset(
        emb_all,
        emb_all.observe(depth=False),
        segmenter=_FakeSegmenter(bowl_mask),
        depth_estimator=depth_all,
        align_monocular_depth=True,
        monocular_depth_cameras=None,
    )
    assert ts_all.locate("bowl", camera="cam_left_wrist").data["mode"] == "monocular_depth"
    assert len(depth_all.calls) == 1

    # CLI --depth-cameras helper & argument parsing
    assert agent_run.parse_depth_cameras("cam_head") == ("cam_head",)
    assert agent_run.parse_depth_cameras("cam_head, cam_left_wrist") == ("cam_head", "cam_left_wrist")
    assert agent_run.parse_depth_cameras("all") is None
    args_all = agent_run.build_parser().parse_args(
        ["--mode", "pose", "--out", "/tmp/out", "--depth-endpoint", "http://127.0.0.1:8798", "--depth-cameras", "all"]
    )
    assert args_all.depth_cameras == "all"

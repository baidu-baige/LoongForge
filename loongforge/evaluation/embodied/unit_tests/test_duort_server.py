# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the optional DuoRT embodied evaluation server backend."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import multiprocessing as mp
from pathlib import Path
import socket
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import yaml

from loongforge.evaluation.embodied.orchestrator.config import apply_config
from loongforge.evaluation.embodied.orchestrator.server_manager import start_server
from loongforge.evaluation.embodied.protocol import PROTOCOL_VERSION
from loongforge.evaluation.embodied.servers import duort_server
from loongforge.evaluation.embodied.servers.duort_server import (
    DuoRTPredictActionModel,
    _coerce_gr00t_n17_statistics,
    _letterbox_uint8,
    _maybe_stage_gr00t_ckpt_dir,
    _maybe_stage_lingbot_ckpt_dir,
    _maybe_stage_pi05_ckpt_dir,
    _maybe_stage_xvla_ckpt_dir,
    _normalize_image_batch,
    _resolve_chunk_execute_steps,
    _resolve_duort_model_kwargs,
    _resolve_embodiment_tag,
    _resolve_initial_xvla_domain_id,
    _resolve_local_ckpt_without_config,
    _resolve_requested_horizon,
    _resolve_tokenizer_repo,
    _resolve_warmup_state_dim,
    _synthesize_pi05_config,
)
from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs
from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy
from loongforge.evaluation.embodied.servers.predict_action_interface import (
    call_predict_action,
    validate_predict_action_model,
)
from loongforge.evaluation.embodied.transport import PolicyClient, PolicyServer


@dataclass
class _FakeEncoding:
    ids: List[int]


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> _FakeEncoding:
        body = [ord(ch) + 100 for ch in text]
        return _FakeEncoding(ids=[2, *body] if add_special_tokens else body)


@dataclass
class _FakeProcessedObs:
    slow_obs: Any
    norm_state: Any = None
    fast_obs: Any = None
    prompt: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


@dataclass
class _FakeFastSpec:
    fast_obs_is_noise: bool = True


class _FakeShard:
    def __init__(self) -> None:
        self.domain_ids: List[int] = []

    def set_domain_id(self, domain_id: int) -> None:
        self.domain_ids.append(int(domain_id))


class _FakeChannel:
    window_frames: int = 1


class _FakeDeployment:
    def __init__(self, shard: _FakeShard) -> None:
        self.fast_shards = [shard]
        self.channel = _FakeChannel()


class _FakeProcessor:
    def __init__(
        self,
        *,
        camera_keys: Tuple[str, ...] = ("observation.images.image", "observation.images.image2"),
        state_mode: str = "none",
        action_mode: str = "none",
        slow_state_input: bool = True,
        default_action_horizon: Optional[int] = None,
        is_xvla: bool = False,
    ) -> None:
        self.camera_keys = camera_keys
        self.expected_num_cameras: Optional[int] = len(camera_keys) if camera_keys else None
        self.state_mode = state_mode
        self.action_mode = action_mode
        self.slow_state_input = slow_state_input
        self.default_action_horizon = default_action_horizon
        self.max_action_horizon: Optional[int] = None
        self.out_action_dim = 7
        self.tokenizer_repo = "default/tokenizer"
        self._tokenizer = _FakeTokenizer()
        self.observations: List[Dict[str, Any]] = []
        self.domain_ids: List[int] = []
        if is_xvla:
            self.set_domain_id = self._set_domain_id  # type: ignore[method-assign]

    def model_init_kwargs(self) -> Dict[str, Any]:
        return {}

    def _get_tokenizer(self) -> _FakeTokenizer:
        return self._tokenizer

    def _set_domain_id(self, domain_id: int) -> None:
        self.domain_ids.append(int(domain_id))

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = True,
    ) -> _FakeProcessedObs:
        import torch

        self.observations.append(obs)
        imgs = obs["images"]
        if isinstance(imgs, dict):
            ordered = [np.asarray(imgs[k], dtype=np.uint8) for k in self.camera_keys]
        else:
            ordered = [np.asarray(v, dtype=np.uint8) for v in imgs]
        stacked = torch.stack([torch.from_numpy(v).permute(2, 0, 1) for v in ordered], dim=0)
        raw_state = obs.get("state")
        norm_state = (
            torch.as_tensor(raw_state, dtype=torch.float32).flatten() if raw_state is not None else None
        )
        fast_obs = obs.get("fast_obs")
        if fast_obs is None and not fast_obs_is_noise:
            if norm_state is None:
                raise ValueError("missing state")
            fast_obs = norm_state[: fast_obs_shape[0]]
        return _FakeProcessedObs(
            slow_obs=stacked,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=str(obs.get("prompt", "")),
            context={"prompt": obs.get("prompt")},
        )

    def postprocess_actions(self, chunk: Any, *, horizon: Optional[int] = None, context: Any = None) -> Any:
        del context
        out = chunk.detach().cpu().float()
        if horizon is not None:
            out = out[:horizon]
        return out


class _FakeEngine:
    def __init__(
        self,
        *,
        num_streams: int = 2,
        slow_obs_shape: Tuple[int, ...] = (2, 3, 16, 16),
        fast_obs_shape: Tuple[int, ...] = (6, 8),
        horizon_steps: int = 6,
        action_dim: int = 8,
        fast_obs_is_noise: bool = True,
    ) -> None:
        self.num_streams = num_streams
        self.slow_obs_shape = slow_obs_shape
        self.fast_obs_shape = fast_obs_shape
        self.horizon_steps = horizon_steps
        self.action_dim = action_dim
        self._fast_spec = _FakeFastSpec(fast_obs_is_noise=fast_obs_is_noise)
        self.shard = _FakeShard()
        self.deployment = _FakeDeployment(self.shard)
        self.calls: List[Dict[str, Any]] = []
        self.stopped = False

    def _slow_stage0_for_stream(self, stream_id: int) -> None:
        del stream_id
        return None

    def infer_batch(
        self,
        slow_batch: Any,
        fast_batch: Any,
        *,
        prompts: List[Any],
        states: Optional[List[Any]] = None,
        stream_ids: Optional[List[int]] = None,
        wait_slow: bool = True,
        cpu: bool = True,
    ) -> Any:
        import torch

        self.calls.append(
            {
                "batch_size": int(slow_batch.shape[0]),
                "prompts": list(prompts),
                "states": states,
                "stream_ids": list(stream_ids or []),
                "wait_slow": wait_slow,
                "cpu": cpu,
                "has_fast_batch": fast_batch is not None,
            }
        )
        bsz = int(slow_batch.shape[0])
        out = torch.zeros((bsz, self.horizon_steps, self.action_dim), dtype=torch.float32)
        for i in range(bsz):
            pixel_mark = float(slow_batch[i, 0, 0, 0, 0].item())
            noise_mark = float(fast_batch[i].reshape(-1)[0].item()) if fast_batch is not None else 0.0
            out[i, :, 0] = pixel_mark
            out[i, :, 1] = noise_mark
        return out

    def stop(self) -> None:
        self.stopped = True


def test_server_manager_dispatches_duort_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``model.backend: duort`` routes ``start_server`` to ``duort_server --config``."""
    captured: Dict[str, Any] = {}

    def fake_popen(command, **kwargs):  # noqa: ANN001
        captured["command"] = command
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr("loongforge.evaluation.embodied.orchestrator.server_manager.subprocess.Popen", fake_popen)

    ns = argparse.Namespace(
        config=str(tmp_path / "eval.yaml"),
        server_kind="mock",
        server_python="/opt/duort/bin/python",
        server_log=str(tmp_path / "policy_server.log"),
        loongforge_root=str(tmp_path),
        eval_root=str(tmp_path / "eval"),
        ld_library_path="",
        mujoco_gl="",
        pyopengl_platform="",
        libero_config_path="",
    )
    apply_config(ns, {"model": {"backend": "duort"}})
    assert ns.server_kind == "duort"

    start_server(ns)
    assert captured["command"] == [
        "/opt/duort/bin/python",
        "-m",
        "loongforge.evaluation.embodied.servers.duort_server",
        "--config",
        str(tmp_path / "eval.yaml"),
    ]


def test_config_boundary_helpers_without_torch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify pure-Python config, tokenizer, horizon, domain_id, pi05 options, and boundary guards."""
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="Unsupported DuoRT images type"):
        _normalize_image_batch({"primary": img, "left": img}, ["pick"])
    with pytest.raises(TypeError, match="Unsupported DuoRT image sample type"):
        _normalize_image_batch([{"primary": img, "left": img}], ["pick"])

    with pytest.raises(ValueError, match="random_init=false"):
        duort_server.build_duort_model_spec(EvalServerArgs(model_type="pi05", random_init=True), {})
    with pytest.raises(ValueError, match="requires server.ckpt_path"):
        duort_server.build_duort_model_spec(EvalServerArgs(model_type="pi05"), {})
    with pytest.raises(ValueError, match="GR00T-N1.6"):
        duort_server.build_duort_model_spec(
            EvalServerArgs(model_type="gr00tn1d6", ckpt_path="/fake/ckpt"), {}
        )
    with pytest.raises(ValueError, match="Unsupported model.model_type='fastwam'"):
        duort_server.build_duort_model_spec(
            EvalServerArgs(model_type="fastwam", ckpt_path="/fake/ckpt"), {}
        )
    with pytest.raises(ValueError, match="Invalid eval_image_normalize_mode"):
        duort_server.build_duort_model_spec(
            EvalServerArgs(model_type="pi05", ckpt_path="/fake/ckpt", eval_image_normalize_mode="bogus"),
            {},
        )
    with pytest.raises(ValueError, match="Invalid pi05 prompt_format"):
        duort_server.build_duort_model_spec(
            EvalServerArgs(model_type="pi05", ckpt_path="/fake/ckpt"),
            {"prompt_format": "chatml"},
        )
    with pytest.raises(ValueError, match="Invalid eval_normalization_mode"):
        duort_server.build_duort_model_spec(
            EvalServerArgs(model_type="pi05", ckpt_path="/fake/ckpt"),
            {"eval_normalization_mode": "quantile"},
        )

    proc = _FakeProcessor(camera_keys=("cam0", "cam1", "cam2"))
    kw_pi = _resolve_duort_model_kwargs(
        EvalServerArgs(model_type="pi05", tokenizer_path="/local/paligemma"),
        {"action_horizon": 15, "view_layout": "droid"},
        {},
        proc,
        raw_bench_dict={"name": "robolab"},
        ckpt_cfg={},
    )
    assert kw_pi == {
        "tokenizer_repo": "/local/paligemma",
        "chunk_size": 15,
        "prompt_len": 200,
        "num_cameras": 2,
    }
    assert proc.tokenizer_repo == "/local/paligemma"
    assert proc.camera_keys == ("cam0", "cam1")
    assert proc.expected_num_cameras == 2

    proc_ms = _FakeProcessor(camera_keys=("cam0", "cam1", "cam2"))
    kw_ms = _resolve_duort_model_kwargs(
        EvalServerArgs(model_type="pi05"),
        {},
        {},
        proc_ms,
        raw_bench_dict={"name": "maniskill"},
        ckpt_cfg={"tokenizer_max_length": 256},
    )
    assert kw_ms["num_cameras"] == 1
    assert kw_ms["prompt_len"] == 256
    assert proc_ms.camera_keys == ("cam0",)

    monkeypatch.setenv("QWEN3VL_PATH", "/local/qwen3vl_4b")
    assert (
        _resolve_tokenizer_repo(EvalServerArgs(model_type="lingbot_vla_v2"), {}, {})
        == "/local/qwen3vl_4b"
    )
    assert (
        _resolve_tokenizer_repo(
            EvalServerArgs(model_type="gr00tn1d7"),
            {"model_name": "/local/cosmos_reason2"},
            {},
        )
        == "/local/cosmos_reason2"
    )

    # X-VLA domain_id resolution including robot_type and libero_* suite normalization.
    assert _resolve_initial_xvla_domain_id({"domain_id": 3}, {"domain_id": 6, "name": "libero"}) == 3
    assert _resolve_initial_xvla_domain_id({"domain_id": -1}, {"domain_id": 6, "name": "libero"}) == 6
    assert _resolve_initial_xvla_domain_id({"domain_id": -1, "robot_type": "AIR-AGILEX"}, {"name": "libero"}) == 10
    assert _resolve_initial_xvla_domain_id({}, {"name": "libero_spatial"}) == 3

    xvla_proc = _FakeProcessor(default_action_horizon=10, is_xvla=True)
    assert _resolve_requested_horizon("xvla", {"num_actions": 30}, xvla_proc, 30) == 30
    assert _resolve_requested_horizon("xvla", {}, xvla_proc, 30) == 30
    assert _resolve_chunk_execute_steps(EvalServerArgs(model_type="xvla", chunk_execute_steps=-1)) == 0
    assert _resolve_chunk_execute_steps(EvalServerArgs(model_type="xvla", chunk_execute_steps=0)) == 10

    assert _resolve_embodiment_tag(EvalServerArgs(model_type="pi05"), {}, {}, tmp_path) is None
    (tmp_path / "statistics.json").write_text('{"new_embodiment": {}}', encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(
        '{"processor_kwargs": {"modality_configs": {"new_embodiment": {}}}}',
        encoding="utf-8",
    )
    assert (
        _resolve_embodiment_tag(
            EvalServerArgs(model_type="gr00tn1d7", embodiment_tag="robodojo_arx_x5"), {}, {}, tmp_path
        )
        == "new_embodiment"
    )
    override_robodojo_stats = tmp_path / "robodojo_lerobot_stats.json"
    override_robodojo_stats.write_text('{"observation.state": {}, "action": {}}', encoding="utf-8")
    assert (
        _resolve_embodiment_tag(
            EvalServerArgs(
                model_type="gr00tn1d7",
                embodiment_tag="robodojo_arx_x5",
                dataset_statistics_path=str(override_robodojo_stats),
            ),
            {},
            {},
            tmp_path,
        )
        == "robodojo_arx_x5"
    )
    assert (
        _resolve_embodiment_tag(
            EvalServerArgs(
                model_type="gr00tn1d7",
                embodiment_tag="robodojo_arx_x5",
                dataset_statistics_path=str(tmp_path / "missing_stats.json"),
            ),
            {},
            {},
            tmp_path,
        )
        == "robodojo_arx_x5"
    )
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_kwargs": {
                    "modality_configs": {
                        "new_embodiment": {"state": {"modality_keys": ["single_arm", "gripper"]}}
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        _resolve_embodiment_tag(
            EvalServerArgs(model_type="gr00tn1d7", embodiment_tag="robodojo_arx_x5"), {}, {}, tmp_path
        )
        == "robodojo_arx_x5"
    )
    fake_eng = _FakeEngine(fast_obs_is_noise=True)
    assert _resolve_warmup_state_dim(proc, fake_eng, {}, True, delta_action_dims=7, model_type="pi05") == 7
    assert (
        _resolve_warmup_state_dim(
            proc,
            fake_eng,
            {"state_dim": 7, "state_encoding": ""},
            True,
            delta_action_dims=0,
            model_type="pi05",
        )
        == 0
    )


def test_checkpoint_staging_for_lingbot_xvla_and_gr00t(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify symlinked checkpoint staging for LingBot hf_ckpt, X-VLA tokenizer_path, and GR00T stats/configs."""
    # 1. LingBot-VLA v2 .../checkpoints/global_step_50000/hf_ckpt layout.
    run_root = tmp_path / "lingbot_run"
    hf_ckpt = run_root / "checkpoints" / "global_step_50000" / "hf_ckpt"
    hf_ckpt.mkdir(parents=True)
    (hf_ckpt / "config.json").write_text('{"model_type": "lingbot_vla_v2"}', encoding="utf-8")
    (hf_ckpt / "model.safetensors").write_bytes(b"stub")
    (run_root / "lingbotvla_cli.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {"tokenizer_path": "/local/qwen3vl_from_cli"},
                "data": {"cameras": ["cam_high", "cam_left_wrist", "cam_right_wrist"], "img_size": 256},
            }
        ),
        encoding="utf-8",
    )
    fake_lingbot_repo = tmp_path / "lingbot_repo"
    (fake_lingbot_repo / "configs" / "robot_configs").mkdir(parents=True)
    (fake_lingbot_repo / "assets").mkdir(parents=True)
    (fake_lingbot_repo / "configs" / "robot_configs" / "robotwin.yaml").write_text(
        yaml.safe_dump({"states": ["q"], "actions": ["q"], "norm_stats": "assets/robotwin_stats.json"}),
        encoding="utf-8",
    )
    (fake_lingbot_repo / "assets" / "robotwin_stats.json").write_text(
        json.dumps({"norm_stats": {"action.q": {"mean": [0.0], "std": [1.0]}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("LINGBOTVLA_ROOT", str(fake_lingbot_repo))

    staged_lb, temp_lb, fallback_tok = _maybe_stage_lingbot_ckpt_dir(
        EvalServerArgs(model_type="lingbot_vla_v2", ckpt_path=str(hf_ckpt)),
        {},
        {"model_type": "lingbot_vla_v2"},
        hf_ckpt,
    )
    assert temp_lb is not None
    assert fallback_tok == "/local/qwen3vl_from_cli"
    assert (staged_lb / "lingbotvla_cli.yaml").is_file()
    assert (staged_lb / "robot_config.yaml").is_file()
    assert (staged_lb / "norm_stats.json").is_file()
    assert (staged_lb / "model.safetensors").is_file()

    # Already-complete LingBot post-train directory returns in-place while preserving fallback tokenizer_path.
    in_place_lb, in_place_tmp, in_place_tok = _maybe_stage_lingbot_ckpt_dir(
        EvalServerArgs(model_type="lingbot_vla_v2", ckpt_path=str(staged_lb)),
        {},
        {"model_type": "lingbot_vla_v2"},
        staged_lb,
    )
    assert in_place_lb == staged_lb
    assert in_place_tmp is None
    assert in_place_tok == "/local/qwen3vl_from_cli"
    temp_lb.cleanup()
    assert not staged_lb.exists()

    # LingBot checkpoint with training/ subdirectory + dataset_statistics_path override discovers sibling YAMLs
    # inside training/ and excludes training/ from the staged dir so overrides are not shadowed.
    lb_train_ckpt = tmp_path / "lingbot_with_training_dir"
    (lb_train_ckpt / "training").mkdir(parents=True)
    (lb_train_ckpt / "model.safetensors").write_bytes(b"stub")
    (lb_train_ckpt / "training" / "cli.yaml").write_text(
        yaml.safe_dump({"model": {"tokenizer_path": "/tok/from_train_dir"}, "data": {"cameras": ["cam_high"]}}),
        encoding="utf-8",
    )
    (lb_train_ckpt / "training" / "robotwin.yaml").write_text(
        yaml.safe_dump({"states": ["q"], "actions": ["q"]}),
        encoding="utf-8",
    )
    (lb_train_ckpt / "training" / "norm_stats.json").write_text(
        json.dumps({"norm_stats": {"action.q": {"mean": [99.0], "std": [1.0]}}}),
        encoding="utf-8",
    )
    override_lb_stats = tmp_path / "override_lingbot_stats.json"
    override_lb_stats.write_text(
        json.dumps({"norm_stats": {"action.q": {"mean": [0.0], "std": [1.0]}}}),
        encoding="utf-8",
    )
    ov_lb_dir, ov_lb_tmp, ov_lb_tok = _maybe_stage_lingbot_ckpt_dir(
        EvalServerArgs(
            model_type="lingbot_vla_v2",
            ckpt_path=str(lb_train_ckpt),
            dataset_statistics_path=str(override_lb_stats),
        ),
        {},
        {"model_type": "lingbot_vla_v2"},
        lb_train_ckpt,
    )
    assert ov_lb_tmp is not None
    assert ov_lb_tok == "/tok/from_train_dir"
    assert not (ov_lb_dir / "training").exists()
    assert (ov_lb_dir / "norm_stats.json").resolve() == override_lb_stats.resolve()
    ov_lb_tmp.cleanup()

    # LingBot model.robot_config_path resolves <repo>/assets/... via .resolve().parents[2] even via symlink.
    monkeypatch.delenv("LINGBOTVLA_ROOT", raising=False)
    symlink_rc = tmp_path / "robotwin_link.yaml"
    symlink_rc.symlink_to(fake_lingbot_repo / "configs" / "robot_configs" / "robotwin.yaml")
    explicit_rc_lb, explicit_rc_tmp, _ = _maybe_stage_lingbot_ckpt_dir(
        EvalServerArgs(model_type="lingbot_vla_v2", ckpt_path=str(hf_ckpt)),
        {"robot_config_path": str(symlink_rc)},
        {"model_type": "lingbot_vla_v2"},
        hf_ckpt,
    )
    assert explicit_rc_tmp is not None
    assert (explicit_rc_lb / "norm_stats.json").resolve() == (
        fake_lingbot_repo / "assets" / "robotwin_stats.json"
    ).resolve()
    explicit_rc_tmp.cleanup()

    # Standalone LingBot checkpoint with visual input_features and no post-train files returns in-place.
    standalone_lb = tmp_path / "lingbot_standalone"
    standalone_lb.mkdir()
    (standalone_lb / "model.safetensors").write_bytes(b"stub")
    sa_dir, sa_tmp, _ = _maybe_stage_lingbot_ckpt_dir(
        EvalServerArgs(model_type="lingbot_vla_v2", ckpt_path=str(standalone_lb)),
        {},
        {"model_type": "lingbot_vla_v2", "input_features": {"observation.images.cam_high": {"type": "VISUAL"}}},
        standalone_lb,
    )
    assert sa_dir == standalone_lb
    assert sa_tmp is None

    # Float [0, 1] and CHW images normalize to uint8 HWC without truncation.
    float_chw = np.full((3, 16, 16), 0.5, dtype=np.float32)
    norm_batch = _normalize_image_batch(float_chw, "pick")
    assert norm_batch[0][0].shape == (16, 16, 3)
    assert norm_batch[0][0].dtype == np.uint8
    assert int(norm_batch[0][0][0, 0, 0]) == 128
    lb_same_ar = _letterbox_uint8(np.full((16, 16, 3), 0.5, dtype=np.float32), (16, 16))
    assert lb_same_ar.dtype == np.uint8
    assert int(lb_same_ar[0, 0, 0]) == 128
    with pytest.raises(ValueError, match="3-channel RGB"):
        _normalize_image_batch(np.zeros((16, 16, 2), dtype=np.uint8), "pick")

    # PyTorch (.pt)-only, DCP, and unmerged LoRA local checkpoint directories are rejected explicitly.
    pt_only_ckpt = tmp_path / "gr00t_pt_only"
    pt_only_ckpt.mkdir()
    (pt_only_ckpt / "pytorch_model.pt").write_bytes(b"stub")
    (pt_only_ckpt / "policy_preprocessor_step_0.safetensors").write_bytes(b"stub")
    with pytest.raises(ValueError, match="--save-format safetensors"):
        _resolve_local_ckpt_without_config(
            EvalServerArgs(model_type="gr00tn1d7", ckpt_path=str(pt_only_ckpt)),
            {"type": "gr00tn1d7"},
            {},
            pt_only_ckpt,
        )
    dcp_ckpt = tmp_path / "pi05_dcp"
    (dcp_ckpt / "dcp").mkdir(parents=True)
    (dcp_ckpt / "dcp" / ".metadata").write_bytes(b"stub")
    with pytest.raises(ValueError, match="Distributed Checkpoint"):
        _resolve_local_ckpt_without_config(
            EvalServerArgs(model_type="pi05", ckpt_path=str(dcp_ckpt)),
            {"type": "pi05"},
            {},
            dcp_ckpt,
        )
    lora_ckpt = tmp_path / "pi05_lora"
    lora_ckpt.mkdir()
    (lora_ckpt / "adapter_model.safetensors").write_bytes(b"stub")
    with pytest.raises(ValueError, match="LoRA adapter"):
        _resolve_local_ckpt_without_config(
            EvalServerArgs(model_type="pi05", ckpt_path=str(lora_ckpt)),
            {"type": "pi05"},
            {},
            lora_ckpt,
        )

    # 2. LoongForge-saved X-VLA steps_<N>/ checkpoint without config.json + server.tokenizer_path directory.
    xvla_ckpt = tmp_path / "xvla_steps_5000"
    xvla_tok = tmp_path / "xvla_pt"
    xvla_ckpt.mkdir()
    xvla_tok.mkdir()
    (xvla_ckpt / "model.safetensors").write_bytes(b"stub")
    (xvla_tok / "config.json").write_text(
        json.dumps(
            {
                "type": "xvla",
                "hidden_size": 1024,
                "num_actions": 30,
                "normalization_mapping": {"ACTION": "MEAN_STD"},
                "input_features": {"observation.state": {"shape": [8]}},
                "domain_id": 9,
                "resize_imgs_with_padding": [224, 224],
            }
        ),
        encoding="utf-8",
    )
    (xvla_tok / "preprocessor_config.json").write_text('{"do_center_crop": true}', encoding="utf-8")
    (xvla_tok / "processor_config.json").write_text('{"language_max_length": 64}', encoding="utf-8")
    (xvla_tok / "policy_preprocessor.json").write_text('{"steps": []}', encoding="utf-8")
    (xvla_tok / "policy_postprocessor.json").write_text('{"steps": []}', encoding="utf-8")
    xvla_args = EvalServerArgs(model_type="xvla", ckpt_path=str(xvla_ckpt), tokenizer_path=str(xvla_tok))
    xvla_synth = _resolve_local_ckpt_without_config(
        xvla_args,
        {"type": "xvla", "backend": "duort", "action_horizon": 20, "domain_id": -1},
        {},
        xvla_ckpt,
    )
    assert xvla_synth is not None
    xvla_cfg, _ = xvla_synth
    assert xvla_cfg["model_type"] == "xvla"
    assert xvla_cfg["num_actions"] == 20
    assert "backend" not in xvla_cfg
    assert "normalization_mapping" not in xvla_cfg
    assert "input_features" not in xvla_cfg
    assert "domain_id" not in xvla_cfg
    assert "resize_imgs_with_padding" not in xvla_cfg
    staged_xv, temp_xv = _maybe_stage_xvla_ckpt_dir(xvla_ckpt, str(xvla_tok), ckpt_cfg=xvla_cfg)
    assert temp_xv is not None
    assert (staged_xv / "config.json").is_file()
    assert (staged_xv / "preprocessor_config.json").is_file()
    assert (staged_xv / "processor_config.json").is_file()
    assert not (staged_xv / "policy_preprocessor.json").exists()
    assert not (staged_xv / "policy_postprocessor.json").exists()
    temp_xv.cleanup()

    # 3. LoongForge-saved GR00T-N1.7 steps_<N>/ checkpoint without config.json + external LeRobot statistics.
    gr00t_ckpt = tmp_path / "gr00t_steps_5000"
    gr00t_ckpt.mkdir()
    (gr00t_ckpt / "model.safetensors").write_bytes(b"stub")
    (gr00t_ckpt / "processor_config.json").write_text(
        json.dumps({"processor_kwargs": {"crop_fraction": 0.95, "use_percentiles": True}}),
        encoding="utf-8",
    )
    lerobot_stats = {
        "observation.state": {"q01": [-1.0] * 8, "q99": [1.0] * 8, "min": [-1.0] * 8, "max": [1.0] * 8},
        "action": {"q01": [-2.0] * 7, "q99": [2.0] * 7, "min": [-2.0] * 7, "max": [2.0] * 7},
    }
    ext_stats_file = tmp_path / "lerobot_stats.json"
    ext_stats_file.write_text(json.dumps(lerobot_stats), encoding="utf-8")

    coerced = _coerce_gr00t_n17_statistics(lerobot_stats, "libero_sim")
    assert len(coerced["libero_sim"]["state"]["gripper"]["q01"]) == 2
    assert len(coerced["libero_sim"]["action"]["gripper"]["q99"]) == 1

    gr00t_args = EvalServerArgs(
        model_type="gr00tn1d7",
        ckpt_path=str(gr00t_ckpt),
        embodiment_tag="libero_sim",
        dataset_statistics_path=str(ext_stats_file),
    )
    gr00t_synth = _resolve_local_ckpt_without_config(
        gr00t_args,
        {"type": "gr00tn1d7", "backend": "duort", "action_horizon": 40},
        {},
        gr00t_ckpt,
    )
    assert gr00t_synth is not None
    gr00t_cfg, _ = gr00t_synth
    assert gr00t_cfg["model_type"] == "gr00t_n1_7"
    assert "type" not in gr00t_cfg
    assert "backend" not in gr00t_cfg
    staged_gr, temp_gr = _maybe_stage_gr00t_ckpt_dir(
        gr00t_args,
        gr00t_ckpt,
        "libero_sim",
        ckpt_cfg=gr00t_cfg,
    )
    assert temp_gr is not None
    assert (staged_gr / "config.json").is_file()
    staged_proc = json.loads((staged_gr / "processor_config.json").read_text(encoding="utf-8"))
    assert staged_proc["processor_kwargs"]["crop_fraction"] == 0.95
    assert "libero_sim" in staged_proc["processor_kwargs"]["modality_configs"]
    staged_emb = json.loads((staged_gr / "embodiment_id.json").read_text(encoding="utf-8"))
    assert staged_emb["robodojo_arx_x5"] == 10
    temp_gr.cleanup()

    # GR00T-N1.7 checkpoint that already has modality_configs[tag] & statistics[tag] with null crop_fraction
    # and use_albumentations_transforms stages crop_fraction=0.95 & use_albumentations, then becomes a no-op.
    mod_present_gr = tmp_path / "gr00t_mod_present"
    mod_present_gr.mkdir()
    (mod_present_gr / "config.json").write_text('{"model_type": "gr00t_n1_7"}', encoding="utf-8")
    (mod_present_gr / "statistics.json").write_text(json.dumps(coerced), encoding="utf-8")
    (mod_present_gr / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_kwargs": {
                    "crop_fraction": None,
                    "use_albumentations_transforms": False,
                    "modality_configs": {"libero_sim": {"state": {}}},
                }
            }
        ),
        encoding="utf-8",
    )
    staged_mp_gr, temp_mp_gr = _maybe_stage_gr00t_ckpt_dir(
        EvalServerArgs(model_type="gr00tn1d7", ckpt_path=str(mod_present_gr), embodiment_tag="libero_sim"),
        mod_present_gr,
        "libero_sim",
    )
    assert temp_mp_gr is not None
    mp_proc = json.loads((staged_mp_gr / "processor_config.json").read_text(encoding="utf-8"))
    assert mp_proc["processor_kwargs"]["crop_fraction"] == 0.95
    assert mp_proc["processor_kwargs"]["use_albumentations"] is False
    noop_gr, noop_tmp = _maybe_stage_gr00t_ckpt_dir(
        EvalServerArgs(model_type="gr00tn1d7", ckpt_path=str(staged_mp_gr), embodiment_tag="libero_sim"),
        staged_mp_gr,
        "libero_sim",
    )
    assert noop_gr == staged_mp_gr
    assert noop_tmp is None
    temp_mp_gr.cleanup()

    # GR00T-N1.7 checkpoint with no processor_config.json defaults staged crop_fraction to 0.95.
    bare_gr_ckpt = tmp_path / "gr00t_bare"
    bare_gr_ckpt.mkdir()
    (bare_gr_ckpt / "config.json").write_text('{"model_type": "gr00t_n1_7"}', encoding="utf-8")
    staged_bare_gr, temp_bare_gr = _maybe_stage_gr00t_ckpt_dir(
        EvalServerArgs(
            model_type="gr00tn1d7",
            ckpt_path=str(bare_gr_ckpt),
            embodiment_tag="libero_sim",
            dataset_statistics_path=str(ext_stats_file),
        ),
        bare_gr_ckpt,
        "libero_sim",
    )
    assert temp_bare_gr is not None
    bare_proc = json.loads((staged_bare_gr / "processor_config.json").read_text(encoding="utf-8"))
    assert bare_proc["processor_kwargs"]["crop_fraction"] == 0.95
    temp_bare_gr.cleanup()

    # 4. Pi0.5 config.json-less checkpoint staging + embedded-stats stripping when dataset_statistics_path is set.
    pi05_ckpt = tmp_path / "pi05_steps_1000"
    pi05_ckpt.mkdir()
    (pi05_ckpt / "model.safetensors").write_bytes(b"stub")
    (pi05_ckpt / "norm_stats.json").write_text('{"norm_stats": {}}', encoding="utf-8")
    (pi05_ckpt / "policy_preprocessor_step_0.safetensors").write_bytes(b"stub")
    pi05_ext_stats = tmp_path / "pi05_stats.json"
    pi05_ext_stats.write_text('{"observation.state": {}, "action": {}}', encoding="utf-8")
    synth_cfg = {**_synthesize_pi05_config({"action_horizon": 25}), "normalization_mapping": {"ACTION": "MEAN_STD"}}
    staged_pi_cfg, staged_pi_dir, temp_pi = _maybe_stage_pi05_ckpt_dir(
        EvalServerArgs(model_type="pi05", ckpt_path=str(pi05_ckpt), dataset_statistics_path=str(pi05_ext_stats)),
        synth_cfg,
        pi05_ckpt,
    )
    assert temp_pi is not None
    assert "normalization_mapping" not in staged_pi_cfg
    assert (staged_pi_dir / "config.json").is_file()
    assert (staged_pi_dir / "model.safetensors").is_file()
    assert not (staged_pi_dir / "norm_stats.json").exists()
    assert not (staged_pi_dir / "policy_preprocessor_step_0.safetensors").exists()
    temp_pi.cleanup()

    openpi_raw_stats = tmp_path / "openpi_norm_stats.json"
    openpi_raw_stats.write_text('{"norm_stats": {"state": {}, "actions": {}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="containing an 'action' statistics mapping"):
        _maybe_stage_pi05_ckpt_dir(
            EvalServerArgs(
                model_type="pi05",
                ckpt_path=str(pi05_ckpt),
                dataset_statistics_path=str(openpi_raw_stats),
            ),
            synth_cfg,
            pi05_ckpt,
        )

    # Stat-free eval_normalization_mode="identity" strips embedded Pi0.5 normalizer artifacts without external stats.
    id_pi_cfg, id_pi_dir, id_pi_tmp = _maybe_stage_pi05_ckpt_dir(
        EvalServerArgs(model_type="pi05", ckpt_path=str(pi05_ckpt), eval_normalization_mode="identity"),
        synth_cfg,
        pi05_ckpt,
    )
    assert id_pi_tmp is not None
    assert "normalization_mapping" not in id_pi_cfg
    assert not (id_pi_dir / "norm_stats.json").exists()
    id_pi_tmp.cleanup()


def test_duort_model_conforms_and_supports_subbatch_mask_seeds_stats_and_deltas(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify contract conformance, masked-camera dropping, prompt_format, seeds, stats, and delta_action_dims."""
    pytest.importorskip("torch")
    engine = _FakeEngine(num_streams=2, slow_obs_shape=(2, 3, 16, 16), fast_obs_shape=(6, 8))
    processor = _FakeProcessor(
        camera_keys=("cam_head", "cam_wrist"),
        state_mode="none",
        action_mode="none",
    )
    with pytest.raises(ValueError, match="Invalid eval_normalization_mode"):
        DuoRTPredictActionModel(engine=engine, processor=processor, normalization_mode="bogus")

    cleaned_up = {"called": False}
    model = DuoRTPredictActionModel(
        engine=engine,
        processor=processor,
        raw_config={"type": "pi05", "image_resolution": [16, 16]},
        action_horizon=6,
        chunk_execute_steps=4,
        delta_action_dims=3,
        normalization_mode="mean_std",
        pi05_prompt_format="task_action",
        uses_lerobot_letterbox=True,
        cleanup_callback=lambda: cleaned_up.__setitem__("called", True),
    )
    validate_predict_action_model(model)

    stats = {
        "observation.state": {"mean": [10.0] * 8, "std": [2.0] * 8},
        "action": {"mean": [1.0] * 8, "std": [0.5] * 8},
    }
    # Pass 2 real views + 1 masked view (or 2 real views with image_mask=[True, True, False]):
    # masked slots must be dropped, never zero-filled into active camera slots.
    views_0 = [
        np.full((16, 24, 3), 20, dtype=np.uint8),
        np.full((16, 16, 3), 40, dtype=np.uint8),
        np.full((16, 16, 3), 99, dtype=np.uint8),
    ]
    views_1 = [np.full((16, 16, 3), 60, dtype=np.uint8), np.full((16, 16, 3), 80, dtype=np.uint8)]
    views_2 = [np.full((16, 16, 3), 100, dtype=np.uint8), np.full((16, 16, 3), 120, dtype=np.uint8)]

    raw_states = np.full((3, 8), 14.0, dtype=np.float32)
    out_a = model.predict_action(
        images=[views_0, views_1, views_2],
        instructions=["task-0", "task-1", "task-2"],
        state=raw_states,
        dataset_stats=stats,
        image_mask=[True, True, False],
        seeds=[11, 22, 11],
    )
    assert [call["batch_size"] for call in engine.calls] == [2, 1]
    assert out_a.shape == (3, 4, 8)
    assert np.allclose(out_a[0, :, 1], out_a[2, :, 1])
    assert not np.allclose(out_a[0, :, 1], out_a[1, :, 1])
    assert np.allclose(processor.observations[0]["state"], 2.0)
    assert np.allclose(out_a[:, :, 2], 15.0)
    assert np.allclose(out_a[:, :, 3], 1.0)
    # Stateful pi05 prompt discretizes only the unpadded 8D state (no 32D '128' zero-padding, >1.0 -> 255).
    expected_stateful_prompt = f"Task: task-0, State: {' '.join(['255'] * 8)};\nAction: "
    assert engine.calls[0]["prompts"][0] == [2, *[ord(ch) + 100 for ch in expected_stateful_prompt]]
    assert engine.calls[0]["states"] is None
    assert set(processor.observations[0]["images"].keys()) == {"cam_head", "cam_wrist"}
    assert int(processor.observations[0]["images"]["cam_wrist"].max()) == 40
    assert processor.observations[0]["images"]["cam_head"].shape == (16, 16, 3)
    assert int(processor.observations[0]["images"]["cam_head"][0, 0, 0]) == 0

    with pytest.raises(ValueError, match="delta_action_dims > 0 requires raw proprioceptive state"):
        model.predict_action(images=[views_1], instructions=["pick"], state=None, dataset_stats=stats)

    with caplog.at_level(logging.WARNING):
        single = call_predict_action(
            model,
            images=[views_1],
            instructions=["pick"],
            state=np.full(8, 14.0, dtype=np.float32),
            dataset_stats=stats,
            action_dim=7,
            image_mask=[True, True, False],
            seeds=[22],
            unnorm_key="libero",
        )
    assert single.shape == (4, 7)
    assert any("unnorm_key" in rec.message for rec in caplog.records)

    # Stateless pi05 prompt_format encoding ("task_action", "raw", "openpi") passes pre-tokenized IDs.
    for fmt, expected_prefix in (
        ("task_action", "Task: Pick_Cube;\nAction: "),
        ("raw", "pick_cube\n"),
        ("openpi", "Pick Cube\n"),
    ):
        stateless_eng = _FakeEngine(num_streams=2, slow_obs_shape=(2, 3, 16, 16), fast_obs_shape=(6, 8))
        stateless_model = DuoRTPredictActionModel(
            engine=stateless_eng,
            processor=processor,
            pi05_prompt_format=fmt,
        )
        stateless_model.predict_action(images=[views_1], instructions=["Pick_Cube"], state=None)
        sent_ids = stateless_eng.calls[0]["prompts"][0]
        assert isinstance(sent_ids, list)
        assert sent_ids == [2, *[ord(ch) + 100 for ch in expected_prefix]]

    # Pi0.5 eval_image_normalize_mode="identity" + model_type="pi05" (without image_resolution) enables letterbox,
    # accepts bfloat16 image/state tensors, and pre-scales [0, 255] -> 0.5*(x/255)+0.5 so 2*img-1 == x/255.
    import torch

    id_eng = _FakeEngine(num_streams=2, slow_obs_shape=(2, 3, 16, 16), fast_obs_shape=(6, 8))
    embedded_proc = _FakeProcessor(
        camera_keys=("cam_head", "cam_wrist"),
        state_mode="quantiles",
        action_mode="quantiles",
    )
    id_model = DuoRTPredictActionModel(
        engine=id_eng,
        processor=embedded_proc,
        raw_config={"model_type": "pi05"},
        normalization_mode="identity",
        pi05_image_normalize_mode="identity",
    )
    bf16_wide = torch.ones((16, 24, 3), dtype=torch.bfloat16)
    id_out = id_model.predict_action(
        images=[[torch.ones((16, 16, 3), dtype=torch.bfloat16), bf16_wide]],
        instructions=["pick"],
        state=torch.zeros(8, dtype=torch.bfloat16),
    )
    assert embedded_proc.observations[-1]["images"]["cam_wrist"].shape == (16, 16, 3)
    assert int(embedded_proc.observations[-1]["images"]["cam_wrist"][0, 0, 0]) == 0
    assert int(embedded_proc.observations[-1]["images"]["cam_wrist"][8, 8, 0]) == 255
    assert np.allclose(id_out[0, :, 0], 1.0)

    # Non-pi05 stateful Slow stage rejects mixed [state, None] batch cleanly without ragged np.asarray failure.
    non_pi_proc = _FakeProcessor(camera_keys=("cam_head", "cam_wrist"), slow_state_input=True)
    non_pi_model = DuoRTPredictActionModel(
        engine=id_eng,
        processor=non_pi_proc,
        raw_config={"model_type": "gr00t_n1_7"},
    )
    with pytest.raises(ValueError, match="Cannot mix stateful and stateless"):
        non_pi_model.predict_action(
            images=[views_1, views_2],
            instructions=["a", "b"],
            state=[np.zeros(8, dtype=np.float32), None],
        )

    model.close()
    assert engine.stopped is True
    assert cleaned_up["called"] is True


def test_xvla_runtime_domain_id_batching_and_full_horizon() -> None:
    """Verify X-VLA runtime domain_id forwarding across single, batched, and mixed-domain requests."""
    pytest.importorskip("torch")
    engine = _FakeEngine(
        num_streams=4,
        slow_obs_shape=(1, 3, 16, 16),
        fast_obs_shape=(20,),
        horizon_steps=30,
        action_dim=20,
        fast_obs_is_noise=False,
    )
    processor = _FakeProcessor(camera_keys=(), default_action_horizon=10, is_xvla=True)
    requested_h = _resolve_requested_horizon("xvla", {"num_actions": 30}, processor, engine.horizon_steps)
    chunk_steps = _resolve_chunk_execute_steps(EvalServerArgs(model_type="xvla", chunk_execute_steps=-1))
    model = DuoRTPredictActionModel(
        engine=engine,
        processor=processor,
        action_horizon=requested_h,
        chunk_execute_steps=chunk_steps,
        initial_domain_id=0,
    )
    assert processor.domain_ids == [0]
    assert engine.shard.domain_ids == [0]

    policy = GenericPredictActionPolicy(
        model=model,
        metadata={
            "framework": "duort",
            "model_type": "xvla",
            "action_dim": 20,
            "action_horizon": 30,
            "supports_batching": True,
        },
        action_dim=20,
        request_id_prefix="duort-xvla",
    )
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    st = np.zeros(20, dtype=np.float32)

    # Uniform domain_id=3 across batched payloads runs in one batched call and updates domain_id to 3.
    batched_res = policy.predict_action_batch(
        [
            {"images": [img], "instructions": ["a"], "state": st, "domain_id": 3, "return_action_chunk": True},
            {"images": [img], "instructions": ["b"], "state": st, "domain_id": 3, "return_action_chunk": True},
        ]
    )
    assert len(batched_res) == 2
    assert batched_res[0]["actions"].shape == (30, 20)
    assert engine.calls[-1]["batch_size"] == 2
    assert processor.domain_ids == [0, 3]
    assert engine.shard.domain_ids == [0, 3]

    # Mixed domain_id across payloads falls back cleanly to sequential per-domain execution.
    mixed_res = policy.predict_action_batch(
        [
            {"images": [img], "instructions": ["a"], "state": st, "domain_id": 3, "return_action_chunk": True},
            {"images": [img], "instructions": ["b"], "state": st, "domain_id": 6, "return_action_chunk": True},
        ]
    )
    assert len(mixed_res) == 2
    assert processor.domain_ids == [0, 3, 6]
    assert engine.shard.domain_ids == [0, 3, 6]

    # X-VLA restores initial_domain_id=0 when domain_id=None and ignores external dataset_stats.
    raw_out = model.predict_action(
        images=[[np.full((16, 16, 3), 100, dtype=np.uint8)]],
        instructions=["pick"],
        state=np.ones(20, dtype=np.float32),
        dataset_stats={
            "observation.state": {"q01": [-10.0] * 20, "q99": [10.0] * 20},
            "action": {"q01": [-50.0] * 20, "q99": [50.0] * 20},
        },
    )
    assert processor.domain_ids == [0, 3, 6, 0]
    assert engine.shard.domain_ids == [0, 3, 6, 0]
    assert np.allclose(processor.observations[-1]["state"], 1.0)
    assert np.allclose(raw_out[0, :, 0], 100.0)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _serve_duort_test_policy(port: int) -> None:
    engine = _FakeEngine(num_streams=4, slow_obs_shape=(2, 3, 16, 16), fast_obs_shape=(4, 8))
    processor = _FakeProcessor(state_mode="quantiles", action_mode="quantiles")
    model = DuoRTPredictActionModel(engine=engine, processor=processor, action_horizon=4)
    policy = GenericPredictActionPolicy(
        model=model,
        metadata={
            "framework": "duort",
            "model_type": "pi05",
            "action_dim": 7,
            "action_horizon": 4,
            "supports_batching": True,
        },
        action_dim=7,
        request_id_prefix="duort-pi05",
    )
    PolicyServer(
        policy=policy,
        host="127.0.0.1",
        port=port,
        metadata=policy.metadata,
        batching={"max_batch_size": 4, "max_wait_ms": 15},
    ).serve_forever()


def test_duort_policy_rpc_roundtrip_and_batching() -> None:
    """Verify end-to-end GenericPredictActionPolicy + PolicyServer + PolicyClient with AsyncBatcher."""
    pytest.importorskip("torch")
    port = _free_port()
    proc = mp.Process(target=_serve_duort_test_policy, args=(port,), daemon=True)
    proc.start()

    try:
        client = PolicyClient(host="127.0.0.1", port=port, timeout=15)
        try:
            assert client.metadata["protocol_version"] == PROTOCOL_VERSION
            assert client.metadata["framework"] == "duort"
            assert client.ping()["ok"] is True
            assert client.reset("ep-0")["ok"] is True

            views = [np.full((16, 16, 3), 33, dtype=np.uint8), np.full((16, 16, 3), 44, dtype=np.uint8)]
            first = client.predict_action(
                images=views,
                instructions=["pick up the bowl"],
                state=np.zeros(8, dtype=np.float32),
                episode_id="ep-0",
                episode_step=0,
            )
            assert first["ok"] is True
            assert first["data"]["actions"].shape == (1, 7)
            assert np.allclose(first["data"]["actions"][:, 0], 33.0)
            assert first["data"]["inference_latency_ms"] is not None

            second = client.predict_action(
                images=views,
                instructions=["pick up the bowl"],
                state=np.zeros(8, dtype=np.float32),
                episode_id="ep-0",
                episode_step=1,
            )
            assert second["ok"] is True
            assert second["data"]["actions"].shape == (1, 7)
            assert second["data"]["inference_latency_ms"] is None
        finally:
            client.close()
    finally:
        proc.terminate()
        proc.join(timeout=5)

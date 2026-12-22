# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 inference boundary for LIBERO original2000 and RoboDojo EE16 100k.

Never calls training initializers, meta-model construction or the upstream
``vpp2`` package; all numerical kernels come from ``loongforge.models.embodied.vpp2.modules``.
"""

from __future__ import annotations

import functools
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:  # typing only; runtime loads by file path to skip eager training imports.
    from loongforge.data.embodied.vpp2.transforms.normalizer import LinearNormalizer

_NORMALIZER_PATH = (
    Path(__file__).resolve().parents[3]
    / "data/embodied/vpp2/transforms/normalizer.py"
)


@functools.lru_cache(maxsize=1)
def _normalizer_module() -> Any:
    """Load the VPP2 normalizer module by file path, skipping training parents."""
    try:
        return importlib.import_module(
            "loongforge.data.embodied.vpp2.transforms.normalizer"
        )
    except ImportError:
        if not _NORMALIZER_PATH.is_file():
            raise FileNotFoundError(f"VPP2 normalizer module missing: {_NORMALIZER_PATH}")
        spec = importlib.util.spec_from_file_location(
            "loongforge_vpp2_eval_normalizer", _NORMALIZER_PATH
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _video_config() -> dict[str, Any]:
    return {
        "model_type": "i2v", "patch_size": [1, 2, 2], "text_len": 512,
        "in_dim": 36, "dim": 5120, "hidden_dim": 5120, "ffn_dim": 13824,
        "freq_dim": 256, "text_dim": 4096, "out_dim": 16,
        "num_heads": 40, "attn_head_dim": 128, "num_layers": 40,
        "eps": 1.0e-6, "qk_norm": True, "cross_attn_norm": True,
        "use_gradient_checkpointing": True, "video_attention_mask_mode": "bidirectional",
    }


def _action_config() -> dict[str, Any]:
    return {
        "action_dim": 7, "hidden_dim": 512, "ffn_dim": 2048,
        "num_layers": 40, "num_heads": 40, "attn_head_dim": 128,
        "text_dim": 4096, "freq_dim": 256, "eps": 1.0e-6,
        "use_gradient_checkpointing": True,
    }


def _robodojo_video_config() -> dict[str, Any]:
    cfg = _video_config()
    cfg["text_len"] = 128
    cfg["use_gradient_checkpointing"] = False
    return cfg


def _robodojo_action_config() -> dict[str, Any]:
    return {
        "action_dim": 16, "hidden_dim": 1024, "ffn_dim": 4096,
        "num_layers": 40, "num_heads": 40, "attn_head_dim": 128,
        "text_dim": 4096, "freq_dim": 256, "eps": 1.0e-6,
        "use_gradient_checkpointing": False,
    }


@dataclass
class VPP2InferConfig:
    """Standalone plain-dataclass inference config (no HF/LLM/Megatron bases).

    Supports two released inference protocols:
    - ``original2000`` (LIBERO: Action30k hidden512 + Video10k, state8/action7, execute 10/32)
    - ``robodojo_ee16`` (RoboDojo: Joint2B step 100k, state16/action16, execute 24/32, 25-Hz history8/stride25)
    """

    model_type: str = "vpp2"
    model_id: str = ""
    video_checkpoint_path: str = ""
    tokenizer_model_id: str | None = None
    dataset_statistics_path: str = ""
    dtype: str = "bfloat16"
    load_text_encoder: bool = True
    load_clip_encoder: bool = True
    tokenizer_max_len: int = 128
    skip_dit_load_from_pretrain: bool = True
    action_dit_pretrained_path: str | None = None
    redirect_common_files: bool = False
    action_dim: int = 7
    proprio_dim: int = 8
    action_horizon: int = 32
    chunk_execute_steps: int = 10
    num_inference_steps: int = 10
    sigma_shift: float = 5.0
    num_video_frames: int = 17
    text_cfg_scale: float = 1.0
    negative_prompt: str = ""
    seed: int = 42
    video_seed: int = 43
    rand_device: str = "cpu"
    tiled: bool = False
    sampler: str = "euler"
    protocol: str = "original2000"
    video_dit_config: dict[str, Any] = field(default_factory=_video_config)
    action_dit_config: dict[str, Any] = field(default_factory=_action_config)

    def __post_init__(self) -> None:
        """Validate the frozen protocol and released architecture."""
        expected = {
            "model_type": "vpp2", "dtype": "bfloat16", "load_text_encoder": True,
            "load_clip_encoder": True, "tokenizer_max_len": 128,
            "skip_dit_load_from_pretrain": True, "action_dit_pretrained_path": None,
            "redirect_common_files": False, "action_dim": 7, "proprio_dim": 8,
            "action_horizon": 32, "chunk_execute_steps": 10, "num_inference_steps": 10,
            "sigma_shift": 5.0, "num_video_frames": 17, "text_cfg_scale": 1.0,
            "negative_prompt": "", "seed": 42, "video_seed": 43,
            "rand_device": "cpu", "tiled": False, "sampler": "euler",
            "protocol": "original2000",
        }
        if self.protocol == "robodojo_ee16":
            for dit_cfg in (self.video_dit_config, self.action_dit_config):
                if isinstance(dit_cfg, dict) and isinstance(dit_cfg.get("eps"), str):
                    dit_cfg["eps"] = float(dit_cfg["eps"])
            robodojo_expected = {
                "model_type": "vpp2", "dtype": "bfloat16", "load_text_encoder": True,
                "load_clip_encoder": True, "tokenizer_max_len": 128,
                "skip_dit_load_from_pretrain": False, "action_dit_pretrained_path": None,
                "redirect_common_files": False, "action_dim": 16, "proprio_dim": 16,
                "action_horizon": 32, "chunk_execute_steps": 24, "num_inference_steps": 10,
                "sigma_shift": 1.0, "num_video_frames": 17, "text_cfg_scale": 1.0,
                "negative_prompt": "", "seed": 1, "video_seed": 1000004,
                "rand_device": "cpu", "tiled": False, "sampler": "euler",
                "protocol": "robodojo_ee16",
            }
            for name, value in robodojo_expected.items():
                if getattr(self, name) != value:
                    raise ValueError(f"VPP2 robodojo_ee16 requires {name}={value!r}")
            v_expected = _robodojo_video_config()
            a_expected = _robodojo_action_config()
            # Accept either gradient checkpointing flag in configs; inference forces False (official policy.py:193-194).
            v_actual = {**self.video_dit_config, "use_gradient_checkpointing": False}
            a_actual = {**self.action_dit_config, "use_gradient_checkpointing": False}
            if v_actual != v_expected or a_actual != a_expected:
                raise ValueError("VPP2 RoboDojo requires the released Wan14B(text128)/Action2B(hidden1024) architecture")
            return
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"VPP2 original2000 requires {name}={value!r}")
        if self.video_dit_config != _video_config() or self.action_dit_config != _action_config():
            raise ValueError("VPP2 LIBERO requires the released Wan14B/Action hidden512 architecture")


def require_local_path(value: str | Path, label: str, *, directory: bool = False) -> Path:
    """Accept only explicit offline absolute paths; no search/download/redirect."""
    if not value:
        raise ValueError(f"VPP2 requires an explicit offline {label} path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute local path: {value}")
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path.resolve()


def build_libero_normalizer(dataset_stats: Mapping[str, Any]) -> "LinearNormalizer":
    """Reuse the VPP2 dataset normalizer; validate action7/state8 finite stats."""
    LinearNormalizer = _normalizer_module().LinearNormalizer

    stats: dict[str, Any] = {}
    try:
        for group, dim in (("action", 7), ("state", 8)):
            fields = dataset_stats[group]
            if set(fields) != {"default"}:
                raise ValueError(f"{group} stats must contain only the merged 'default' key")
            converted = {}
            for name, value in fields["default"].items():
                tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu").clone()
                if tensor.ndim < 1 or tensor.shape[-1] != dim or not torch.isfinite(tensor).all():
                    raise ValueError(f"{group}.{name} stats must be finite with last dim {dim}")
                converted[name] = tensor
            lo, hi = converted["global_min"], converted["global_max"]
            if lo.shape != (dim,) or hi.shape != (dim,) or (hi < lo).any():
                raise ValueError(f"{group} global_min/global_max must be ordered [{dim}] vectors")
            stats[group] = {"default": converted}
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError("Expected VPP2 merged action7/state8 dataset stats") from exc
    normalizer = LinearNormalizer(
        shape_meta={"action": [{"key": "default", "shape": 7}],
                    "state": [{"key": "default", "shape": 8}]},
        use_stepwise_action_norm=False,
        default_mode="min/max",
        exception_mode=None,
        stats=stats,
    )
    for group in ("action", "state"):
        norm = normalizer.normalizers[group]["default"]
        if not torch.isfinite(norm.scale).all() or not torch.isfinite(norm.offset).all():
            raise ValueError(f"{group} normalization has non-finite scale/offset")
    return normalizer


def build_robodojo_normalizer(dataset_stats: Mapping[str, Any]) -> "LinearNormalizer":
    """Build the VPP2 RoboDojo EE16 z-score normalizer (16-D action and state)."""
    LinearNormalizer = _normalizer_module().LinearNormalizer

    stats: dict[str, Any] = {}
    try:
        for group in ("action", "state"):
            fields = dataset_stats[group]
            if set(fields) != {"default"}:
                raise ValueError(f"{group} stats must contain only the merged 'default' key")
            converted = {}
            for name, value in fields["default"].items():
                tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu").clone()
                if tensor.ndim < 1 or tensor.shape[-1] != 16 or not torch.isfinite(tensor).all():
                    raise ValueError(f"{group}.{name} stats must be finite with last dim 16")
                converted[name] = tensor
            mean, std = converted["global_mean"], converted["global_std"]
            if mean.shape != (16,) or std.shape != (16,) or (std < 0).any():
                raise ValueError(f"{group} global_mean/global_std must be non-negative [16] vectors")
            stats[group] = {"default": converted}
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError("Expected VPP2 RoboDojo merged action16/state16 z-score dataset stats") from exc
    normalizer = LinearNormalizer(
        shape_meta={"action": [{"key": "default", "shape": 16}],
                    "state": [{"key": "default", "shape": 16}]},
        use_stepwise_action_norm=False,
        default_mode="z-score",
        exception_mode=None,
        stats=stats,
    )
    for group in ("action", "state"):
        norm = normalizer.normalizers[group]["default"]
        if not torch.isfinite(norm.scale).all() or not torch.isfinite(norm.offset).all():
            raise ValueError(f"{group} z-score normalization has non-finite scale/offset")
    return normalizer


def pack_libero_images(images: Any) -> torch.Tensor:
    """Per-view float32 [0,1] tensor resize; primary left, wrist right, no flip."""
    if not isinstance(images, (list, tuple)):
        raise ValueError("VPP2 images must be [primary, wrist] or [[primary, wrist]]")
    if len(images) == 1 and isinstance(images[0], (list, tuple)):
        images = images[0]
    if len(images) != 2:
        raise ValueError("VPP2 supports batch=1 with exactly two LIBERO camera views")
    views = []
    for image in images:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3 or min(array.shape[:2]) < 1:
            raise ValueError(f"VPP2 camera must be HWC RGB, got {array.shape}")
        tensor = torch.from_numpy(np.array(array, copy=True)).permute(2, 0, 1)
        is_uint8 = tensor.dtype == torch.uint8
        tensor = tensor.to(dtype=torch.float32)
        if not torch.isfinite(tensor).all() or tensor.min() < 0 or tensor.max() > 255:
            raise ValueError("VPP2 cameras must contain finite pixels in [0,1] or [0,255]")
        if is_uint8 or tensor.max() > 1:
            tensor.div_(255.0)
        if tensor.shape[-2:] != (224, 224):
            tensor = F.interpolate(
                tensor.unsqueeze(0), size=(224, 224), mode="bilinear",
                align_corners=False, antialias=True,
            )[0]
        views.append(tensor)
    return (torch.cat(views, dim=-1) * 255.0).unsqueeze(0)


def pack_robodojo_condition_video(images: Any) -> torch.Tensor:
    """Convert 9 pre-composed (240, 416, 3) uint8 history frames to normalized [1, 3, 9, 240, 416].

    Also accepts 3 raw HWC views (used during server startup warmup), composing a single
    T-shape frame and tiling it 9 times.
    """
    if not isinstance(images, (list, tuple)):
        raise ValueError("VPP2 RoboDojo images must be a list of 9 history frames or 3 raw warmup views")
    if len(images) == 1 and isinstance(images[0], (list, tuple)):
        images = images[0]
    if len(images) == 3:
        from loongforge.evaluation.embodied.payload_builders.vpp2 import compose_robodojo_tshape_uint8

        composed = compose_robodojo_tshape_uint8(images[0], images[1], images[2])
        frames_np = [composed] * 9
    elif len(images) == 9:
        frames_np = []
        for frame in images:
            arr = np.asarray(frame)
            if arr.shape != (240, 416, 3) or arr.dtype != np.uint8:
                raise ValueError(
                    f"VPP2 RoboDojo history frames must be uint8 (240, 416, 3), got {arr.shape} {arr.dtype}"
                )
            frames_np.append(arr)
    else:
        raise ValueError(f"VPP2 RoboDojo expects 9 history frames (or 3 warmup views), got {len(images)}")
    tensors = [torch.from_numpy(np.array(f, copy=True)).permute(2, 0, 1) for f in frames_np]
    stacked = torch.stack(tensors, dim=1).to(torch.float32)
    return stacked.div(255.0).mul(2.0).sub(1.0).unsqueeze(0).contiguous()


def postprocess_libero_actions(action: np.ndarray) -> np.ndarray:
    """Official post-denorm gripper: 2*g-1 -> invert -> sign, exactly once."""
    result = np.asarray(action, dtype=np.float32).copy()
    if result.shape != (32, 7) or not np.isfinite(result).all():
        raise ValueError(f"VPP2 core must return a finite [32,7] action chunk, got {result.shape}")
    result[..., -1] = result[..., -1] * 2 - 1
    result[..., -1] = result[..., -1] * -1.0
    result[..., -1] = np.sign(result[..., -1])
    return result


def validate_libero_checkpoints(action: Mapping[str, Any], video: Mapping[str, Any]) -> None:
    """Accept only the released large-batch compact Action30k + standalone Video10k."""
    from .modules.checkpoint import action_config

    if not isinstance(action, Mapping) or not isinstance(video, Mapping):
        raise ValueError("Expected compact Action30k and standalone Video10k mappings")
    if action.get("step") != 30000 or "mot" in action or "optimizer" in action:
        raise ValueError("Expected compact Action30k, not a training/initializer checkpoint")
    if (video.get("step") != 10000 or video.get("format") != "wan21_video_v1"
            or not isinstance(video.get("dit"), Mapping) or not video["dit"] or "mot" in video):
        raise ValueError("Expected standalone LIBERO Video10k (wan21_video_v1)")
    try:
        cfg = action_config(action)
        data, model = cfg["data"]["train"], cfg["model"]
        processor = data["processor"]
        recipe = (
            cfg["train_mode"], cfg["checkpoint_mode"], cfg["batch_size"], cfg["max_steps"],
            list(data["video_size"]), data["num_frames"], data["action_horizon"],
            data["action_video_freq_ratio"], data["concat_multi_camera"],
            data["context_len"], data["val_set_proportion"], len(data["dataset_dirs"]),
            processor["norm_default_mode"], processor["use_stepwise_action_norm"],
            processor["action_state_transforms"], processor["norm_exception_mode"],
            model["proprio_dim"], model["action_visible_video_frames"],
            model["action_chunk_size"], model["action_only_first_frame_fast_path"],
            model["video_scheduler"]["train_sampling_strategy"],
            model["action_scheduler"]["train_shift"], model["action_scheduler"]["infer_shift"],
        )
        if recipe != (
            "action_only", "action_only", 32, 30000, [224, 448], 65, 32, 4, "horizontal",
            128, 0, 4, "min/max", False, None, None, 8, 3, 1, True, "pure_noise", 5, 5,
        ):
            raise ValueError("Checkpoint is not the released LIBERO large-batch Action30k recipe")
        for name, expected in (("video_dit_config", _video_config()),
                               ("action_dit_config", _action_config())):
            if model[name] != expected:
                raise ValueError(f"Checkpoint has incompatible {name}")
        for group, dim in (("action", 7), ("state", 8)):
            if processor["shape_meta"][group] != [
                {"key": "default", "raw_shape": dim, "shape": dim}
            ]:
                raise ValueError(f"Checkpoint requires merged {group}{dim}")
        if tuple(action["action_expert"]["action_encoder.weight"].shape) != (512, 7):
            raise ValueError("Expected LIBERO Action hidden512/action7")
        if tuple(action["proprio_encoder"]["weight"].shape) != (4096, 8):
            raise ValueError("Expected LIBERO state8 -> text4096")
        if not isinstance(action["video_checkpoint"], Mapping):
            raise ValueError("Compact Action checkpoint lacks its Video reference")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Unknown or incompatible LIBERO checkpoint; training/RoboDojo not supported") from exc


def validate_robodojo_checkpoints(action: Mapping[str, Any], video: Mapping[str, Any]) -> None:
    """Accept only the released RoboDojo Joint2B step-100k paired action.pt + video.pt."""
    from .modules.checkpoint import action_config

    if not isinstance(action, Mapping) or not isinstance(video, Mapping):
        raise ValueError("Expected compact RoboDojo action.pt and video.pt mappings")
    if action.get("step") != 100000 or "mot" in action or "optimizer" in action:
        raise ValueError("Expected released RoboDojo step-100k compact action checkpoint")
    if (video.get("step") != 100000 or video.get("format") != "wan21_video_v1"
            or not isinstance(video.get("dit"), Mapping) or not video["dit"] or "mot" in video):
        raise ValueError("Expected released RoboDojo step-100k video checkpoint (wan21_video_v1)")
    try:
        cfg = action_config(action)
        data, model = cfg["data"]["train"], cfg["model"]
        processor = data["processor"]
        if (
            int(model["action_dit_config"]["hidden_dim"]),
            int(processor["action_output_dim"]),
            int(processor["proprio_output_dim"]),
        ) != (1024, 16, 16):
            raise ValueError("Expected Action2B (hidden_dim=1024) / EE16 architecture")
        if list(data["video_size"]) != [240, 416] or data["video_resize_mode"] != "direct":
            raise ValueError("Expected direct 240x416 T-shape RoboDojo preprocessing")
        if (
            int(data["condition_history_frames"]),
            int(data["condition_history_stride"]),
            int(data["action_horizon"]),
        ) != (8, 25, 32):
            raise ValueError("Expected RoboDojo history8/stride25/horizon32")
        if not data["condition_include_episode_first"] or not data["condition_history_target_prefix"]:
            raise ValueError("RoboDojo episode anchor and history prefix are required")
        if processor["norm_default_mode"] != "z-score" or processor["use_stepwise_action_norm"]:
            raise ValueError("Expected non-stepwise z-score normalization for RoboDojo EE16")
        if int(model["proprio_dim"]) != 16 or int(model["action_visible_video_frames"]) != 5:
            raise ValueError("Expected proprio_dim=16 and action_visible_video_frames=5")
        if tuple(action["action_expert"]["action_encoder.weight"].shape) != (1024, 16):
            raise ValueError("Expected RoboDojo Action2B action_encoder.weight shape (1024, 16)")
        if tuple(action["proprio_encoder"]["weight"].shape) != (4096, 16):
            raise ValueError("Expected RoboDojo proprio_encoder.weight shape (4096, 16)")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Unknown or incompatible RoboDojo VPP2 checkpoint") from exc


class VPP2InferModel:
    """Inference wrapper without a numerical core; injectable fake core for CPU tests."""

    config_class = VPP2InferConfig
    supports_batching = False

    def __init__(self, core: Any, config: VPP2InferConfig, dataset_stats: Mapping[str, Any]):
        self.core = core
        self.config = config
        if config.protocol == "robodojo_ee16":
            self.normalizer = build_robodojo_normalizer(dataset_stats)
        else:
            self.normalizer = build_libero_normalizer(dataset_stats)

    @classmethod
    def from_pretrained(
        cls, config: VPP2InferConfig, *, checkpoint_path: str, stats_path: str,
        device: str = "cuda", tokenizer_path: str | None = None,
    ) -> "VPP2InferModel":
        """Offline loader: validate stats/checkpoint first, then build the real core."""
        load_dataset_stats_from_json = _normalizer_module().load_dataset_stats_from_json

        # The config is a mutable dataclass; re-validate at load time to block tampering.
        config.__post_init__()
        action_path = require_local_path(checkpoint_path, "action checkpoint_path")
        video_path = require_local_path(config.video_checkpoint_path, "video_checkpoint_path")
        stats_file = require_local_path(stats_path, "dataset_statistics_path")
        model_dir = require_local_path(config.model_id, "Wan model_id", directory=True)
        tokenizer_dir = require_local_path(
            config.tokenizer_model_id or model_dir / "google" / "umt5-xxl",
            "tokenizer_model_id", directory=True,
        )
        if tokenizer_path:
            override = require_local_path(tokenizer_path, "tokenizer override", directory=True)
            if override != tokenizer_dir:
                raise ValueError(
                    f"VPP2 {config.protocol} forbids a tokenizer override that differs from "
                    f"model.tokenizer_model_id: {override} != {tokenizer_dir}"
                )
        for filename in (
            "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
            "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        ):
            require_local_path(model_dir / filename, filename)
        stats = load_dataset_stats_from_json(str(stats_file))

        if config.protocol == "robodojo_ee16":
            from .modules.vpp2 import VPP2

            build_robodojo_normalizer(stats)
            action = torch.load(action_path, map_location="cpu", weights_only=True, mmap=True)
            video = torch.load(video_path, map_location="cpu", weights_only=True, mmap=True)
            validate_robodojo_checkpoints(action, video)
            del video
            v_cfg = {**dict(config.video_dit_config), "use_gradient_checkpointing": False}
            a_cfg = {**dict(config.action_dit_config), "use_gradient_checkpointing": False}
            core = VPP2.from_wan21_14b_pretrained(
                device=device, torch_dtype=torch.bfloat16, model_id=str(model_dir),
                dit_checkpoint_path=str(video_path), tokenizer_model_id=str(tokenizer_dir),
                tokenizer_max_len=128, load_text_encoder=True, load_clip_encoder=True,
                proprio_dim=16, redirect_common_files=False,
                video_dit_config=v_cfg, action_dit_config=a_cfg,
                skip_dit_load_from_pretrain=False, action_dit_pretrained_path=None,
                mot_checkpoint_mixed_attn=False, action_chunk_size=1,
                action_visible_video_frames=5, action_only_first_frame_fast_path=False,
                video_train_shift=5.0, video_infer_shift=3.0, video_num_train_timesteps=1000,
                video_train_sampling_strategy="pure_noise",
                video_train_beta_alpha=7.0, video_train_beta_beta=1.0,
                action_train_shift=3.0, action_infer_shift=3.0, action_num_train_timesteps=1000,
                joint_denoising_sampler="euler",
            )
            core.action_expert.load_state_dict(action["action_expert"], strict=True)
            core.proprio_encoder.load_state_dict(action["proprio_encoder"], strict=True)
            del action
            # Device-only move, no dtype: keep VAE float32 and CLIP float16.
            core.to(device).eval()
            return cls(core, config, stats)

        from .modules.libero_action_model import LiberoActionModel

        build_libero_normalizer(stats)  # fail fast before GPU allocation; warmup needs no RPC stats.
        action = torch.load(action_path, map_location="cpu", weights_only=True, mmap=True)
        video = torch.load(video_path, map_location="cpu", weights_only=True, mmap=True)
        validate_libero_checkpoints(action, video)
        del action, video
        core = LiberoActionModel.from_wan21_14b_pretrained(
            device=device, torch_dtype=torch.bfloat16, model_id=str(model_dir),
            dit_checkpoint_path=str(video_path), tokenizer_model_id=str(tokenizer_dir),
            tokenizer_max_len=128, load_text_encoder=True, load_clip_encoder=True,
            proprio_dim=8, redirect_common_files=False,
            video_dit_config=dict(config.video_dit_config),
            action_dit_config=dict(config.action_dit_config),
            skip_dit_load_from_pretrain=True, action_dit_pretrained_path=None,
            mot_checkpoint_mixed_attn=True, action_chunk_size=1,
            action_visible_video_frames=3, action_only_first_frame_fast_path=True,
            video_train_shift=5.0, video_infer_shift=3.0, video_num_train_timesteps=1000,
            video_train_sampling_strategy="pure_noise",
            video_train_beta_alpha=7.0, video_train_beta_beta=1.0,
            action_train_shift=5.0, action_infer_shift=5.0, action_num_train_timesteps=1000,
            joint_denoising_sampler="euler",
        )
        core.load_checkpoint(str(action_path), video_checkpoint_override=str(video_path))
        # Device-only move, no dtype: keep VAE float32 and CLIP float16.
        core.to(device).eval()
        return cls(core, config, stats)

    @torch.no_grad()
    def predict_action(
        self, images: Any, instructions: Any, state: Any = None,
        dataset_stats: Mapping[str, Any] | None = None,
        episode_step: int = 0,
    ) -> np.ndarray:
        """Return executed chunk: float32 [10,7] for LIBERO or [24,16] for RoboDojo EE16."""
        if isinstance(instructions, str):
            prompt = instructions
        elif (isinstance(instructions, (list, tuple)) and len(instructions) == 1
              and isinstance(instructions[0], str)):
            prompt = instructions[0]
        else:
            raise ValueError("VPP2 supports batch=1 with exactly one instruction")

        if self.config.protocol == "robodojo_ee16":
            if state is None:
                raise ValueError("VPP2 RoboDojo requires canonical float32 state16")
            proprio = torch.as_tensor(state, dtype=torch.float32, device="cpu")
            if proprio.shape == (16,):
                proprio = proprio.unsqueeze(0)
            if proprio.shape != (1, 16) or not torch.isfinite(proprio).all():
                raise ValueError("VPP2 RoboDojo state must be finite [16] or [1,16]; batching is unsupported")
            normalizer = (self.normalizer if dataset_stats is None
                          else build_robodojo_normalizer(dataset_stats))
            proprio = normalizer.normalizers["state"]["default"].forward(proprio)
            cond_video = pack_robodojo_condition_video(images).to(
                device=self.core.device, dtype=torch.bfloat16
            )
            step_int = int(episode_step)
            if step_int < 0 or step_int % 24 != 0:
                raise ValueError(
                    f"VPP2 robodojo_ee16 requires non-negative 24-step replan boundaries, got episode_step={episode_step!r}"
                )
            replan_index = step_int // 24
            action_seed = int(self.config.seed + replan_index)
            video_seed = int(action_seed + 1000003)
            prediction = self.core.infer_action(
                prompt=prompt,
                input_image=cond_video[:, :, -1],
                condition_video=cond_video,
                action_horizon=32,
                proprio=proprio,
                negative_prompt="",
                text_cfg_scale=1.0,
                num_inference_steps=10,
                sigma_shift=1.0,
                seed=action_seed,
                video_seed=video_seed,
                rand_device="cpu",
                tiled=False,
                num_video_frames=17,
            )
            action = torch.as_tensor(prediction["action"]).detach().to(device="cpu", dtype=torch.float32)
            if action.shape == (1, 32, 16):
                action = action[0]
            if action.shape != (32, 16) or not torch.isfinite(action).all():
                raise ValueError("VPP2 infer_action must emit a finite [32,16] action chunk")
            denorm = normalizer.normalizers["action"]["default"].backward(action).numpy()
            return np.asarray(denorm[:24], dtype=np.float32).copy()

        if state is None:
            raise ValueError("VPP2 requires canonical float32 state8")
        proprio = torch.as_tensor(state, dtype=torch.float32, device="cpu")
        if proprio.shape == (8,):
            proprio = proprio.unsqueeze(0)
        if proprio.shape != (1, 8) or not torch.isfinite(proprio).all():
            raise ValueError("VPP2 state must be finite [8] or [1,8]; batching is unsupported")
        normalizer = (self.normalizer if dataset_stats is None
                      else build_libero_normalizer(dataset_stats))
        proprio = normalizer.normalizers["state"]["default"].forward(proprio)
        # float *255 first, then bf16 cast, then normalize; direct x*2-1 shifts bf16.
        image = pack_libero_images(images).to(device=self.core.device, dtype=torch.bfloat16)
        image = image * (2.0 / 255.0) - 1.0
        prediction = self.core.infer_action(
            prompt=prompt, input_image=image, action_horizon=32, proprio=proprio,
            negative_prompt="", text_cfg_scale=1.0, num_inference_steps=10,
            sigma_shift=5.0, seed=42, video_seed=43, rand_device="cpu",
            tiled=False, num_video_frames=17,
        )
        action = torch.as_tensor(prediction["action"]).detach().to(device="cpu", dtype=torch.float32)
        if action.shape == (1, 32, 7):
            action = action[0]
        if action.shape != (32, 7) or not torch.isfinite(action).all():
            raise ValueError("VPP2 infer_action must emit a finite [32,7] action chunk")
        denorm = normalizer.normalizers["action"]["default"].backward(action).numpy()
        return postprocess_libero_actions(denorm)[:10].copy()

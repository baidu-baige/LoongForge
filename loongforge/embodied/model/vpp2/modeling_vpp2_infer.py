# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 LIBERO original2000 inference boundary; numerical core is the LF modules.

Never calls training initializers, meta-model construction or the upstream
``vpp2`` package. Input images are already rotated by the benchmark adapter;
state is float32 pos3 + xyzw-quaternion axis-angle3 + raw gripper qpos2.
Returned actions already had the official gripper transform applied once, so
adapter/decoder must be identity — no second threshold/invert.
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
    from loongforge.embodied.data.datasets.vpp2.transforms.normalizer import LinearNormalizer

_NORMALIZER_PATH = (
    Path(__file__).resolve().parents[2]
    / "data/datasets/vpp2/transforms/normalizer.py"
)


@functools.lru_cache(maxsize=1)
def _normalizer_module() -> Any:
    """Load the VPP2 normalizer module by file path, skipping training parents.

    Returns:
        Module exposing ``LinearNormalizer`` / ``load_dataset_stats_from_json``.
    """
    try:
        # With the full training stack present, use the normal import (testable).
        return importlib.import_module(
            "loongforge.embodied.data.datasets.vpp2.transforms.normalizer"
        )
    except ImportError:
        # Inference-only installs load by file path: parent packages eagerly
        # import training-only components (torchdata/lerobot).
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


@dataclass
class VPP2InferConfig:
    """Standalone plain-dataclass inference config (no HF/LLM/Megatron bases).

    Wan dir, Video 10k and stats must be explicit local absolute paths; the
    Action 30k checkpoint arrives via ``server.ckpt_path``. The eval factory
    only needs a dataclass + OmegaConf; the actual Wan/Action architecture is
    described by the official DiT metadata below.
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
        """Validate the original2000 protocol and released architecture.

        Raises:
            ValueError: any frozen field or DiT metadata deviates from the release.
        """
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
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"VPP2 original2000 requires {name}={value!r}")
        if self.video_dit_config != _video_config() or self.action_dit_config != _action_config():
            raise ValueError("VPP2 LIBERO requires the released Wan14B/Action hidden512 architecture")


def require_local_path(value: str | Path, label: str, *, directory: bool = False) -> Path:
    """Accept only explicit offline absolute paths; no search/download/redirect.

    Args:
        value: explicit local absolute path.
        label: resource name used in error messages.
        directory: require a directory when true, a regular file otherwise.

    Returns:
        The resolved absolute path.

    Raises:
        ValueError: empty or relative path.
        FileNotFoundError: target file/directory missing.
    """
    if not value:
        raise ValueError(f"VPP2 requires an explicit offline {label} path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute local path: {value}")
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path.resolve()


def build_libero_normalizer(dataset_stats: Mapping[str, Any]) -> "LinearNormalizer":
    """Reuse the VPP2 dataset normalizer; validate action7/state8 finite stats.

    Args:
        dataset_stats: parsed official ``dataset_stats.json``.

    Returns:
        A ``LinearNormalizer`` configured for merged action7/state8 min/max.

    Raises:
        ValueError: stats schema is not action7/state8, non-finite, or bad min/max.
    """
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


def pack_libero_images(images: Any) -> torch.Tensor:
    """Per-view float32 [0,1] tensor resize; primary left, wrist right, no flip.

    Matches the official training_exact helper: horizontal concat first, then
    *255 keeping fractional pixels; the same bilinear kernel as torchvision's
    tensor Resize via ``F.interpolate``.
    """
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
    """Accept only the released large-batch compact Action30k + standalone Video10k.

    Args:
        action: loaded compact Action30k payload.
        video: loaded standalone Video10k payload.

    Raises:
        ValueError: step/format/recipe/dims/paired-video reference mismatch.
    """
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


class VPP2InferModel:
    """Inference wrapper without a numerical core; injectable fake core for CPU tests."""

    config_class = VPP2InferConfig
    supports_batching = False

    def __init__(self, core: Any, config: VPP2InferConfig, dataset_stats: Mapping[str, Any]):
        self.core = core
        self.config = config
        self.normalizer = build_libero_normalizer(dataset_stats)

    @classmethod
    def from_pretrained(
        cls, config: VPP2InferConfig, *, checkpoint_path: str, stats_path: str,
        device: str = "cuda", tokenizer_path: str | None = None,
    ) -> "VPP2InferModel":
        """Offline loader: validate stats/checkpoint first, then build the real core.

        Args:
            config: inference config freezing protocol and architecture metadata.
            checkpoint_path: absolute path of the official compact Action30k.
            stats_path: absolute path of the official ``dataset_stats.json``.
            device: load device, e.g. ``cuda`` or ``cuda:0``.
            tokenizer_path: optional tokenizer dir; must match the model config.

        Returns:
            An inference wrapper with weights loaded, on ``device``, in eval mode.

        Raises:
            ValueError: config, tokenizer override or checkpoint format mismatch.
            FileNotFoundError: a required offline file is missing.
        """
        from .modules.libero_action_model import LiberoActionModel
        load_dataset_stats_from_json = _normalizer_module().load_dataset_stats_from_json

        # The config is a mutable dataclass; re-validate at load time to block tampering.
        config.__post_init__()
        action_path = require_local_path(checkpoint_path, "Action30k checkpoint")
        video_path = require_local_path(config.video_checkpoint_path, "Video10k checkpoint")
        stats_file = require_local_path(stats_path, "dataset stats")
        model_dir = require_local_path(config.model_id, "Wan model directory", directory=True)
        tokenizer_dir = require_local_path(
            config.tokenizer_model_id or model_dir / "google" / "umt5-xxl",
            "tokenizer directory", directory=True,
        )
        if tokenizer_path:
            override = require_local_path(tokenizer_path, "tokenizer override", directory=True)
            if override != tokenizer_dir:
                raise ValueError(
                    "VPP2 original2000 forbids a tokenizer override that differs from "
                    f"model.tokenizer_model_id: {override} != {tokenizer_dir}"
                )
        for filename in (
            "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
            "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        ):
            require_local_path(model_dir / filename, filename)
        stats = load_dataset_stats_from_json(str(stats_file))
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
    ) -> np.ndarray:
        """Return float32 [10,7]; the network still predicts 32 steps.

        ``dataset_stats=None`` (server warmup) uses the preloaded stats; explicit
        stats run the same schema/finite validation. RoboDojo or other formats
        are rejected.

        Args:
            images: already-rotated LIBERO primary/wrist HWC cameras.
            instructions: one wrapped prompt string, or a single-element list.
            state: canonical float32 state8。
            dataset_stats: optional override stats; None uses the preloaded ones.

        Returns:
            First 10 actions after denorm + official gripper transform, ``[10, 7]``.

        Raises:
            ValueError: batch, instruction, state or output shape/values invalid.
        """
        if isinstance(instructions, str):
            prompt = instructions
        elif (isinstance(instructions, (list, tuple)) and len(instructions) == 1
              and isinstance(instructions[0], str)):
            prompt = instructions[0]
        else:
            raise ValueError("VPP2 supports batch=1 with exactly one instruction")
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

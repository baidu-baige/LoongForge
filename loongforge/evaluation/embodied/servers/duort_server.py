# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run an optional DuoRT-backed policy server for standalone and parallel eval."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from loongforge.evaluation.embodied.payload_builders.xvla import DEFAULT_DOMAIN_ID_MAP
from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs, parse_eval_server_config
from loongforge.evaluation.embodied.servers.loongforge_policy import (
    GenericPredictActionPolicy,
    PredictActionModelSpec,
)
from loongforge.evaluation.embodied.servers.loongforge_server import (
    _release_loader_cached_memory,
    _warmup_model,
    start_health_server,
)
from loongforge.evaluation.embodied.transport.rpc_server import PolicyServer

logger = logging.getLogger(__name__)

_SUPPORTED_MODEL_TYPES = frozenset({"pi05", "gr00tn1d7", "xvla", "lingbot_vla_v2"})
_VALID_PRECISIONS = ("auto", "bf16", "fp8")
_VALID_NORMALIZATION_MODES = ("identity", "q99", "min_max", "mean_std", "scale", "binary")
_VALID_IMAGE_NORMALIZE_MODES = ("siglip", "imagenet", "identity")
_VALID_PI05_PROMPT_FORMATS = ("task_action", "raw", "openpi")
_PALIGEMMA_BOS_ID = 2
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_GR00T_STATISTICS_TAG_ALIASES = {"robodojo_arx_x5": "new_embodiment"}
_XVLA_ROBOT_TYPE_DOMAIN_ID_MAP: Dict[str, int] = {
    "Bridge": 0,
    "RT1": 1,
    "Calvin": 2,
    "libero": 3,
    "widowx-air": 4,
    "AIR-AGILEX-HQ": 5,
    "robotwin2_abs_ee": 6,
    "robotwin2_clean": 6,
    "robocasa-human": 7,
    "VLABench": 8,
    "AGIBOT-challenge": 9,
    "AIR-AGILEX": 10,
    "robomind-franka": 11,
    "robomind-ur": 12,
    "Droid-Left": 13,
    "Droid-Right": 14,
    "AGIBOT": 15,
    "robomind-agilex": 16,
    "robomind-franka-dual": 17,
    "AIRBOT": 18,
    "agiworld-on-site-pack": 0,
    "agiworld-on-site-pack-extra": 0,
    "agiworld-on-site-conveyor": 0,
    "agiworld-on-site-conveyor-extra": 0,
    "agiworld-on-site-restock": 0,
    "agiworld-on-site-pour": 0,
    "agiworld-on-site-microwave": 0,
    "agiworld-on-site-cloth": 0,
    "agiworld-on-site-cloth-2": 0,
    "lift2": 0,
    "x2robot": 0,
}
_XVLA_ROBOT_TYPE_LOWER_MAP: Dict[str, int] = {k.lower(): v for k, v in _XVLA_ROBOT_TYPE_DOMAIN_ID_MAP.items()}

_PI05_VIEW_LAYOUT_COUNTS: Dict[str, int] = {
    "droid": 2,
    "robocasa365": 3,
    "vlabench": 3,
}
_PI05_BENCHMARK_VIEW_COUNTS: Dict[str, int] = {
    "aloha": 3,
    "calvin": 2,
    "droid": 2,
    "libero": 2,
    "maniskill": 1,
    "molmospaces": 2,
    "robocasa": 3,
    "robocasa365": 3,
    "robodojo": 3,
    "robolab": 2,
    "robotwin": 3,
    "simplerenv": 1,
    "vlabench": 3,
}

_GR00T_N17_EMBODIMENT_IDS: Dict[str, int] = {
    "simpler_env_google": 0,
    "simpler_env_widowx": 1,
    "libero_sim": 2,
    "new_embodiment": 10,
    "robodojo_arx_x5": 10,
}

_ABS_NON_EEF_CFG: Dict[str, str] = {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT"}
_REL_NON_EEF_CFG: Dict[str, str] = {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT"}

_GR00T_N17_MODALITY_CONFIGS: Dict[str, Dict[str, Any]] = {
    "libero_sim": {
        "video": {"delta_indices": [0], "modality_keys": ["image", "wrist_image"]},
        "state": {"delta_indices": [0], "modality_keys": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]},
        "action": {
            "delta_indices": list(range(16)),
            "modality_keys": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            "action_configs": [dict(_ABS_NON_EEF_CFG) for _ in range(7)],
        },
        "language": {"delta_indices": [0], "modality_keys": ["annotation.human.action.task_description"]},
    },
    "simpler_env_widowx": {
        "video": {"delta_indices": [0], "modality_keys": ["image_0"]},
        "state": {"delta_indices": [0], "modality_keys": ["x", "y", "z", "roll", "pitch", "yaw", "pad", "gripper"]},
        "action": {
            "delta_indices": list(range(8)),
            "modality_keys": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            "action_configs": [dict(_ABS_NON_EEF_CFG) for _ in range(7)],
        },
        "language": {"delta_indices": [0], "modality_keys": ["annotation.human.action.task_description"]},
    },
    "simpler_env_google": {
        "video": {"delta_indices": [0], "modality_keys": ["image"]},
        "state": {"delta_indices": [0], "modality_keys": ["x", "y", "z", "rx", "ry", "rz", "rw", "gripper"]},
        "action": {
            "delta_indices": list(range(8)),
            "modality_keys": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            "action_configs": [dict(_ABS_NON_EEF_CFG) for _ in range(7)],
        },
        "language": {"delta_indices": [0], "modality_keys": ["annotation.human.action.task_description"]},
    },
    "new_embodiment": {
        "video": {"delta_indices": [0], "modality_keys": ["exterior_1_left", "wrist_left"]},
        "state": {"delta_indices": [0], "modality_keys": ["single_arm", "gripper"]},
        "action": {
            "delta_indices": list(range(16)),
            "modality_keys": ["single_arm", "gripper"],
            "action_configs": [dict(_REL_NON_EEF_CFG), dict(_ABS_NON_EEF_CFG)],
        },
        "language": {"delta_indices": [0], "modality_keys": ["annotation.language.language_instruction"]},
    },
    "robodojo_arx_x5": {
        "video": {"delta_indices": [0], "modality_keys": ["front", "left_wrist", "right_wrist"]},
        "state": {"delta_indices": [0], "modality_keys": ["left_arm", "right_arm"]},
        "action": {
            "delta_indices": list(range(16)),
            "modality_keys": ["left_arm", "right_arm"],
            "action_configs": [dict(_REL_NON_EEF_CFG), dict(_REL_NON_EEF_CFG)],
        },
        "language": {"delta_indices": [0], "modality_keys": ["annotation.human.task_description"]},
    },
}

_GR00T_N17_MODALITY_META: Dict[str, Dict[str, Dict[str, Tuple[int, int]]]] = {
    "libero_sim": {
        "state": {
            "x": (0, 1),
            "y": (1, 2),
            "z": (2, 3),
            "roll": (3, 4),
            "pitch": (4, 5),
            "yaw": (5, 6),
            "gripper": (6, 8),
        },
        "action": {
            "x": (0, 1),
            "y": (1, 2),
            "z": (2, 3),
            "roll": (3, 4),
            "pitch": (4, 5),
            "yaw": (5, 6),
            "gripper": (6, 7),
        },
    },
    "simpler_env_widowx": {
        "state": {
            "x": (0, 1),
            "y": (1, 2),
            "z": (2, 3),
            "roll": (3, 4),
            "pitch": (4, 5),
            "yaw": (5, 6),
            "pad": (6, 7),
            "gripper": (7, 8),
        },
        "action": {
            "x": (0, 1),
            "y": (1, 2),
            "z": (2, 3),
            "roll": (3, 4),
            "pitch": (4, 5),
            "yaw": (5, 6),
            "gripper": (6, 7),
        },
    },
    "simpler_env_google": {
        "state": {
            "x": (0, 1),
            "y": (1, 2),
            "z": (2, 3),
            "rx": (3, 4),
            "ry": (4, 5),
            "rz": (5, 6),
            "rw": (6, 7),
            "gripper": (7, 8),
        },
        "action": {
            "x": (0, 1),
            "y": (1, 2),
            "z": (2, 3),
            "roll": (3, 4),
            "pitch": (4, 5),
            "yaw": (5, 6),
            "gripper": (6, 7),
        },
    },
    "new_embodiment": {
        "state": {"single_arm": (0, 5), "gripper": (5, 6)},
        "action": {"single_arm": (0, 5), "gripper": (5, 6)},
    },
    "robodojo_arx_x5": {
        "state": {"left_arm": (0, 7), "right_arm": (7, 14)},
        "action": {"left_arm": (0, 7), "right_arm": (7, 14)},
    },
}

_NEW_EMBODIMENT_GROUP_STAT_KEYS: Dict[str, Dict[str, str]] = {
    "state": {
        "single_arm": "observation.state.single_arm",
        "gripper": "observation.state.gripper",
    },
    "action": {
        "single_arm": "action.single_arm",
        "gripper": "action.gripper",
    },
}


def _is_pil_image(value: Any) -> bool:
    return hasattr(value, "convert") and hasattr(value, "size") and hasattr(value, "mode")


def _is_tensor_like(value: Any) -> bool:
    return hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy")


def _is_image_like(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 3
    if _is_tensor_like(value):
        shape = getattr(value, "shape", None)
        return shape is not None and len(shape) == 3
    return _is_pil_image(value)


def _coerce_uint8_hwc(view: Any) -> np.ndarray:
    if _is_pil_image(view):
        arr = np.asarray(view.convert("RGB"), dtype=np.uint8)
    elif _is_tensor_like(view):
        t = view.detach().cpu()
        if hasattr(t, "is_floating_point") and callable(t.is_floating_point) and t.is_floating_point():
            t = t.float()
        arr = np.asarray(t.numpy())
    elif isinstance(view, np.ndarray):
        arr = view
    else:
        raise TypeError(f"Unsupported DuoRT image view type: {type(view).__name__}")

    if arr.ndim != 3:
        raise ValueError(f"DuoRT expects 3D RGB image views, got shape {arr.shape}")
    if arr.shape[-1] == 3:
        pass
    elif arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"DuoRT expects 3-channel RGB image views (HWC or CHW), got shape {arr.shape}")

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("DuoRT image view contains non-finite floating-point values")
        scaled = (
            np.clip(arr, 0.0, 1.0) * 255.0
            if (arr.size == 0 or float(arr.max()) <= 1.0)
            else np.clip(arr, 0.0, 255.0)
        )
        return np.ascontiguousarray(np.rint(scaled).astype(np.uint8))
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    raise TypeError(f"Unsupported DuoRT image dtype: {arr.dtype}")


def _is_pi05_config(config: Dict[str, Any]) -> bool:
    return str(config.get("type", "")).lower() == "pi05" or str(config.get("model_type", "")).lower() == "pi05"


def _uses_letterbox(config: Dict[str, Any], *, is_pi05: bool = False) -> bool:
    return bool(is_pi05 or config.get("resize_imgs_with_padding"))


def _letterbox_uint8(frame: Any, dst_hw: Tuple[int, int]) -> np.ndarray:
    arr = _coerce_uint8_hwc(frame)
    dst_h, dst_w = dst_hw
    src_h, src_w = int(arr.shape[0]), int(arr.shape[1])
    if src_h * dst_w == src_w * dst_h:
        return arr
    import torch
    import torch.nn.functional as F

    ratio = max(src_w / dst_w, src_h / dst_h)
    fit_h, fit_w = max(1, int(src_h / ratio)), max(1, int(src_w / ratio))
    top, left = (dst_h - fit_h) // 2, (dst_w - fit_w) // 2
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
    scaled = (
        F.interpolate(tensor, size=(fit_h, fit_w), mode="bilinear", align_corners=False, antialias=True)
        .squeeze(0)
        .permute(1, 2, 0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    out = np.zeros((dst_h, dst_w, arr.shape[2]), dtype=np.uint8)
    out[top : top + fit_h, left : left + fit_w] = scaled
    return out


def _normalize_image_batch(images: Any, instructions: Any) -> List[List[np.ndarray]]:
    instruction_count: Optional[int] = None
    if not isinstance(instructions, str) and isinstance(instructions, Sequence):
        instruction_count = len(instructions)

    if _is_image_like(images):
        samples = [[images]]
    elif isinstance(images, (list, tuple)):
        if not images:
            raise ValueError("DuoRT predict_action requires at least one image")
        if all(_is_image_like(item) for item in images):
            if instruction_count is not None and instruction_count == len(images) and len(images) > 1:
                samples = [[item] for item in images]
            else:
                samples = [list(images)]
        else:
            samples = []
            for sample in images:
                if _is_image_like(sample):
                    samples.append([sample])
                elif isinstance(sample, (list, tuple)):
                    if not sample:
                        raise ValueError("DuoRT image samples must not be empty")
                    samples.append(list(sample))
                else:
                    raise TypeError(f"Unsupported DuoRT image sample type: {type(sample).__name__}")
    else:
        raise TypeError(f"Unsupported DuoRT images type: {type(images).__name__}")

    return [[_coerce_uint8_hwc(view) for view in sample] for sample in samples]


def _normalize_instruction_batch(instructions: Any, batch_size: int) -> List[str]:
    if instructions is None:
        return [""] * batch_size
    if isinstance(instructions, str):
        if batch_size != 1:
            raise ValueError(f"Expected {batch_size} instructions, got a single string")
        return [instructions.strip()]
    if not isinstance(instructions, (list, tuple)):
        raise TypeError(f"Unsupported instructions container: {type(instructions).__name__}")
    if len(instructions) != batch_size:
        raise ValueError(f"Expected {batch_size} instructions, got {len(instructions)}")
    return [str(text).strip() for text in instructions]


def _state_to_float32_array(value: Any) -> np.ndarray:
    if _is_tensor_like(value):
        t = value.detach().cpu()
        if hasattr(t, "is_floating_point") and callable(t.is_floating_point) and t.is_floating_point():
            t = t.float()
        return np.asarray(t.numpy(), dtype=np.float32)
    if isinstance(value, (list, tuple)) and any(_is_tensor_like(v) for v in value):
        return np.stack([_state_to_float32_array(v) for v in value], axis=0)
    return np.asarray(value, dtype=np.float32)


def _normalize_state_batch(state: Any, batch_size: int) -> List[Optional[np.ndarray]]:
    if state is None:
        return [None] * batch_size
    if isinstance(state, (list, tuple)) and any(item is None for item in state):
        if len(state) != batch_size:
            raise ValueError(f"Expected {batch_size} state entries, got {len(state)}")
        return [None if item is None else _state_to_float32_array(item).reshape(-1) for item in state]
    arr = _state_to_float32_array(state)
    if arr.ndim == 1:
        if batch_size != 1:
            raise ValueError(f"Expected 2D state batch for batch_size={batch_size}, got shape {arr.shape}")
        return [arr]
    if arr.ndim == 2:
        if arr.shape[0] != batch_size:
            raise ValueError(f"State batch size {arr.shape[0]} does not match image batch size {batch_size}")
        return [arr[i] for i in range(batch_size)]
    raise ValueError(f"Unsupported state rank {arr.ndim} with shape {arr.shape}")


def _apply_external_stats(
    values: np.ndarray,
    stats_raw: Dict[str, Any],
    *,
    mode: str,
    inverse: bool,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply LoongForge Normalizer math when a checkpoint has no embedded stats."""
    out = np.array(values, dtype=np.float32, copy=True)
    if mode == "identity":
        return out
    if mode == "binary":
        return (out > 0.5).astype(np.float32)
    stats = {k: np.asarray(v, dtype=np.float32).reshape(-1) for k, v in stats_raw.items() if v is not None}
    if mode == "q99":
        lo, hi = stats["q01"], stats["q99"]
        dim = min(out.shape[-1], lo.size)
        if inverse:
            out[..., :dim] = (out[..., :dim] + 1.0) * 0.5 * (hi[:dim] - lo[:dim]) + lo[:dim]
        else:
            denom = np.where((hi[:dim] - lo[:dim]) == 0.0, eps, hi[:dim] - lo[:dim])
            out[..., :dim] = 2.0 * (out[..., :dim] - lo[:dim]) / denom - 1.0
        return out
    if mode == "min_max":
        lo, hi = stats["min"], stats["max"]
        dim = min(out.shape[-1], lo.size)
        if inverse:
            out[..., :dim] = (out[..., :dim] + 1.0) * 0.5 * (hi[:dim] - lo[:dim]) + lo[:dim]
        else:
            denom = np.where((hi[:dim] - lo[:dim]) == 0.0, eps, hi[:dim] - lo[:dim])
            out[..., :dim] = 2.0 * (out[..., :dim] - lo[:dim]) / denom - 1.0
        return out
    if mode == "mean_std":
        mean, std = stats["mean"], stats["std"]
        dim = min(out.shape[-1], mean.size)
        if inverse:
            out[..., :dim] = out[..., :dim] * std[:dim] + mean[:dim]
        else:
            safe_std = np.where(std[:dim] == 0.0, eps, std[:dim])
            out[..., :dim] = (out[..., :dim] - mean[:dim]) / safe_std
        return out
    if mode == "scale":
        abs_max = np.maximum(np.abs(stats["min"]), np.abs(stats["max"]))
        dim = min(out.shape[-1], abs_max.size)
        if inverse:
            out[..., :dim] = out[..., :dim] * abs_max[:dim]
        else:
            denom = np.where(abs_max[:dim] == 0.0, eps, abs_max[:dim])
            out[..., :dim] = out[..., :dim] / denom
        return out
    raise ValueError(f"Unsupported eval_normalization_mode={mode!r}")


def _parse_cuda_device_index(device_spec: Any) -> int:
    if isinstance(device_spec, int):
        return device_spec
    text = str(device_spec or "cuda").strip()
    if text == "cuda":
        return 0
    if text.startswith("cuda:"):
        return int(text.split(":", 1)[1])
    if text.isdigit():
        return int(text)
    raise ValueError(f"DuoRT requires a CUDA device ('cuda' or 'cuda:<index>'), got {device_spec!r}")


def _resolve_checkpoint_arg(ckpt_path: str) -> str:
    expanded = Path(ckpt_path).expanduser()
    if ckpt_path.startswith(("~", "/", ".")) or expanded.exists():
        return str(expanded)
    return ckpt_path


def _effective_processor_modes(processor: Any) -> Tuple[str, str]:
    inner = getattr(processor, "_norm", None)
    if getattr(processor, "_feature_transform", None) is not None:
        return "lingbot", "lingbot"
    state_mode = getattr(processor, "state_mode", None)
    action_mode = getattr(processor, "action_mode", None)
    if state_mode is None and inner is not None:
        state_mode = getattr(inner, "state_mode", "none")
    if action_mode is None and inner is not None:
        action_mode = getattr(inner, "action_mode", "none")
    return str(state_mode or "none"), str(action_mode or "none")


def _encode_pi05_stateless_prompt(tok: Any, text: str, prompt_format: str) -> List[int]:
    """Encode a stateless Pi0.5 prompt to PaliGemma token IDs matching ``PI05Policy.predict_action``."""
    if prompt_format == "openpi":
        cleaned = text.strip().replace("_", " ").replace("\n", " ")
        body_ids = [int(v) for v in tok.encode(cleaned, add_special_tokens=False).ids]
        newline_ids = [int(v) for v in tok.encode("\n", add_special_tokens=False).ids]
        return [_PALIGEMMA_BOS_ID, *body_ids, *newline_ids]

    if prompt_format == "raw":
        formatted = f"{text.strip().lower()}\n" if text.strip() else ""
    elif prompt_format == "task_action":
        formatted = f"Task: {text.strip()};\nAction: "
    else:
        raise ValueError(
            f"Unsupported pi05 prompt_format={prompt_format!r}; expected one of {_VALID_PI05_PROMPT_FORMATS}"
        )

    if not formatted:
        return [_PALIGEMMA_BOS_ID]
    ids = [int(v) for v in tok.encode(formatted).ids]
    if not ids or ids[0] != _PALIGEMMA_BOS_ID:
        return [_PALIGEMMA_BOS_ID, *ids]
    return ids


def _encode_pi05_stateful_prompt(tok: Any, text: str, norm_state: Any) -> List[int]:
    """Encode a stateful Pi0.5 prompt matching ``StateDiscretizationTransform`` (unpadded ``np.digitize``)."""
    if hasattr(norm_state, "detach"):
        state_np = norm_state.detach().cpu().float().numpy().reshape(-1)
    else:
        state_np = np.asarray(norm_state, dtype=np.float32).reshape(-1)
    bins = np.linspace(-1.0, 1.0, 257)[:-1]
    discretized = np.digitize(state_np, bins=bins) - 1
    cleaned = text.strip().replace("_", " ").replace("\n", " ")
    state_str = " ".join(str(int(v)) for v in discretized.tolist())
    formatted = f"Task: {cleaned}, State: {state_str};\nAction: "
    ids = [int(v) for v in tok.encode(formatted).ids]
    if not ids or ids[0] != _PALIGEMMA_BOS_ID:
        return [_PALIGEMMA_BOS_ID, *ids]
    return ids


class DuoRTPredictActionModel:
    """Wrap ``duort.Engine`` behind LoongForge's ``PredictActionModel`` contract."""

    def __init__(
        self,
        engine: Any,
        processor: Any,
        *,
        raw_config: Optional[Dict[str, Any]] = None,
        action_horizon: Optional[int] = None,
        chunk_execute_steps: int = 0,
        delta_action_dims: int = 0,
        normalization_mode: str = "q99",
        pi05_prompt_format: Optional[str] = None,
        pi05_image_normalize_mode: Optional[str] = None,
        initial_domain_id: Optional[int] = None,
        uses_lerobot_letterbox: Optional[bool] = None,
        cleanup_callback: Optional[Callable[[], None]] = None,
        torch_module: Any = None,
    ) -> None:
        if normalization_mode not in _VALID_NORMALIZATION_MODES:
            raise ValueError(
                f"Invalid eval_normalization_mode={normalization_mode!r}; expected one of {_VALID_NORMALIZATION_MODES}"
            )
        if int(delta_action_dims) < 0:
            raise ValueError(f"delta_action_dims must be >= 0, got {delta_action_dims}")
        if pi05_prompt_format is not None and pi05_prompt_format not in _VALID_PI05_PROMPT_FORMATS:
            raise ValueError(
                f"Invalid pi05 prompt_format={pi05_prompt_format!r}; expected one of {_VALID_PI05_PROMPT_FORMATS}"
            )
        if pi05_image_normalize_mode is not None and pi05_image_normalize_mode not in _VALID_IMAGE_NORMALIZE_MODES:
            raise ValueError(
                f"Invalid eval_image_normalize_mode={pi05_image_normalize_mode!r}; "
                f"expected one of {_VALID_IMAGE_NORMALIZE_MODES}"
            )

        if torch_module is None:
            import torch as torch_module
        self._torch = torch_module
        self._engine = engine
        self._processor = processor
        self._raw_config = dict(raw_config or {})
        self._normalization_mode = normalization_mode
        self._pi05_prompt_format = pi05_prompt_format
        self._pi05_image_normalize_mode = pi05_image_normalize_mode
        proc_cls_name = type(processor).__name__
        self._is_xvla = proc_cls_name == "XVLAProcessor" or hasattr(processor, "set_domain_id")
        self._is_pi05 = not self._is_xvla and (
            pi05_prompt_format is not None
            or pi05_image_normalize_mode is not None
            or proc_cls_name == "Pi05Processor"
            or _is_pi05_config(self._raw_config)
        )
        self._chunk_execute_steps = max(0, int(chunk_execute_steps))
        self._delta_action_dims = int(delta_action_dims)
        proc_default_did = getattr(getattr(processor, "cfg", None), "domain_id", None)
        resolved_default_did = (
            int(initial_domain_id)
            if initial_domain_id is not None
            else (int(proc_default_did) if proc_default_did is not None else None)
        )
        self._default_domain_id: Optional[int] = resolved_default_did
        self._active_domain_id: Optional[int] = resolved_default_did
        self._cleanup_callback = cleanup_callback
        self._closed = False

        if uses_lerobot_letterbox is None:
            uses_lerobot_letterbox = not self._is_xvla and (
                self._is_pi05
                or any(cls.__name__ == "LeRobotPolicyProcessor" for cls in type(processor).__mro__)
            )
        self._letterbox = bool(uses_lerobot_letterbox) and _uses_letterbox(self._raw_config, is_pi05=self._is_pi05)
        self._target_camera_keys = [str(k) for k in (getattr(processor, "camera_keys", None) or ())]

        stg0 = engine._slow_stage0_for_stream(0) if hasattr(engine, "_slow_stage0_for_stream") else None
        self._slow_stage0 = stg0
        self._slow_has_slot_state = bool(stg0 is not None and getattr(stg0, "accepts_slow_state", False))
        self._slow_accepts_state = bool(getattr(processor, "slow_state_input", False) or self._slow_has_slot_state)
        fast_spec = getattr(engine, "_fast_spec", None)
        self._fast_obs_is_noise = bool(fast_spec is not None and getattr(fast_spec, "fast_obs_is_noise", False))
        self._processor_state_mode, self._processor_action_mode = _effective_processor_modes(processor)

        raw_h = (
            action_horizon
            if action_horizon is not None
            else (
                processor.default_action_horizon
                if getattr(processor, "default_action_horizon", None) is not None
                else engine.horizon_steps
            )
        )
        eff_h = min(int(raw_h), int(engine.horizon_steps))
        max_h = getattr(processor, "max_action_horizon", None)
        if max_h is not None:
            eff_h = min(eff_h, int(max_h))
        if eff_h < 1:
            raise ValueError(f"action_horizon must be >= 1, got {eff_h}")
        self._action_horizon = eff_h
        self.supports_batching = True

        if initial_domain_id is not None:
            self._set_domain_id(int(initial_domain_id))

    @property
    def action_horizon(self) -> int:
        """Decoded horizon per inference before optional ``chunk_execute_steps`` truncation."""
        return self._action_horizon

    def close(self) -> None:
        """Stop the underlying DuoRT scheduler threads and remove staged checkpoint temp dirs."""
        if self._closed:
            return
        self._closed = True
        try:
            stop_fn = getattr(self._engine, "stop", None)
            if callable(stop_fn):
                stop_fn()
        finally:
            if self._cleanup_callback is not None:
                self._cleanup_callback()

    def _get_pi05_tokenizer(self) -> Any:
        for owner in (self._processor, self._slow_stage0):
            getter = getattr(owner, "_get_tokenizer", None)
            if callable(getter):
                return getter()
        raise RuntimeError("Pi0.5 tokenizer is unavailable on processor and Slow stage")

    def _set_domain_id(self, domain_id: int) -> None:
        did = int(domain_id)
        if hasattr(self._processor, "set_domain_id"):
            self._processor.set_domain_id(did)
        deployment = getattr(self._engine, "deployment", None)
        if deployment is not None:
            for shard in getattr(deployment, "fast_shards", ()):
                setter = getattr(shard, "set_domain_id", None)
                if callable(setter):
                    setter(did)
        self._active_domain_id = did

    def _coerce_domain_id(self, domain_id: Any) -> Optional[int]:
        if domain_id is None:
            return None
        if hasattr(domain_id, "item"):
            arr = np.asarray(domain_id).reshape(-1)
            if arr.size == 0:
                return None
            if arr.size > 1 and len({int(v) for v in arr.tolist()}) > 1:
                raise ValueError(f"Mixed domain_id values in one batch are not supported: {arr.tolist()}")
            return int(arr[0])
        if isinstance(domain_id, (list, tuple)):
            if not domain_id:
                return None
            unique = {int(v) for v in domain_id}
            if len(unique) > 1:
                raise ValueError(f"Mixed domain_id values in one batch are not supported: {list(domain_id)}")
            return int(domain_id[0])
        return int(domain_id)

    def _prepare_views(
        self,
        views: List[np.ndarray],
        image_mask: Optional[Sequence[bool]],
    ) -> Any:
        slow_shape = tuple(getattr(self._engine, "slow_obs_shape", ()) or ())
        dst_hw = (int(slow_shape[2]), int(slow_shape[3])) if len(slow_shape) == 4 else None

        prepared: List[np.ndarray] = []
        for idx, view in enumerate(views):
            if image_mask is not None and idx < len(image_mask) and not bool(image_mask[idx]):
                continue
            arr = _letterbox_uint8(view, dst_hw) if (self._letterbox and dst_hw is not None) else np.asarray(view)
            prepared.append(arr)

        if self._is_xvla:
            return prepared
        if self._target_camera_keys and len(self._target_camera_keys) == len(prepared):
            return {cam_key: prepared[idx] for idx, cam_key in enumerate(self._target_camera_keys)}
        return prepared

    def _run_sub_batch(
        self,
        procs: List[Any],
        prompts: List[Any],
        raw_states: List[Optional[np.ndarray]],
        dataset_stats: Optional[Dict[str, Any]],
    ) -> List[np.ndarray]:
        torch = self._torch
        if any(p.slow_obs is None for p in procs):
            raise ValueError("DuoRT predict_action requires camera images")

        slow_batch = torch.stack([p.slow_obs for p in procs], dim=0)
        if self._pi05_image_normalize_mode in ("identity", "imagenet"):
            x_01 = slow_batch.float() * (1.0 / 255.0) if slow_batch.dtype == torch.uint8 else slow_batch.float()
            if self._pi05_image_normalize_mode == "imagenet":
                mean = torch.tensor(_IMAGENET_MEAN, dtype=torch.float32, device=x_01.device).view(1, 1, 3, 1, 1)
                std = torch.tensor(_IMAGENET_STD, dtype=torch.float32, device=x_01.device).view(1, 1, 3, 1, 1)
                x_01 = (x_01 - mean) / std
            # DuoRT's SigLIPVisionTower applies ``images * 2.0 - 1.0`` internally;
            # pre-scaling ``0.5 * target + 0.5`` yields exact ``target`` entering SigLIP.
            slow_batch = x_01.mul_(0.5).add_(0.5)

        states: Optional[List[Any]] = None
        if not self._is_pi05 and self._slow_accepts_state:
            present = [p.norm_state is not None for p in procs]
            if any(present):
                if not all(present):
                    raise ValueError("Cannot mix stateful and stateless observations in one predict_action batch")
                states = [p.norm_state for p in procs]
            elif self._slow_has_slot_state:
                raise ValueError("Checkpoint Slow stage requires proprioceptive state in predict_action")

        fast_batch: Any = None
        if not self._fast_obs_is_noise or any(p.fast_obs is not None for p in procs):
            if any(p.fast_obs is None for p in procs):
                raise ValueError("Checkpoint Fast stage requires proprioceptive state in predict_action")
            fast_batch = torch.stack([p.fast_obs for p in procs], dim=0)

        chunks = self._engine.infer_batch(
            slow_batch,
            fast_batch,
            prompts=prompts,
            states=states,
            stream_ids=list(range(len(procs))),
            wait_slow=True,
            cpu=True,
        )

        ext_action_stats = (
            dataset_stats["action"]
            if (isinstance(dataset_stats, dict) and isinstance(dataset_stats.get("action"), dict))
            else None
        )
        has_ext_action_stats = self._normalization_mode in ("identity", "binary") or ext_action_stats is not None
        use_ext_action_stats = (
            not self._is_xvla
            and has_ext_action_stats
            and (self._is_pi05 or self._processor_action_mode == "none")
        )
        out_act_dim = getattr(self._processor, "out_action_dim", None)
        delta_dims = self._delta_action_dims
        outputs: List[np.ndarray] = []
        for idx, proc in enumerate(procs):
            if use_ext_action_stats and self._processor_action_mode != "none":
                raw_chunk = chunks[idx][: self._action_horizon]
                if out_act_dim is not None and raw_chunk.shape[-1] > int(out_act_dim):
                    raw_chunk = raw_chunk[..., : int(out_act_dim)]
                arr = raw_chunk.detach().cpu().float().numpy().astype(np.float32, copy=False)
            else:
                actions_t = self._processor.postprocess_actions(
                    chunks[idx],
                    horizon=self._action_horizon,
                    context=proc.context,
                )
                arr = actions_t.detach().cpu().numpy().astype(np.float32, copy=False)
            if use_ext_action_stats:
                arr = _apply_external_stats(
                    arr,
                    ext_action_stats or {},
                    mode=self._normalization_mode,
                    inverse=True,
                )
            if delta_dims > 0:
                anchor = raw_states[idx]
                assert anchor is not None
                if anchor.size < delta_dims or arr.shape[-1] < delta_dims:
                    raise ValueError(
                        f"delta_action_dims={delta_dims} exceeds state size {anchor.size} "
                        f"or action dim {arr.shape[-1]}"
                    )
                arr = arr.copy()
                arr[:, :delta_dims] += anchor[:delta_dims][None, :]
            outputs.append(arr)
        return outputs

    def predict_action(
        self,
        images: Any,
        instructions: Any,
        state: Optional[Any] = None,
        dataset_stats: Optional[Dict[str, Any]] = None,
        *,
        image_mask: Optional[Sequence[bool]] = None,
        seeds: Optional[Sequence[int]] = None,
        domain_id: Optional[Any] = None,
    ) -> np.ndarray:
        """Infer a ``(B, H, D)`` float32 action chunk via ``duort.Engine``."""
        torch = self._torch

        req_domain_id = self._coerce_domain_id(domain_id)
        target_domain_id = req_domain_id if req_domain_id is not None else self._default_domain_id
        if target_domain_id is not None and target_domain_id != self._active_domain_id:
            self._set_domain_id(target_domain_id)

        image_batch = _normalize_image_batch(images, instructions)
        batch_size = len(image_batch)
        instruction_batch = _normalize_instruction_batch(instructions, batch_size)
        raw_state_batch = _normalize_state_batch(state, batch_size)
        if self._delta_action_dims > 0 and any(s is None for s in raw_state_batch):
            raise ValueError("delta_action_dims > 0 requires raw proprioceptive state in predict_action")

        seed_list: Optional[List[int]] = None
        if seeds is not None:
            seed_list = [int(s) for s in seeds]
            if len(seed_list) != batch_size:
                raise ValueError(f"Expected {batch_size} seeds, got {len(seed_list)}")

        ext_state_stats = (
            dataset_stats["observation.state"]
            if (isinstance(dataset_stats, dict) and isinstance(dataset_stats.get("observation.state"), dict))
            else None
        )
        has_ext_state_stats = self._normalization_mode in ("identity", "binary") or ext_state_stats is not None
        use_ext_state_stats = (
            not self._is_xvla
            and has_ext_state_stats
            and (self._is_pi05 or self._processor_state_mode == "none")
        )

        pi05_tok: Any = None
        if self._is_pi05:
            pi05_tok = self._get_pi05_tokenizer()

        procs: List[Any] = []
        engine_prompts: List[Any] = []
        fast_shape = tuple(getattr(self._engine, "fast_obs_shape", ()) or ())
        slow_shape = tuple(getattr(self._engine, "slow_obs_shape", ()) or ())
        for idx in range(batch_size):
            duort_obs: Dict[str, Any] = {
                "images": self._prepare_views(image_batch[idx], image_mask),
                "prompt": instruction_batch[idx],
            }
            sample_state = raw_state_batch[idx]
            ext_norm_state: Optional[np.ndarray] = None
            if sample_state is not None:
                if use_ext_state_stats:
                    ext_norm_state = _apply_external_stats(
                        sample_state,
                        ext_state_stats or {},
                        mode=self._normalization_mode,
                        inverse=False,
                    )
                    if self._processor_state_mode == "none":
                        duort_obs["state"] = ext_norm_state
                else:
                    duort_obs["state"] = sample_state
            if seed_list is not None and self._fast_obs_is_noise and fast_shape:
                gen = torch.Generator()
                gen.manual_seed(seed_list[idx])
                duort_obs["fast_obs"] = torch.randn(fast_shape, generator=gen, dtype=torch.float32)

            proc = self._processor.preprocess_observation(
                duort_obs,
                slow_obs_shape=slow_shape,
                fast_obs_shape=fast_shape,
                fast_obs_is_noise=self._fast_obs_is_noise,
            )
            procs.append(proc)
            if self._is_pi05:
                if sample_state is not None:
                    pi05_norm_st = (
                        ext_norm_state
                        if ext_norm_state is not None
                        else (proc.norm_state if proc.norm_state is not None else sample_state)
                    )
                    engine_prompts.append(_encode_pi05_stateful_prompt(pi05_tok, instruction_batch[idx], pi05_norm_st))
                else:
                    fmt = self._pi05_prompt_format or "task_action"
                    engine_prompts.append(_encode_pi05_stateless_prompt(pi05_tok, instruction_batch[idx], fmt))
            else:
                engine_prompts.append(proc.prompt if proc.prompt is not None else "")

        cap = max(1, int(getattr(self._engine, "num_streams", 1)))
        all_rows: List[np.ndarray] = []
        for start in range(0, batch_size, cap):
            all_rows.extend(
                self._run_sub_batch(
                    procs[start : start + cap],
                    engine_prompts[start : start + cap],
                    raw_state_batch[start : start + cap],
                    dataset_stats,
                )
            )

        out = np.stack(all_rows, axis=0).astype(np.float32, copy=False)
        if self._chunk_execute_steps > 0 and out.shape[1] > self._chunk_execute_steps:
            out = out[:, : self._chunk_execute_steps]
        return out


def _infer_pi05_num_cameras(
    raw_model_dict: Dict[str, Any],
    raw_bench_dict: Dict[str, Any],
) -> Optional[int]:
    view_layout = str(raw_model_dict.get("view_layout") or "").strip().lower()
    if view_layout:
        if view_layout not in _PI05_VIEW_LAYOUT_COUNTS:
            raise ValueError(f"Unsupported pi05 view_layout: {view_layout!r}")
        return _PI05_VIEW_LAYOUT_COUNTS[view_layout]
    bench_name = str(raw_bench_dict.get("name") or "").strip().lower()
    if bench_name.startswith("libero"):
        bench_name = "libero"
    return _PI05_BENCHMARK_VIEW_COUNTS.get(bench_name)


def _resolve_eval_normalization_mode(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
) -> str:
    raw_norm = raw_server_dict.get("eval_normalization_mode")
    if raw_norm is None:
        raw_norm = raw_model_dict.get("eval_normalization_mode")
    if raw_norm is None:
        raw_norm = server_args.eval_normalization_mode
    norm_mode = str("q99" if raw_norm is None else raw_norm)
    if norm_mode not in _VALID_NORMALIZATION_MODES:
        raise ValueError(
            f"Invalid eval_normalization_mode={norm_mode!r}; expected one of {_VALID_NORMALIZATION_MODES}"
        )
    return norm_mode


def _validate_pi05_eval_options(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
) -> Tuple[str, str]:
    _resolve_eval_normalization_mode(server_args, raw_model_dict, raw_server_dict)
    raw_img_norm = raw_server_dict.get("eval_image_normalize_mode")
    if raw_img_norm is None:
        raw_img_norm = raw_model_dict.get("eval_image_normalize_mode")
    if raw_img_norm is None:
        raw_img_norm = server_args.eval_image_normalize_mode
    img_norm = str("identity" if raw_img_norm is None else raw_img_norm)
    if img_norm not in _VALID_IMAGE_NORMALIZE_MODES:
        raise ValueError(
            f"Invalid eval_image_normalize_mode={img_norm!r}; expected one of {_VALID_IMAGE_NORMALIZE_MODES}"
        )

    raw_prompt_fmt = raw_model_dict.get("prompt_format")
    prompt_format = str("task_action" if raw_prompt_fmt is None else raw_prompt_fmt)
    if prompt_format not in _VALID_PI05_PROMPT_FORMATS:
        raise ValueError(
            f"Invalid pi05 prompt_format={prompt_format!r}; expected one of {_VALID_PI05_PROMPT_FORMATS}"
        )
    return prompt_format, img_norm


def _statistics_candidates_for_gr00t(server_args: EvalServerArgs, ckpt_dir: Path) -> List[Path]:
    if server_args.dataset_statistics_path:
        return [Path(server_args.dataset_statistics_path).expanduser()]
    return [ckpt_dir / "statistics.json", ckpt_dir / "processor" / "statistics.json"]


def _gr00t_modality_layout_matches(mod_entry: Any, expected_cfg: Dict[str, Any]) -> bool:
    if not isinstance(mod_entry, dict):
        return False
    for modality in ("state", "action"):
        sub = mod_entry.get(modality)
        if isinstance(sub, dict) and "modality_keys" in sub:
            if list(sub["modality_keys"]) != list(expected_cfg[modality]["modality_keys"]):
                return False
    return True


def _resolve_requested_embodiment_tag(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
) -> Optional[str]:
    explicit_tag = raw_server_dict.get("embodiment_tag") or raw_model_dict.get("embodiment_tag")
    if explicit_tag:
        return str(explicit_tag)
    if server_args.model_type == "gr00tn1d7":
        return str(server_args.embodiment_tag)
    return None


def _resolve_embodiment_tag(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
    ckpt_dir: Path,
) -> Optional[str]:
    tag = _resolve_requested_embodiment_tag(server_args, raw_model_dict, raw_server_dict)
    if tag in _GR00T_STATISTICS_TAG_ALIASES:
        alias = _GR00T_STATISTICS_TAG_ALIASES[tag]
        expected_mod_cfg = _GR00T_N17_MODALITY_CONFIGS.get(tag)
        proc_cands = (ckpt_dir / "processor_config.json", ckpt_dir / "processor" / "processor_config.json")
        proc_has_alias_only = False
        for pc in proc_cands:
            if pc.is_file():
                mod_cfgs = ((json.loads(pc.read_text(encoding="utf-8")) or {}).get("processor_kwargs") or {}).get(
                    "modality_configs"
                ) or {}
                if (
                    tag not in mod_cfgs
                    and alias in mod_cfgs
                    and (expected_mod_cfg is None or _gr00t_modality_layout_matches(mod_cfgs[alias], expected_mod_cfg))
                ):
                    proc_has_alias_only = True
                break
        if proc_has_alias_only:
            for cand in _statistics_candidates_for_gr00t(server_args, ckpt_dir):
                if cand.is_file():
                    stats_keys = set((json.loads(cand.read_text(encoding="utf-8")) or {}).keys())
                    if tag not in stats_keys and alias in stats_keys:
                        return alias
                    break
    return tag


def _coerce_gr00t_n17_statistics(raw_stats: Dict[str, Any], embodiment_tag: str) -> Dict[str, Any]:
    """Coerce checkpoint-style, aliased, or raw-LeRobot statistics to GR00T-N1.7 ``statistics.json`` schema."""
    stats = dict(raw_stats)
    alias = _GR00T_STATISTICS_TAG_ALIASES.get(embodiment_tag)
    if embodiment_tag not in stats and alias is not None and alias in stats:
        stats[embodiment_tag] = stats[alias]

    if embodiment_tag in stats and isinstance(stats[embodiment_tag], dict):
        tag_entry = stats[embodiment_tag]
        if not {"state", "action"}.issubset(tag_entry):
            raise ValueError(f"GR00T-N1.7 statistics for {embodiment_tag!r} must include 'state' and 'action'")
        return stats

    if "observation.state" in stats and "action" in stats:
        if embodiment_tag not in _GR00T_N17_MODALITY_META:
            raise ValueError(
                f"Cannot convert raw LeRobot statistics for unknown GR00T-N1.7 embodiment_tag={embodiment_tag!r}"
            )
        meta = _GR00T_N17_MODALITY_META[embodiment_tag]
        mod_cfg = _GR00T_N17_MODALITY_CONFIGS[embodiment_tag]
        converted: Dict[str, Any] = {}
        for modality, src_key in (("state", "observation.state"), ("action", "action")):
            src_stats = stats[src_key]
            converted[modality] = {}
            for group_key in mod_cfg[modality]["modality_keys"]:
                grp_src_key = (
                    _NEW_EMBODIMENT_GROUP_STAT_KEYS.get(modality, {}).get(group_key)
                    if embodiment_tag == "new_embodiment"
                    else None
                )
                grp_src = stats.get(grp_src_key) if grp_src_key else None
                if isinstance(grp_src, dict):
                    converted[modality][group_key] = {
                        sk: np.asarray(sv).tolist() for sk, sv in grp_src.items() if sv is not None
                    }
                else:
                    lo, hi = meta[modality][group_key]
                    converted[modality][group_key] = {
                        sk: np.asarray(sv)[lo:hi].tolist() for sk, sv in src_stats.items() if sv is not None
                    }
        if "relative_action" in stats and isinstance(stats["relative_action"], dict):
            converted["relative_action"] = deepcopy(stats["relative_action"])
        return {embodiment_tag: converted}

    raise ValueError(
        "GR00T-N1.7 statistics must be either checkpoint-style "
        "{embodiment: {state, action, relative_action}} or raw LeRobot "
        "{'observation.state', 'action', ...} stats."
    )


def _discover_lingbotvla_root() -> Optional[Path]:
    env_root = os.environ.get("LINGBOTVLA_ROOT")
    if env_root:
        cand = Path(env_root).expanduser()
        if cand.is_dir():
            return cand.resolve()
    spec = importlib.util.find_spec("lingbotvla")
    if spec is not None and spec.origin is not None:
        return Path(spec.origin).resolve().parents[1]
    return None


def _create_symlinked_ckpt_dir(
    ckpt_dir: Path,
    *,
    extra_links: Optional[Dict[str, Path]] = None,
    json_files: Optional[Dict[str, Any]] = None,
    exclude_names: Optional[Sequence[str]] = None,
) -> tempfile.TemporaryDirectory[str]:
    temp_dir = tempfile.TemporaryDirectory(prefix="duort_loongforge_ckpt_")
    try:
        staged = Path(temp_dir.name)
        skip = set(extra_links or ()) | set(json_files or ()) | set(exclude_names or ())
        for item in ckpt_dir.iterdir():
            if item.name not in skip:
                (staged / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
        for rel_name, target in (extra_links or {}).items():
            (staged / rel_name).symlink_to(target.resolve(), target_is_directory=target.is_dir())
        for rel_name, payload in (json_files or {}).items():
            (staged / rel_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return temp_dir
    except Exception:
        temp_dir.cleanup()
        raise


_PI05_EMBEDDED_NORMALIZER_NAMES = (
    "norm_stats.json",
    "dataset_stats.json",
    "stats.json",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "meta",
)


_XVLA_ARCH_CONFIG_KEYS = frozenset(
    {
        "florence_config",
        "hidden_size",
        "depth",
        "num_heads",
        "mlp_ratio",
        "num_domains",
        "len_soft_prompts",
        "dim_time",
        "max_len_seq",
        "use_hetero_proj",
        "action_mode",
        "num_actions",
        "chunk_size",
        "max_action_dim",
        "real_action_dim",
        "max_state_dim",
        "use_proprio",
        "num_views",
        "num_image_views",
        "image_size",
        "language_max_length",
        "tokenizer_max_length",
        "num_inference_steps",
        "num_denoising_steps",
        "steps",
        "hf_florence_layout",
        "rtc_conditioning_supported",
    }
)


def _has_safetensors_weights(ckpt_dir: Path) -> bool:
    return (ckpt_dir / "model.safetensors").is_file() or (ckpt_dir / "model.safetensors.index.json").is_file()


def _validate_local_checkpoint_weights(ckpt_dir: Path) -> None:
    if not ckpt_dir.is_dir():
        return
    if _has_safetensors_weights(ckpt_dir) or (ckpt_dir / "params" / "_METADATA").is_file():
        return
    if (
        (ckpt_dir / "dcp" / ".metadata").is_file()
        or (ckpt_dir / ".metadata").is_file()
        or any(ckpt_dir.glob("*.distcp"))
    ):
        raise ValueError(
            f"Checkpoint directory {ckpt_dir} uses PyTorch Distributed Checkpoint (DCP) format; "
            "DuoRT requires safetensors checkpoints (save or export with --save-format safetensors)."
        )
    if (ckpt_dir / "adapter_model.safetensors").is_file() or (ckpt_dir / "adapter_config.json").is_file():
        raise ValueError(
            f"Checkpoint directory {ckpt_dir} contains unmerged LoRA adapter weights without model.safetensors; "
            "merge the adapter into full safetensors weights before serving with DuoRT."
        )
    if any(ckpt_dir.glob("*.pt")) or any(ckpt_dir.glob("*.pth")) or any(ckpt_dir.glob("*.bin")):
        raise ValueError(
            f"Checkpoint directory {ckpt_dir} contains PyTorch (.pt/.bin) weights without model.safetensors; "
            "DuoRT requires safetensors checkpoints (save with --save-format safetensors)."
        )


def _synthesize_pi05_config(raw_model_dict: Dict[str, Any]) -> Dict[str, Any]:
    img_sz = int(raw_model_dict.get("image_size", 224) or 224)
    return {
        "type": "pi05",
        "chunk_size": int(raw_model_dict.get("action_horizon", 50) or 50),
        "max_action_dim": int(raw_model_dict.get("max_action_dim", 32) or 32),
        "max_state_dim": int(raw_model_dict.get("max_state_dim", 32) or 32),
        "num_inference_steps": int(raw_model_dict.get("num_inference_steps", 10) or 10),
        "image_resolution": [img_sz, img_sz],
    }


def _synthesize_gr00t_config(raw_model_dict: Dict[str, Any]) -> Dict[str, Any]:
    cfg = {
        k: deepcopy(v)
        for k, v in raw_model_dict.items()
        if k not in ("type", "backend", "model_type", "_target_") and v is not None
    }
    cfg["model_type"] = "gr00t_n1_7"
    return cfg


def _synthesize_xvla_config(
    raw_model_dict: Dict[str, Any],
    tokenizer_repo: Optional[str] = None,
) -> Dict[str, Any]:
    base: Dict[str, Any] = {}
    if tokenizer_repo:
        tok_cfg = Path(tokenizer_repo).expanduser() / "config.json"
        if tok_cfg.is_file():
            loaded = json.loads(tok_cfg.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base.update({k: deepcopy(v) for k, v in loaded.items() if k in _XVLA_ARCH_CONFIG_KEYS})
    overrides = {
        k: deepcopy(v)
        for k, v in raw_model_dict.items()
        if k not in ("type", "backend", "model_type", "_target_") and v is not None
    }
    if "domain_id" in overrides and int(overrides["domain_id"]) < 0:
        overrides.pop("domain_id")
    if "num_actions" not in overrides and "action_horizon" in overrides:
        overrides["num_actions"] = int(overrides["action_horizon"])
    return {**base, **overrides, "model_type": "xvla", "type": "xvla"}


def _resolve_local_ckpt_without_config(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
    ckpt_cand: Path,
) -> Optional[Tuple[Dict[str, Any], Path]]:
    if not ckpt_cand.is_dir():
        return None
    _validate_local_checkpoint_weights(ckpt_cand)
    if (ckpt_cand / "config.json").is_file() or (ckpt_cand / "params" / "_METADATA").is_file():
        return None
    if not _has_safetensors_weights(ckpt_cand):
        return None
    if server_args.model_type == "pi05":
        return _synthesize_pi05_config(raw_model_dict), ckpt_cand
    if server_args.model_type == "gr00tn1d7":
        return _synthesize_gr00t_config(raw_model_dict), ckpt_cand
    if server_args.model_type == "xvla":
        xvla_tok = _resolve_tokenizer_repo(server_args, raw_model_dict, raw_server_dict)
        return _synthesize_xvla_config(raw_model_dict, xvla_tok), ckpt_cand
    return None


def _has_lingbot_visual_input_features(ckpt_cfg: Dict[str, Any]) -> bool:
    in_feats = ckpt_cfg.get("input_features")
    if not isinstance(in_feats, dict):
        return False
    return any(
        isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in str(k)
        for k, v in in_feats.items()
    )


def _scan_lingbot_post_train_sources(
    ckpt_dir: Path,
) -> Tuple[Optional[Path], Optional[Dict[str, Any]], Optional[Path], Optional[Path], Optional[str]]:
    cand_yamls: List[Path] = []
    for p in (ckpt_dir / "lingbotvla_cli.yaml", ckpt_dir / "robot_config.yaml"):
        if p.is_file():
            cand_yamls.append(p)
    train_dir = ckpt_dir / "training"
    if train_dir.is_dir():
        for p in sorted([*train_dir.glob("*.yaml"), *train_dir.glob("*.yml")]):
            if p.is_file() and p not in cand_yamls:
                cand_yamls.append(p)
    if ckpt_dir.name == "hf_ckpt":
        anc_cli = ckpt_dir.parent.parent.parent / "lingbotvla_cli.yaml"
        if anc_cli.is_file() and anc_cli not in cand_yamls:
            cand_yamls.append(anc_cli)

    train_yaml_path: Optional[Path] = None
    train_doc: Optional[Dict[str, Any]] = None
    fallback_tok: Optional[str] = None
    robot_docs: List[Tuple[Path, Dict[str, Any]]] = []
    for yp in cand_yamls:
        doc = yaml.safe_load(yp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            continue
        d_sub = doc.get("data")
        if train_yaml_path is None and isinstance(d_sub, dict) and any(
            k in d_sub for k in ("cameras", "joints", "norm_type")
        ):
            train_yaml_path = yp
            train_doc = doc
            model_sub = doc.get("model") if isinstance(doc.get("model"), dict) else {}
            fallback_tok = str(model_sub.get("tokenizer_path") or "").strip() or None
        if isinstance(doc.get("states"), list) and isinstance(doc.get("actions"), list):
            robot_docs.append((yp, doc))

    robot_yaml_path: Optional[Path] = None
    if robot_docs:
        data_cfg = train_doc.get("data") if (train_doc and isinstance(train_doc.get("data"), dict)) else {}
        data_name = str(data_cfg.get("data_name", "")) if isinstance(data_cfg, dict) else ""
        matched = [yp for yp, _doc in robot_docs if data_name and yp.stem == data_name]
        robot_yaml_path = matched[0] if matched else robot_docs[0][0]

    norm_stats_path: Optional[Path] = None
    for np_cand in (train_dir / "norm_stats.json", ckpt_dir / "norm_stats.json"):
        if not np_cand.is_file():
            continue
        raw = json.loads(np_cand.read_text(encoding="utf-8"))
        ns = raw.get("norm_stats", raw) if isinstance(raw, dict) else {}
        if isinstance(ns, dict) and any(
            str(k).startswith(("action.", "observation.state.")) for k in ns
        ):
            norm_stats_path = np_cand
            break

    return train_yaml_path, train_doc, robot_yaml_path, norm_stats_path, fallback_tok


def _maybe_stage_pi05_ckpt_dir(
    server_args: EvalServerArgs,
    ckpt_cfg: Dict[str, Any],
    ckpt_dir: Path,
    *,
    eval_normalization_mode: Optional[str] = None,
) -> Tuple[Dict[str, Any], Path, Optional[tempfile.TemporaryDirectory[str]]]:
    missing_config_json = not (ckpt_dir / "config.json").is_file()
    eff_norm_mode = (
        server_args.eval_normalization_mode if eval_normalization_mode is None else str(eval_normalization_mode)
    )
    stat_free_mode = eff_norm_mode in ("identity", "binary")
    strip_embedded_stats = False
    exclude: List[str] = []
    if server_args.dataset_statistics_path or stat_free_mode:
        if server_args.dataset_statistics_path:
            ext_stats = Path(server_args.dataset_statistics_path).expanduser()
            if not ext_stats.is_file():
                raise FileNotFoundError(f"Pi0.5 dataset statistics not found: {server_args.dataset_statistics_path}")
            ext_doc = json.loads(ext_stats.read_text(encoding="utf-8"))
            if not stat_free_mode and (not isinstance(ext_doc, dict) or not isinstance(ext_doc.get("action"), dict)):
                raise ValueError(
                    f"Pi0.5 dataset_statistics_path {ext_stats} must be a JSON object containing an 'action' "
                    "statistics mapping (LoongForge/LeRobot schema); convert OpenPI norm_stats.json files to "
                    "LoongForge statistics format first."
                )
        exclude = [name for name in _PI05_EMBEDDED_NORMALIZER_NAMES if (ckpt_dir / name).exists()]
        exclude.extend(p.name for p in ckpt_dir.glob("policy_*processor*.safetensors"))
        strip_embedded_stats = bool(exclude) or "normalization_mapping" in ckpt_cfg

    if not (missing_config_json or strip_embedded_stats):
        return ckpt_cfg, ckpt_dir, None

    staged_cfg = (
        {k: v for k, v in ckpt_cfg.items() if k != "normalization_mapping"}
        if strip_embedded_stats
        else dict(ckpt_cfg)
    )
    temp_dir = _create_symlinked_ckpt_dir(
        ckpt_dir,
        json_files={"config.json": staged_cfg},
        exclude_names=exclude,
    )
    return staged_cfg, Path(temp_dir.name), temp_dir


def _maybe_stage_lingbot_ckpt_dir(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    ckpt_cfg: Dict[str, Any],
    ckpt_dir: Path,
) -> Tuple[Path, Optional[tempfile.TemporaryDirectory[str]], Optional[str]]:
    has_overrides = any(
        bool(raw_model_dict.get(k)) for k in ("training_config_path", "robot_config_path", "norm_stats_path")
    ) or bool(server_args.dataset_statistics_path)
    disc_train_p, disc_train_doc, disc_robot_p, disc_norm_p, disc_tok = _scan_lingbot_post_train_sources(ckpt_dir)
    has_any_post_train = any(x is not None for x in (disc_train_p, disc_robot_p, disc_norm_p))
    has_complete_post_train = all(x is not None for x in (disc_train_p, disc_robot_p, disc_norm_p))
    if has_complete_post_train and not has_overrides:
        return ckpt_dir, None, disc_tok
    if not has_any_post_train and not has_overrides and _has_lingbot_visual_input_features(ckpt_cfg):
        return ckpt_dir, None, None

    raw_train_cfg = str(raw_model_dict.get("training_config_path") or "").strip()
    if raw_train_cfg:
        train_cfg_path = Path(raw_train_cfg).expanduser()
        if not train_cfg_path.is_file():
            raise FileNotFoundError(
                f"LingBot-VLA v2 training config not found at {train_cfg_path}; "
                "set model.training_config_path in the eval YAML config."
            )
        train_doc = yaml.safe_load(train_cfg_path.read_text(encoding="utf-8")) or {}
        model_sub = train_doc.get("model") if isinstance(train_doc.get("model"), dict) else {}
        fallback_tok = str(model_sub.get("tokenizer_path") or "").strip() or None
    elif disc_train_p is not None:
        train_cfg_path = disc_train_p
        train_doc = disc_train_doc or {}
        fallback_tok = disc_tok
    else:
        missing_cand = (
            ckpt_dir.parent.parent.parent / "lingbotvla_cli.yaml"
            if ckpt_dir.name == "hf_ckpt"
            else ckpt_dir / "lingbotvla_cli.yaml"
        )
        raise FileNotFoundError(
            f"LingBot-VLA v2 training config not found at {missing_cand}; "
            "set model.training_config_path in the eval YAML config."
        )

    data_cfg = train_doc.get("data") if isinstance(train_doc.get("data"), dict) else {}

    lingbot_root = _discover_lingbotvla_root()
    raw_robot_cfg = str(raw_model_dict.get("robot_config_path") or "").strip()
    robo_name = str(raw_model_dict.get("robo_name") or "robotwin").strip()
    if raw_robot_cfg:
        robot_cfg_path = Path(raw_robot_cfg).expanduser()
    elif disc_robot_p is not None:
        robot_cfg_path = disc_robot_p
    elif lingbot_root is not None:
        robot_cfg_path = lingbot_root / "configs" / "robot_configs" / f"{robo_name}.yaml"
    else:
        raise FileNotFoundError(
            "LingBot-VLA v2 robot config not found in checkpoint directory and 'lingbotvla' repo could not be "
            "discovered; set model.robot_config_path (or LINGBOTVLA_ROOT)."
        )
    if not robot_cfg_path.is_file():
        raise FileNotFoundError(f"LingBot-VLA v2 robot config not found: {robot_cfg_path}")

    raw_norm = (
        str(raw_model_dict.get("norm_stats_path") or "").strip()
        or str(server_args.dataset_statistics_path or "").strip()
        or str(data_cfg.get("norm_stats_file") or "").strip()
    )
    if raw_norm:
        norm_cand = Path(raw_norm).expanduser()
    elif disc_norm_p is not None:
        norm_cand = disc_norm_p
    else:
        robot_doc = yaml.safe_load(robot_cfg_path.read_text(encoding="utf-8")) or {}
        norm_rel = str(robot_doc.get("norm_stats") or "").strip() if isinstance(robot_doc, dict) else ""
        if not norm_rel:
            raise FileNotFoundError(
                f"LingBot-VLA v2 norm_stats.json not specified in {robot_cfg_path}; set model.norm_stats_path."
            )
        norm_cand = Path(norm_rel).expanduser()

    if not norm_cand.is_absolute() and not norm_cand.is_file():
        resolved_robot_cfg = robot_cfg_path.resolve()
        for base_dir in (
            lingbot_root,
            resolved_robot_cfg.parent,
            resolved_robot_cfg.parents[2] if len(resolved_robot_cfg.parents) > 2 else None,
        ):
            if base_dir is not None and (base_dir / norm_cand).is_file():
                norm_cand = base_dir / norm_cand
                break
    if not norm_cand.is_file():
        raise FileNotFoundError(f"LingBot-VLA v2 normalization statistics not found: {norm_cand}")

    temp_dir = _create_symlinked_ckpt_dir(
        ckpt_dir,
        extra_links={
            "lingbotvla_cli.yaml": train_cfg_path,
            "robot_config.yaml": robot_cfg_path,
            "norm_stats.json": norm_cand,
        },
        exclude_names=("training",),
    )
    return Path(temp_dir.name), temp_dir, fallback_tok


def _maybe_stage_xvla_ckpt_dir(
    ckpt_dir: Path,
    tokenizer_repo: Optional[str],
    ckpt_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Optional[tempfile.TemporaryDirectory[str]]]:
    missing_config_json = not (ckpt_dir / "config.json").is_file()
    extra_links: Dict[str, Path] = {}
    tok_dir = Path(tokenizer_repo).expanduser() if tokenizer_repo else None
    if tok_dir is not None and tok_dir.is_dir() and tok_dir.resolve() != ckpt_dir.resolve():
        for fname in ("preprocessor_config.json", "processor_config.json"):
            src = tok_dir / fname
            if src.is_file() and not (ckpt_dir / fname).exists():
                extra_links[fname] = src

    json_files: Dict[str, Any] = {}
    if missing_config_json:
        if ckpt_cfg is None:
            raise ValueError(f"Missing synthesized config.json payload for X-VLA checkpoint {ckpt_dir}")
        json_files["config.json"] = ckpt_cfg

    if not extra_links and not json_files:
        return ckpt_dir, None
    temp_dir = _create_symlinked_ckpt_dir(
        ckpt_dir,
        extra_links=extra_links or None,
        json_files=json_files or None,
    )
    return Path(temp_dir.name), temp_dir


def _maybe_stage_gr00t_ckpt_dir(
    server_args: EvalServerArgs,
    ckpt_dir: Path,
    embodiment_tag: Optional[str],
    ckpt_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Optional[tempfile.TemporaryDirectory[str]]]:
    tag = str(embodiment_tag or server_args.embodiment_tag or "libero_sim")
    missing_config_json = not (ckpt_dir / "config.json").is_file()
    proc_dir = (
        ckpt_dir
        if (ckpt_dir / "processor_config.json").is_file() or (ckpt_dir / "statistics.json").is_file()
        else (ckpt_dir / "processor" if (ckpt_dir / "processor").is_dir() else ckpt_dir)
    )
    ckpt_stats_file = proc_dir / "statistics.json"
    ckpt_proc_file = proc_dir / "processor_config.json"
    ckpt_emb_file = (
        proc_dir / "embodiment_id.json"
        if (proc_dir / "embodiment_id.json").is_file()
        else ckpt_dir / "embodiment_id.json"
    )

    ext_stats_path: Optional[Path] = None
    if server_args.dataset_statistics_path:
        ext_stats_path = Path(server_args.dataset_statistics_path).expanduser()
        if not ext_stats_path.is_file():
            raise FileNotFoundError(f"GR00T-N1.7 dataset statistics not found: {server_args.dataset_statistics_path}")

    existing_proc_doc: Dict[str, Any] = (
        json.loads(ckpt_proc_file.read_text(encoding="utf-8")) if ckpt_proc_file.is_file() else {}
    )
    existing_pk = dict(existing_proc_doc.get("processor_kwargs") or {})
    existing_mod_cfgs = dict(existing_pk.get("modality_configs") or {})
    existing_emb_ids: Dict[str, int] = (
        {str(k): int(v) for k, v in (json.loads(ckpt_emb_file.read_text(encoding="utf-8")) or {}).items()}
        if ckpt_emb_file.is_file()
        else {}
    )

    same_stats_file = (
        ext_stats_path is not None
        and ckpt_stats_file.is_file()
        and ext_stats_path.resolve() == ckpt_stats_file.resolve()
    )
    needs_stats_stage = (ext_stats_path is not None and not same_stats_file) or not ckpt_stats_file.is_file()
    if ckpt_stats_file.is_file() and not needs_stats_stage:
        raw_ckpt_stats = json.loads(ckpt_stats_file.read_text(encoding="utf-8")) or {}
        if tag not in raw_ckpt_stats:
            needs_stats_stage = True
    missing_crop_cfg = existing_pk.get("crop_fraction") is None and not existing_pk.get("image_crop_size")
    needs_alb_alias = (
        "use_albumentations" not in existing_pk and existing_pk.get("use_albumentations_transforms") is not None
    )
    needs_proc_stage = (
        not ckpt_proc_file.is_file() or tag not in existing_mod_cfgs or missing_crop_cfg or needs_alb_alias
    )
    needs_emb_stage = tag == "robodojo_arx_x5" and tag not in existing_emb_ids

    if not (missing_config_json or needs_stats_stage or needs_proc_stage or needs_emb_stage):
        return ckpt_dir, None

    stats_src = ext_stats_path if ext_stats_path is not None else ckpt_stats_file
    if not stats_src.is_file():
        raise FileNotFoundError(
            f"GR00T-N1.7 checkpoint at {ckpt_dir} has no statistics.json; "
            "set server.dataset_statistics_path in the eval YAML config."
        )
    raw_stats = json.loads(stats_src.read_text(encoding="utf-8")) or {}
    coerced_stats = _coerce_gr00t_n17_statistics(raw_stats, tag)

    if tag not in existing_mod_cfgs:
        if tag not in _GR00T_N17_MODALITY_CONFIGS:
            raise ValueError(
                f"Embodiment {tag!r} not found in {ckpt_proc_file} and is not one of LoongForge's "
                f"built-in GR00T-N1.7 embodiments ({sorted(_GR00T_N17_MODALITY_CONFIGS)})"
            )
        existing_mod_cfgs[tag] = deepcopy(_GR00T_N17_MODALITY_CONFIGS[tag])
        existing_pk.setdefault("use_relative_action", True)
    if missing_crop_cfg:
        existing_pk["crop_fraction"] = 0.95
    if needs_alb_alias:
        existing_pk["use_albumentations"] = bool(existing_pk["use_albumentations_transforms"])
    existing_pk["modality_configs"] = existing_mod_cfgs
    merged_emb_ids = {**_GR00T_N17_EMBODIMENT_IDS, **existing_emb_ids}

    json_files: Dict[str, Any] = {
        "statistics.json": coerced_stats,
        "processor_config.json": {**existing_proc_doc, "processor_kwargs": existing_pk},
        "embodiment_id.json": merged_emb_ids,
    }
    if missing_config_json:
        if ckpt_cfg is None:
            raise ValueError(f"Missing synthesized config.json payload for GR00T-N1.7 checkpoint {ckpt_dir}")
        json_files["config.json"] = ckpt_cfg

    temp_dir = _create_symlinked_ckpt_dir(ckpt_dir, json_files=json_files)
    return Path(temp_dir.name), temp_dir


def _resolve_tokenizer_repo(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
    fallback_tokenizer: Optional[str] = None,
) -> Optional[str]:
    cand = (
        raw_server_dict.get("tokenizer_repo")
        or raw_model_dict.get("tokenizer_repo")
        or server_args.tokenizer_path
        or raw_server_dict.get("processor_path")
    )
    if not cand:
        if server_args.model_type == "lingbot_vla_v2":
            cand = raw_model_dict.get("qwen3vl_path") or os.environ.get("QWEN3VL_PATH") or fallback_tokenizer
        elif server_args.model_type == "gr00tn1d7":
            cand = raw_model_dict.get("model_name") or raw_model_dict.get("base_model_path")
        elif server_args.model_type == "pi05":
            cand = os.environ.get("TOKENIZER_PATH")
    if not cand:
        return None
    return _resolve_checkpoint_arg(str(cand))


def _resolve_initial_xvla_domain_id(
    raw_model_dict: Dict[str, Any],
    raw_bench_dict: Dict[str, Any],
) -> Optional[int]:
    for source in (raw_model_dict, raw_bench_dict):
        raw_did = source.get("domain_id")
        if raw_did is not None and int(raw_did) >= 0:
            return int(raw_did)
    robot_type = str(raw_model_dict.get("robot_type") or "").strip()
    if robot_type:
        if robot_type in _XVLA_ROBOT_TYPE_DOMAIN_ID_MAP:
            return int(_XVLA_ROBOT_TYPE_DOMAIN_ID_MAP[robot_type])
        if robot_type.lower() in _XVLA_ROBOT_TYPE_LOWER_MAP:
            return int(_XVLA_ROBOT_TYPE_LOWER_MAP[robot_type.lower()])
        return int(DEFAULT_DOMAIN_ID_MAP.get(robot_type.lower(), 0))
    bench_name = str(raw_bench_dict.get("name", "")).lower()
    if bench_name.startswith("libero"):
        bench_name = "libero"
    if bench_name in DEFAULT_DOMAIN_ID_MAP:
        return int(DEFAULT_DOMAIN_ID_MAP[bench_name])
    return None


def _resolve_requested_horizon(
    model_type: str,
    raw_model_dict: Dict[str, Any],
    processor: Any,
    engine_horizon_steps: int,
) -> Optional[int]:
    if model_type == "xvla":
        if raw_model_dict.get("num_actions") is not None:
            return int(raw_model_dict["num_actions"])
        if raw_model_dict.get("action_horizon") is not None:
            return int(raw_model_dict["action_horizon"])
        return int(engine_horizon_steps)
    if model_type == "lingbot_vla_v2" and raw_model_dict.get("use_length") is not None:
        return int(raw_model_dict["use_length"])
    if getattr(processor, "default_action_horizon", None) is not None:
        return int(processor.default_action_horizon)
    if raw_model_dict.get("action_horizon") is not None:
        return int(raw_model_dict["action_horizon"])
    return None


def _resolve_chunk_execute_steps(server_args: EvalServerArgs) -> int:
    raw_steps = int(getattr(server_args, "chunk_execute_steps", 0) or 0)
    if server_args.model_type == "xvla":
        if raw_steps == 0:
            return 10
        if raw_steps < 0:
            return 0
        return raw_steps
    return max(0, raw_steps)


def _resolve_warmup_state_dim(
    processor: Any,
    engine: Any,
    raw_model_dict: Dict[str, Any],
    fast_obs_is_noise: bool,
    delta_action_dims: int = 0,
    model_type: str = "",
) -> int:
    if (
        model_type == "pi05"
        and not str(raw_model_dict.get("state_encoding") or "").strip()
        and int(delta_action_dims) == 0
    ):
        return 0
    dim = 0
    if raw_model_dict.get("state_dim") is not None:
        dim = int(raw_model_dict["state_dim"])
    elif not getattr(processor, "exclude_state", False):
        state_group_dims = getattr(processor, "state_group_dims", None)
        if isinstance(state_group_dims, dict) and state_group_dims:
            dim = sum(int(v) for v in state_group_dims.values())
        else:
            feat_tf = getattr(processor, "_feature_transform", None)
            if feat_tf is not None and getattr(feat_tf, "raw_state_dim", 0):
                dim = int(feat_tf.raw_state_dim)
            else:
                fast_shape = tuple(getattr(engine, "fast_obs_shape", ()) or ())
                if not fast_obs_is_noise and fast_shape:
                    dim = int(math.prod(fast_shape))
    return max(dim, int(delta_action_dims))


def _sync_processor_camera_count(processor: Any, num_cameras: int) -> None:
    cam_keys = getattr(processor, "camera_keys", None)
    if isinstance(cam_keys, (list, tuple)) and len(cam_keys) > num_cameras:
        processor.camera_keys = tuple(cam_keys[:num_cameras])
    if getattr(processor, "expected_num_cameras", None) is not None:
        processor.expected_num_cameras = num_cameras


def _resolve_duort_model_kwargs(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_server_dict: Dict[str, Any],
    processor: Any,
    *,
    raw_bench_dict: Optional[Dict[str, Any]] = None,
    ckpt_cfg: Optional[Dict[str, Any]] = None,
    fallback_tokenizer: Optional[str] = None,
) -> Dict[str, Any]:
    model_kwargs: Dict[str, Any] = dict(processor.model_init_kwargs())
    tokenizer_repo = _resolve_tokenizer_repo(
        server_args,
        raw_model_dict,
        raw_server_dict,
        fallback_tokenizer=fallback_tokenizer,
    )
    if tokenizer_repo is not None:
        model_kwargs["tokenizer_repo"] = tokenizer_repo
        if hasattr(processor, "tokenizer_repo"):
            processor.tokenizer_repo = tokenizer_repo

    if server_args.model_type == "pi05":
        if (
            raw_model_dict.get("action_horizon") is not None
            and raw_server_dict.get("engine_chunk_size") is None
            and raw_model_dict.get("engine_chunk_size") is None
        ):
            model_kwargs["chunk_size"] = int(raw_model_dict["action_horizon"])

        if raw_server_dict.get("prompt_len") is None and raw_model_dict.get("prompt_len") is None:
            ckpt_tok_max = int((ckpt_cfg or {}).get("tokenizer_max_length") or 0)
            model_kwargs["prompt_len"] = max(200, ckpt_tok_max)

        if raw_server_dict.get("num_cameras") is None and raw_model_dict.get("num_cameras") is None:
            inferred_cams = _infer_pi05_num_cameras(raw_model_dict, raw_bench_dict or {})
            if inferred_cams is not None:
                model_kwargs["num_cameras"] = inferred_cams
                _sync_processor_camera_count(processor, inferred_cams)

    for opt_key, target_key in (
        ("embodiment_id", "embodiment_id"),
        ("prompt_len", "prompt_len"),
        ("num_cameras", "num_cameras"),
        ("engine_chunk_size", "chunk_size"),
    ):
        opt_val = raw_server_dict.get(opt_key, raw_model_dict.get(opt_key))
        if opt_val is not None:
            model_kwargs[target_key] = int(opt_val)

    if "num_cameras" in model_kwargs:
        _sync_processor_camera_count(processor, int(model_kwargs["num_cameras"]))
    return model_kwargs


def build_duort_model_spec(
    server_args: EvalServerArgs,
    raw_model_dict: Dict[str, Any],
    raw_config: Optional[Dict[str, Any]] = None,
) -> PredictActionModelSpec:
    """Instantiate a ``DuoRTPredictActionModel`` and its ``PredictActionModelSpec``."""
    if server_args.random_init:
        raise ValueError("DuoRT eval backend requires pretrained checkpoint weights (server.random_init=false)")
    if not server_args.ckpt_path:
        raise ValueError("DuoRT eval backend requires server.ckpt_path in the eval YAML config")
    if server_args.model_type == "gr00tn1d6":
        raise ValueError(
            "DuoRT supports GR00T-N1.5 and GR00T-N1.7 (model.model_type='gr00tn1d7'), "
            "not Eagle3-based GR00T-N1.6"
        )
    if server_args.model_type not in _SUPPORTED_MODEL_TYPES:
        supported = ", ".join(sorted(_SUPPORTED_MODEL_TYPES))
        raise ValueError(
            f"Unsupported model.model_type={server_args.model_type!r} for model.backend='duort' "
            f"(supported: {supported})"
        )

    raw_cfg = raw_config or {}
    raw_server_dict = dict(raw_cfg.get("server") or {})
    raw_bench_dict = dict(raw_cfg.get("benchmark") or {})
    batching = dict(raw_server_dict.get("batching") or {})
    eval_normalization_mode = _resolve_eval_normalization_mode(server_args, raw_model_dict, raw_server_dict)

    pi05_prompt_format: Optional[str] = None
    pi05_image_normalize_mode: Optional[str] = None
    if server_args.model_type == "pi05":
        pi05_prompt_format, pi05_image_normalize_mode = _validate_pi05_eval_options(
            server_args,
            raw_model_dict,
            raw_server_dict,
        )
        _infer_pi05_num_cameras(raw_model_dict, raw_bench_dict)

    import torch
    from duort import Engine, ModelRegistry, resolve_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("DuoRT eval backend requires at least one NVIDIA CUDA GPU")

    raw_slow = raw_server_dict.get("slow_devices")
    raw_fast = raw_server_dict.get("fast_devices")
    default_dev = _parse_cuda_device_index(server_args.device)
    eff_slow = [int(d) for d in raw_slow] if raw_slow is not None else [default_dev]
    eff_fast = [int(d) for d in raw_fast] if raw_fast is not None else list(eff_slow)
    if not eff_slow or not eff_fast:
        raise ValueError("server.slow_devices and server.fast_devices must be non-empty")
    torch.cuda.set_device(eff_fast[0])

    raw_prec = (
        raw_server_dict.get("duort_precision")
        or raw_model_dict.get("duort_precision")
        or raw_server_dict.get("precision")
        or raw_model_dict.get("precision")
        or "auto"
    )
    precision = str(raw_prec).lower()
    if precision not in _VALID_PRECISIONS:
        raise ValueError(f"DuoRT precision must be one of {_VALID_PRECISIONS}, got {raw_prec!r}")
    if precision == "auto":
        min_cap = min(torch.cuda.get_device_capability(d) for d in eff_fast)
        precision = "fp8" if min_cap >= (8, 9) else "bf16"

    max_batch_size = int(batching.get("max_batch_size", 8) or 8)
    raw_streams = raw_server_dict.get("num_streams", raw_model_dict.get("num_streams"))
    num_streams = int(raw_streams) if raw_streams is not None else max(8, max_batch_size)
    if num_streams < 1:
        raise ValueError(f"num_streams must be >= 1, got {num_streams}")

    checkpoint = _resolve_checkpoint_arg(server_args.ckpt_path)
    ckpt_cand = Path(checkpoint).expanduser()
    synthesized = _resolve_local_ckpt_without_config(
        server_args,
        raw_model_dict,
        raw_server_dict,
        ckpt_cand,
    )
    if synthesized is not None:
        ckpt_cfg, ckpt_dir = synthesized
    else:
        ckpt_cfg, ckpt_dir = resolve_checkpoint(checkpoint)

    temp_ckpt_dir: Optional[tempfile.TemporaryDirectory[str]] = None
    fallback_tokenizer: Optional[str] = None
    engine: Any = None
    try:
        requested_embodiment_tag = _resolve_requested_embodiment_tag(server_args, raw_model_dict, raw_server_dict)
        embodiment_tag = _resolve_embodiment_tag(server_args, raw_model_dict, raw_server_dict, ckpt_dir)
        effective_ckpt_dir = ckpt_dir
        if server_args.model_type == "pi05":
            ckpt_cfg, effective_ckpt_dir, temp_ckpt_dir = _maybe_stage_pi05_ckpt_dir(
                server_args,
                ckpt_cfg,
                ckpt_dir,
                eval_normalization_mode=eval_normalization_mode,
            )
        elif server_args.model_type == "lingbot_vla_v2":
            effective_ckpt_dir, temp_ckpt_dir, fallback_tokenizer = _maybe_stage_lingbot_ckpt_dir(
                server_args,
                raw_model_dict,
                ckpt_cfg,
                ckpt_dir,
            )
        elif server_args.model_type == "xvla":
            xvla_tok = _resolve_tokenizer_repo(server_args, raw_model_dict, raw_server_dict)
            effective_ckpt_dir, temp_ckpt_dir = _maybe_stage_xvla_ckpt_dir(
                ckpt_dir,
                xvla_tok,
                ckpt_cfg=ckpt_cfg,
            )
        elif server_args.model_type == "gr00tn1d7":
            effective_ckpt_dir, temp_ckpt_dir = _maybe_stage_gr00t_ckpt_dir(
                server_args,
                ckpt_dir,
                embodiment_tag,
                ckpt_cfg=ckpt_cfg,
            )

        discrete_state = raw_server_dict.get("discrete_state", raw_model_dict.get("discrete_state"))
        processor = ModelRegistry.build_processor(
            effective_ckpt_dir,
            config=ckpt_cfg,
            discrete_state_override=bool(discrete_state) if discrete_state is not None else None,
            embodiment_tag=embodiment_tag,
        )

        proc_cfg = getattr(processor, "cfg", None)
        n_obs = getattr(proc_cfg, "n_obs_steps", None) or ckpt_cfg.get("n_obs_steps", 1) or 1
        if int(n_obs) > 1:
            raise ValueError(
                f"Checkpoint {checkpoint!r} uses n_obs_steps={n_obs}; DuoRT eval server supports "
                "single-observation-step policies."
            )

        initial_domain_id: Optional[int] = None
        if server_args.model_type == "xvla" or hasattr(processor, "set_domain_id"):
            initial_domain_id = _resolve_initial_xvla_domain_id(raw_model_dict, raw_bench_dict)
            if initial_domain_id is not None and hasattr(processor, "set_domain_id"):
                processor.set_domain_id(initial_domain_id)

        model_kwargs = _resolve_duort_model_kwargs(
            server_args,
            raw_model_dict,
            raw_server_dict,
            processor,
            raw_bench_dict=raw_bench_dict,
            ckpt_cfg=ckpt_cfg,
            fallback_tokenizer=fallback_tokenizer,
        )
        if (
            initial_domain_id is None
            and "embodiment_id" in model_kwargs
            and (server_args.model_type == "xvla" or hasattr(processor, "set_domain_id"))
        ):
            initial_domain_id = int(model_kwargs["embodiment_id"])
            if hasattr(processor, "set_domain_id"):
                processor.set_domain_id(initial_domain_id)

        logger.info(
            "Building DuoRT Engine for %s (model_type=%s, precision=%s, num_streams=%d, slow=%s, fast=%s)",
            checkpoint,
            server_args.model_type,
            precision,
            num_streams,
            eff_slow,
            eff_fast,
        )
        engine = Engine(
            str(effective_ckpt_dir),
            num_streams=num_streams,
            slow_devices=eff_slow,
            fast_devices=eff_fast,
            slow_rate_hz=float(raw_server_dict.get("slow_hz", 5.0)),
            fast_rate_hz=float(raw_server_dict.get("fast_hz", 20.0)),
            deadline_ms=float(raw_server_dict.get("deadline_ms", 35.0)),
            max_slice_ms=float("inf"),
            slow_batch_size=min(4, num_streams),
            fast_precision=precision,
            rtc_inpaint=False,
            model_kwargs=model_kwargs or None,
        )
        engine.start()

        requested_horizon = _resolve_requested_horizon(
            server_args.model_type,
            raw_model_dict,
            processor,
            int(engine.horizon_steps),
        )
        chunk_execute_steps = _resolve_chunk_execute_steps(server_args)
        delta_action_dims = int(raw_model_dict.get("delta_action_dims", 0) or 0)
        model = DuoRTPredictActionModel(
            engine=engine,
            processor=processor,
            raw_config=ckpt_cfg,
            action_horizon=requested_horizon,
            chunk_execute_steps=chunk_execute_steps,
            delta_action_dims=delta_action_dims,
            normalization_mode=eval_normalization_mode,
            pi05_prompt_format=pi05_prompt_format,
            pi05_image_normalize_mode=pi05_image_normalize_mode,
            initial_domain_id=initial_domain_id,
            cleanup_callback=temp_ckpt_dir.cleanup if temp_ckpt_dir is not None else None,
            torch_module=torch,
        )

        if raw_model_dict.get("real_action_dim") is not None:
            action_dim = int(raw_model_dict["real_action_dim"])
        elif raw_model_dict.get("action_dim") is not None:
            action_dim = int(raw_model_dict["action_dim"])
        elif getattr(processor, "out_action_dim", None) is not None:
            action_dim = int(processor.out_action_dim)
        else:
            action_dim = int(engine.action_dim)

        slow_shape = tuple(getattr(engine, "slow_obs_shape", ()) or ())
        num_camera_views = int(slow_shape[0]) if len(slow_shape) == 4 else 1
        fast_spec = getattr(engine, "_fast_spec", None)
        fast_obs_is_noise = bool(fast_spec is not None and getattr(fast_spec, "fast_obs_is_noise", False))
        state_dim = _resolve_warmup_state_dim(
            processor,
            engine,
            raw_model_dict,
            fast_obs_is_noise,
            delta_action_dims=delta_action_dims,
            model_type=server_args.model_type,
        )
        raw_noise_seed = raw_model_dict.get("noise_seed")

        metadata: Dict[str, Any] = {
            "framework": "duort",
            "model_type": server_args.model_type,
            "ckpt_path": checkpoint,
            "random_init": False,
            "loongforge_root": server_args.loongforge_root,
            "action_dim": action_dim,
            "action_horizon": model.action_horizon,
            "chunk_execute_steps": chunk_execute_steps if chunk_execute_steps > 0 else None,
            "dataset_statistics_path": server_args.dataset_statistics_path,
            "precision": precision,
            "num_streams": num_streams,
            "num_camera_views": num_camera_views,
            "state_dim": state_dim,
            "supports_batching": model.supports_batching,
            "noise_seed": None if raw_noise_seed is None else int(raw_noise_seed),
        }
        if requested_embodiment_tag is not None:
            metadata["embodiment_tag"] = requested_embodiment_tag
        elif embodiment_tag is not None:
            metadata["embodiment_tag"] = embodiment_tag
        if initial_domain_id is not None:
            metadata["domain_id"] = initial_domain_id
        return PredictActionModelSpec(model=model, metadata=metadata)
    except Exception:
        if engine is not None:
            stop_fn = getattr(engine, "stop", None)
            if callable(stop_fn):
                stop_fn()
        if temp_ckpt_dir is not None:
            temp_ckpt_dir.cleanup()
        raise


def main() -> None:
    """CLI entry point for ``loongforge.evaluation.embodied.servers.duort_server``."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to eval YAML or JSON config file")
    parser.add_argument(
        "--exit-when-idle-sec",
        type=float,
        default=0.0,
        help="Shut the server down after this many seconds with no client connected "
        "(0 keeps it running until killed). Overrides server.exit_when_idle_sec.",
    )
    cli = parser.parse_args()

    server_args, raw_model_dict = parse_eval_server_config(cli.config)
    with open(cli.config, "r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file) or {}
    batching = (raw_config.get("server") or {}).get("batching") or {}

    if server_args.loongforge_root:
        os.chdir(server_args.loongforge_root)
    if not server_args.ckpt_path:
        raise SystemExit("checkpoint must be set by server.ckpt_path in YAML for model.backend='duort'")

    logging.basicConfig(level=logging.INFO, force=True)
    model_spec = build_duort_model_spec(server_args, raw_model_dict, raw_config=raw_config)
    try:
        _release_loader_cached_memory()
        warmup_enabled = bool((raw_config.get("server") or {}).get("warmup", True))
        if warmup_enabled:
            _warmup_model(model_spec)
        else:
            logger.info("Skipping model warmup (server.warmup=false).")
        policy = GenericPredictActionPolicy(
            model=model_spec.model,
            metadata=model_spec.metadata,
            dataset_statistics_path=server_args.dataset_statistics_path,
            action_dim=model_spec.metadata.get("action_dim", 7),
            request_id_prefix=f"duort-{server_args.model_type}",
        )
        start_health_server(server_args.health_port, server_args.ckpt_path)
        PolicyServer(
            policy=policy,
            port=server_args.port,
            metadata=policy.metadata,
            batching=batching,
            exit_when_idle_sec=cli.exit_when_idle_sec or float(server_args.exit_when_idle_sec or 0.0),
            idle_exit=dict(server_args.idle_exit or {}),
        ).serve_forever()
    finally:
        close_fn = getattr(model_spec.model, "close", None)
        if callable(close_fn):
            close_fn()


if __name__ == "__main__":
    main()

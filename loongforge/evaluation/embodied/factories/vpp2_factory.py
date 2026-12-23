# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 inference factory for released LIBERO original2000 and RoboDojo EE16 100k."""

from __future__ import annotations

import logging
import os

from loongforge.evaluation.embodied.factories.registry import register_factory
from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs
from loongforge.evaluation.embodied.servers.loongforge_policy import PredictActionModelSpec
from loongforge.models.embodied.vpp2.modeling_vpp2_infer import (
    VPP2InferConfig,
    VPP2InferModel,
)


VPP2EvalConfig = VPP2InferConfig


@register_factory("vpp2")
class VPP2ModelFactory:
    """Released VPP2 checkpoints only; random init is rejected."""

    model_config_cls = VPP2InferConfig

    @classmethod
    def build(cls, model_cfg: VPP2InferConfig, server_args: EvalServerArgs) -> PredictActionModelSpec:
        """Build a wrapper that preloads stats so the generic server can warm up."""
        import torch

        if server_args.random_init:
            raise ValueError("VPP2 eval requires released checkpoints; random_init is unsupported")
        is_robodojo = model_cfg.protocol == "robodojo_ee16"
        expected_exec = 24 if is_robodojo else 10
        if server_args.chunk_execute_steps not in (0, expected_exec):
            raise ValueError(
                f"VPP2 {model_cfg.protocol} executes exactly {expected_exec} steps per 32-step chunk"
            )
        if server_args.device.startswith("cuda") and not torch.cuda.is_available():
            # Never fall back to CPU silently: 14B-model CPU inference would stall the run.
            raise RuntimeError(
                "VPP2 requested CUDA but torch.cuda.is_available() is false; "
                "check LD_LIBRARY_PATH/driver visibility instead of falling back to CPU"
            )
        device = torch.device(server_args.device)
        logging.getLogger(__name__).info(
            "VPP2 device: protocol=%s requested=%s resolved=%s cuda_available=%s visible=%s",
            model_cfg.protocol, server_args.device, device, torch.cuda.is_available(),
            os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
        stats_path = server_args.dataset_statistics_path or model_cfg.dataset_statistics_path
        if server_args.tokenizer_path:
            from pathlib import Path

            expected_tokenizer = model_cfg.tokenizer_model_id or (
                str(Path(model_cfg.model_id).expanduser() / "google" / "umt5-xxl")
                if model_cfg.model_id
                else ""
            )
            override = Path(server_args.tokenizer_path).expanduser().resolve()
            if expected_tokenizer:
                expected = Path(expected_tokenizer).expanduser().resolve()
                if override != expected:
                    raise ValueError(
                        f"VPP2 {model_cfg.protocol} forbids a server tokenizer override "
                        f"different from model.tokenizer_model_id: {override} != {expected}"
                    )
        model = VPP2InferModel.from_pretrained(
            model_cfg, checkpoint_path=server_args.ckpt_path,
            stats_path=stats_path, device=str(device),
            tokenizer_path=server_args.tokenizer_path or None,
        )
        return PredictActionModelSpec(model=model, metadata={
            "framework": "loongforge",
            "model_type": "vpp2",
            "ckpt_path": server_args.ckpt_path,
            "video_checkpoint_path": model_cfg.video_checkpoint_path,
            "dataset_statistics_path": stats_path,
            "tokenizer_path": server_args.tokenizer_path or model_cfg.tokenizer_model_id,
            "random_init": False,
            "loongforge_root": server_args.loongforge_root,
            "action_dim": 16 if is_robodojo else 7,
            "state_dim": 16 if is_robodojo else 8,
            "action_horizon": 32,
            "chunk_execute_steps": expected_exec,
            "num_camera_views": 3 if is_robodojo else 2,
            "supports_batching": False,
            "protocol": model_cfg.protocol,
            "num_inference_steps": 10,
            "sigma_shift": 1.0 if is_robodojo else 5.0,
            "num_video_frames": 17,
            "text_cfg_scale": 1.0,
            "seed": 1 if is_robodojo else 42,
            "video_seed": 1000004 if is_robodojo else 43,
            "rand_device": "cpu",
            "gripper_postprocessed": not is_robodojo,
            "strict_episode_step_cache": is_robodojo,
        })

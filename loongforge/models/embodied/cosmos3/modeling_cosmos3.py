# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Modified from Cosmos (NVIDIA cosmos-framework) under the OpenMDW-1.1 License.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3 architecture: MoT video generation SFT via rectified flow matching.

Supports two batch formats:
1. Cosmos3Batch (from cosmos3_dataset.py): raw videos, online VAE encode in forward
2. Legacy PackedBatch: pre-packed PackedSequence (for smoke tests)
"""

import json
import logging
import os
import pathlib as _pathlib_mod
import pickle
import re
import sys
import types
from typing import Dict

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint import FileSystemReader
from transformers import AutoTokenizer
from accelerate import init_on_device

from loongforge.models.embodied.cosmos3.cosmos3_vfm_network import (
    Cosmos3VFMNetwork,
    Cosmos3VFMNetworkConfig,
)
from loongforge.models.embodied.registry import register_model
from loongforge.models.embodied.cosmos3.modeling_configuration_cosmos3 import Cosmos3ModelConfig
from loongforge.models.embodied.cosmos3.flow_matching import compute_flow_matching_loss
from loongforge.models.embodied.cosmos3.fm_solvers_unipc import FlowUniPCMultistepScheduler
from loongforge.models.embodied.cosmos3.modeling_utils import has_noisy_tokens
from loongforge.models.embodied.cosmos3.rectified_flow import RectifiedFlow
from loongforge.models.embodied.cosmos3.sequence_packing import (
    pack_input_sequence, add_special_tokens,
)
from loongforge.models.embodied.cosmos3.data_and_condition import GenerationDataClean
from loongforge.models.embodied.cosmos3.unified_mot import Qwen3VLMoTConfig, Qwen3VLTextForCausalLM
from loongforge.models.embodied.cosmos3.wan2pt2_vae_4x16x16 import Wan2pt2VAEInterface
from loongforge.data.embodied.cosmos3.transforms.cosmos3_preprocessor import Cosmos3Batch
from loongforge.engines.torch.utils.runtime import resolve_dtype

logger = logging.getLogger(__name__)

# Diffusers-layout checkpoint (e.g. nvidia/Cosmos3-Nano-Policy-DROID): the MoT weights live
# under ``transformer/``; the key renames below map them onto ``Cosmos3VFMNetwork``
# (ported from cosmos_framework/inference/model.py ``_DIFFUSERS_KEY_MAPPING_RES``).
_HF_TRANSFORMER_INDEX = os.path.join("transformer", "diffusion_pytorch_model.safetensors.index.json")
_HF_KEY_MAPPING: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^action_proj_in\."), "action2llm."),
    (re.compile(r"^action_proj_out\."), "llm2action."),
    (re.compile(r"^proj_in\."), "vae2llm."),
    (re.compile(r"^proj_out\."), "llm2vae."),
    (re.compile(r"^time_embedder\.linear_1\."), "time_embedder.mlp.0."),
    (re.compile(r"^time_embedder\.linear_2\."), "time_embedder.mlp.2."),
    (re.compile(r"\.self_attn\.to_q\."), ".self_attn.q_proj."),
    (re.compile(r"\.self_attn\.to_k\."), ".self_attn.k_proj."),
    (re.compile(r"\.self_attn\.to_v\."), ".self_attn.v_proj."),
    (re.compile(r"\.self_attn\.to_out\."), ".self_attn.o_proj."),
    (re.compile(r"\.self_attn\.norm_q\."), ".self_attn.q_norm."),
    (re.compile(r"\.self_attn\.norm_k\."), ".self_attn.k_norm."),
    (re.compile(r"\.self_attn\.add_q_proj\."), ".self_attn.q_proj_moe_gen."),
    (re.compile(r"\.self_attn\.add_k_proj\."), ".self_attn.k_proj_moe_gen."),
    (re.compile(r"\.self_attn\.add_v_proj\."), ".self_attn.v_proj_moe_gen."),
    (re.compile(r"\.self_attn\.to_add_out\."), ".self_attn.o_proj_moe_gen."),
    (re.compile(r"\.self_attn\.norm_added_q\."), ".self_attn.q_norm_moe_gen."),
    (re.compile(r"\.self_attn\.norm_added_k\."), ".self_attn.k_norm_moe_gen."),
    (re.compile(r"^lm_head\."), "language_model.lm_head."),
    (re.compile(r"^(embed_tokens\.|layers\.|norm(?:_moe_gen)?\.)"), r"language_model.model.\1"),
)
# Buffers recomputed at init rather than stored in the checkpoint.
_HF_NON_PERSISTENT_SUFFIXES = ("rotary_emb.inv_freq",)


def _hf_to_net_key(name: str) -> str:
    """Rename a diffusers ``transformer/`` key to its ``Cosmos3VFMNetwork`` key."""
    for pattern, replacement in _HF_KEY_MAPPING:
        name = pattern.sub(replacement, name)
    return name


@register_model("cosmos3")
class Cosmos3(nn.Module):
    """Cosmos3: MoT (Mixture of Transformers) video generation model.

    Supports online VAE encoding: receives raw videos, encodes to latents,
    then runs noise injection + packing + MoT forward + flow matching loss.
    """

    @classmethod
    def from_pretrained(cls, cfg) -> "Cosmos3":
        """Build the model from ``cfg`` alone.

        """
        return cls(cfg)

    @staticmethod
    def fp8_unsupported_reason(backend: str = "te") -> str | None:
        """Primary FP8 storage still needs real weights before wrapping.

        Online TE and TorchAO only replace the Linear shell. Those parameters
        stay on meta until ``materialize()`` and the DCP load run after FSDP.
        """
        return None

    supports_fsdp_fp8_weight = True

        # Convert the MoT generation-MLP GEMMs while keeping the rest in bf16.
    # ``net.language_model.model.layers.*.mlp_moe_gen`` selects the
    # generation-pathway MoE FFN (``gate_proj`` / ``up_proj`` / ``down_proj``)
    # of every decoder block — the trainable ``_moe_gen`` compute. The frozen
    # understanding pathway (attention and dense MLP), the generation
    # adapters, and the ``lm_head`` stay out of FP8, matching the online-FP8
    # recipe used for Cosmos3.
    fp8_module_patterns = ["net.language_model.model.layers.*.mlp_moe_gen"]

    def __init__(self, config: Cosmos3ModelConfig):
        """__init__."""
        super().__init__()
        self.cfg = config
        # Inference state, built lazily on the first predict_action call.
        self._seed_rng = None
        self._policy_transform = None
        # Build language model (MoT-wrapped Qwen3-VL)
        qwen3_vl_path = config.qwen3_vl_path
        with open(os.path.join(qwen3_vl_path, "config.json")) as f:
            hf_cfg = json.load(f)
        text_cfg_dict = hf_cfg.get("text_config", hf_cfg)
        mot_config = Qwen3VLMoTConfig({"text_config": text_cfg_dict},
            qk_norm_for_text=config.qk_norm_for_text,
            qk_norm_for_diffusion=config.qk_norm_for_diffusion,
        )
        # Meta-init: allocate all params on "meta" device (no storage, ~ms).
        # Materialization happens post-FSDP wrap via self.materialize(); weights
        # are then loaded by self.load_pretrained() into the sharded DTensors.
        # buffers (include_buffers=False) stay on CPU so register_buffer values
        # like dim_spatial_range remain materialized for shape-only use during init.
        with init_on_device("meta", include_buffers=False):
            language_model = Qwen3VLTextForCausalLM(mot_config)

        # Build VFM network config
        latent_channel_size = config.latent_channel_size
        latent_patch_size = config.latent_patch_size
        self.latent_patch_size = latent_patch_size
        self.latent_channel_size = latent_channel_size
        self.position_embedding_type = config.position_embedding_type
        self.enable_fps_modulation = config.enable_fps_modulation
        self.base_fps = config.base_fps
        self.unified_3d_mrope_reset_spatial_ids = config.unified_3d_mrope_reset_spatial_ids
        self.unified_3d_mrope_temporal_modality_margin = config.unified_3d_mrope_temporal_modality_margin

        vfm_config = Cosmos3VFMNetworkConfig(
            vision_gen=config.vision_gen,
            action_gen=config.action_gen,
            sound_gen=config.sound_gen,
            vlm_config=mot_config.text_config,
            latent_patch_size=latent_patch_size,
            latent_channel_size=latent_channel_size,
            latent_downsample_factor=config.latent_downsample_factor,
            position_embedding_type=self.position_embedding_type,
            max_latent_h=config.max_latent_h,
            max_latent_w=config.max_latent_w,
            max_latent_t=config.max_latent_t,
            joint_attn_implementation=config.joint_attn_implementation,
            action_dim=config.max_action_dim,
            num_embodiment_domains=config.num_embodiment_domains,
            temporal_compression_factor_vision=config.vae_temporal_compression,
            enable_fps_modulation=self.enable_fps_modulation,
            base_fps=self.base_fps,
        )
        with init_on_device("meta", include_buffers=False):
            self.net = Cosmos3VFMNetwork(language_model, vfm_config)

        if config.compile_model:
            _layers = self.net.language_model.model.layers
            for _layer in _layers:
                _layer.compile(fullgraph=False, dynamic=config.compile_dynamic)
            logger.info("[compile] in-place torch.compile on %d MoTDecoderLayer blocks (fullgraph=True, dynamic=%s)",
                        len(_layers), config.compile_dynamic)

        # Rectified flow scheduler
        self.rectified_flow = RectifiedFlow(
            velocity_field=None,
            train_time_distribution=config.train_time_distribution,
            train_time_weight_method=config.train_time_weight_method,
            shift=config.shift,
        )
        # Store raw shift so analytic formula can pick it up at training time.
        self.shift = float(config.shift)

        self.action_loss_weight = config.action_loss_weight
        self.loss_scale = config.loss_scale

        # VAE encoder (loaded lazily on first forward to avoid init-time weight loading)
        self._vae_encoder = None
        self._vae_path = config.vae_path
        self.encode_exact_durations = config.encode_exact_durations
        self._compile_vae_encode = bool(config.compile_model)
        self._compile_dynamic = config.compile_dynamic

        # Special tokens (initialized lazily)
        self._special_tokens = None
        self._tokenizer_path = qwen3_vl_path

        ## Training config
        self.train_modules = config.train_modules
        if torch.are_deterministic_algorithms_enabled():
            self.keys_to_skip_loading = []
            logger.info("clean config `keys_to_skip_loading` on deterministic mode")
        else:
            self.keys_to_skip_loading = config.keys_to_skip_loading

    def _get_vae_encoder(self):
        """Lazy-load VAE encoder on first use. Loads on the model's CUDA device
        (matches cosmos's tokenizer_vision_gen GPU placement) so encoding does
        not become a CPU-bound bottleneck. Frozen + no_grad keeps peak activation
        memory small relative to 80GB headroom.
        """
        if self._vae_encoder is None:
            self._vae_encoder = Wan2pt2VAEInterface(
                vae_path=self._vae_path,
                encode_exact_durations=self.encode_exact_durations
            )
            if self._compile_vae_encode:
                self._vae_encoder.encode = torch.compile(
                    self._vae_encoder.encode, dynamic=self._compile_dynamic
                )
        return self._vae_encoder

    def freeze_modules(self):
        """Freeze understanding pathway parameters (text/non-gen weights)."""
        for name, param in self.net.named_parameters():
            if not any(k in name for k in self.train_modules):
                param.requires_grad = False

    def _get_special_tokens(self):
        """Lazy-init special tokens dict."""
        if self._special_tokens is None:
            tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_path, trust_remote_code=True)
            tokenizer, new_tokens = add_special_tokens(tokenizer)
            self._special_tokens = new_tokens
            self._special_tokens["eos_token_id"] = tokenizer.eos_token_id
        return self._special_tokens

    @property
    def backbone(self) -> nn.Module:
        """Return the underlying language-model backbone."""
        return self.net.language_model

    def materialize(self, device, dtype):
        """Allocate empty CUDA tensors for meta params (post-FSDP shard) then run
        each submodule's init_weights to populate them. Mirrors cosmos's
        ``hf_model._apply(empty_like, ...) + tie_embeddings``.
        """
        self.net.to(resolve_dtype(dtype))
        self.net.to_empty(device=device)
        self.net.init_weights(buffer_device=device)
        logger.info("Cosmos3 materialized on %s", device)

    def load_pretrained(self, path: str, device=None):
        """Load pretrained weights from DCP or a diffusers-layout HF checkpoint."""
        if os.path.exists(os.path.join(path, _HF_TRANSFORMER_INDEX)):
            self._load_hf_transformer(path)
            return

        # Resolve model subdir
        model_dir = os.path.join(path, "model")
        metadata_path = os.path.join(model_dir, ".metadata")

        if os.path.exists(metadata_path):
            self._load_dcp(model_dir)
            return

        # Framework single-file format (safetensors, incl. packed FP8 weights).
        resolved = None
        for candidate in (
            os.path.join(path, "model.safetensors"),
            os.path.join(model_dir, "model.safetensors"),
        ):
            if os.path.isfile(candidate):
                resolved = candidate
                break
        if resolved is None:
            raise FileNotFoundError(
                f"Cosmos3 checkpoint not found: expected {metadata_path} or a "
                f"single-file model.safetensors under {path}"
            )

        from loongforge.engines.torch.distributed.fp8_checkpoint import read_checkpoint_state
        from loongforge.engines.torch.distributed.checkpoint import load_verified_state_dict

        state_dict, packed_names = read_checkpoint_state(resolved)
        if packed_names:
            # Packed training checkpoints include the trained action head.
            load_verified_state_dict(
                self, state_dict, strict=True, packed_targets=packed_names
            )
            logger.info("Cosmos3 packed checkpoint loaded from %s", resolved)
            return
        skip = self.keys_to_skip_loading or ()
        filtered = {
            k: v for k, v in state_dict.items()
            if not (skip and any(s in k for s in skip))
        }
        result = load_verified_state_dict(self, filtered, strict=False)
        if result.missing_keys:
            logger.warning(
                "Cosmos3 single-file load: %d missing keys (first 5: %s)",
                len(result.missing_keys), result.missing_keys[:5],
            )
        if result.unexpected_keys:
            logger.warning(
                "Cosmos3 single-file load: %d unexpected keys (first 5: %s)",
                len(result.unexpected_keys), result.unexpected_keys[:5],
            )
        logger.info("Cosmos3 single-file checkpoint loaded from %s", resolved)

    def _load_dcp(self, model_dir: str):
        """Load the original NVIDIA DCP checkpoint (``.metadata`` + shards)."""
        if 'pathlib._local' not in sys.modules:
            _local = types.ModuleType('pathlib._local')
            _local.PosixPath = _pathlib_mod.PosixPath
            sys.modules['pathlib._local'] = _local

        logger.info(f"Loading Cosmos3 DCP checkpoint from: {model_dir}")

        # Checkpoint keys have 'net.' prefix — load into full model state_dict
        # Only include keys that exist in checkpoint to avoid strict key errors
        metadata_path = os.path.join(model_dir, ".metadata")
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
        ckpt_keys = set(metadata.state_dict_metadata.keys())

        full_sd = self.state_dict()
        state_dict = {k: v for k, v in full_sd.items() if k in ckpt_keys}

        # Skip the action-head weights on checkpoint load
        _before = len(state_dict)
        state_dict = {k: v for k, v in state_dict.items() if not any(s in k for s in self.keys_to_skip_loading)}
        logger.info(f"DCP: skipping {_before - len(state_dict)} action-head keys on load (kept fresh init)")

        storage_reader = FileSystemReader(model_dir)
        dcp.load(state_dict, storage_reader=storage_reader)
        missing, unexpected = self.load_state_dict(state_dict, strict=False)

        if missing:
            logger.warning(f"DCP: {len(missing)} missing keys (first 5: {missing[:5]})")
        if unexpected:
            logger.warning(f"DCP: {len(unexpected)} unexpected keys (first 5: {unexpected[:5]})")
        logger.info("Cosmos3 DCP checkpoint loaded successfully")

    @torch.no_grad()
    def _load_hf_transformer(self, path: str) -> None:
        """Copy ``transformer/*.safetensors`` into the materialized ``self.net``.

        Every checkpoint tensor must land on a network tensor of the same shape, and every
        network tensor except recomputed buffers must be covered; anything else is an error.
        """
        from safetensors import safe_open

        with open(os.path.join(path, _HF_TRANSFORMER_INDEX)) as f:
            weight_map: Dict[str, str] = json.load(f)["weight_map"]
        targets = dict(self.net.state_dict(keep_vars=True))
        files: Dict[str, list] = {}
        for key, rel in weight_map.items():
            files.setdefault(rel, []).append(key)

        loaded = set()
        for rel, keys in sorted(files.items()):
            with safe_open(os.path.join(path, "transformer", rel), framework="pt", device="cpu") as reader:
                for key in keys:
                    net_key = _hf_to_net_key(key)
                    if net_key not in targets:
                        raise KeyError(f"checkpoint key {key!r} -> {net_key!r} has no target in Cosmos3VFMNetwork")
                    target = targets[net_key]
                    tensor = reader.get_tensor(key)
                    if tuple(tensor.shape) != tuple(target.shape):
                        raise ValueError(
                            f"shape mismatch for {net_key!r}: checkpoint {tuple(tensor.shape)} vs "
                            f"network {tuple(target.shape)}"
                        )
                    target.data.copy_(tensor.to(dtype=target.dtype))
                    loaded.add(net_key)

        missing = sorted(
            k for k in targets if k not in loaded and not k.endswith(_HF_NON_PERSISTENT_SUFFIXES)
        )
        if missing:
            raise KeyError(f"{len(missing)} network tensors not in checkpoint (first 5: {missing[:5]})")
        logger.info("Cosmos3 HF checkpoint loaded: %d tensors from %s", len(loaded), path)

    def encode(self, images, instructions, **kwargs):
        """Not implemented; call ``forward`` directly during training."""
        raise NotImplementedError("Use forward() directly.")

    def forward(self, batch: Cosmos3Batch, iteration=None, **kwargs) -> Dict[str, torch.Tensor]:
        """Training forward: online VAE encode → noise → pack → MoT → loss.

        Accepts Cosmos3Batch (raw videos) from cosmos3_dataset.py.
        """
        if batch.actions is not None:
            return self._forward_raw_video_with_action(batch, iteration=iteration)
        else:
            raise NotImplementedError

    def _remove_padding_from_latent(
            self, x0_tokens_vision: list[torch.Tensor], frame_size: list[torch.Tensor], spatial_factor=16
        ) -> list[torch.Tensor]:
        """
        Remove reflection padding from encoded latent vision tokens.
        """
        batch_size = len(x0_tokens_vision)
        cropped_latents = []
        for i in range(batch_size):
            fs = frame_size[i]
            if fs.dim() == 2:
                fs = fs[0]
            orig_h = int(fs[2].item())
            orig_w = int(fs[3].item())
            if orig_h // spatial_factor == 0 or orig_w // spatial_factor == 0:
                logger.warning(
                    f"Zero-sized latent found: orig_h: {orig_h}, orig_w: {orig_w}, spatial_factor: {spatial_factor}"
                )
            orig_h_latent = max(orig_h // spatial_factor, 1)
            orig_w_latent = max(orig_w // spatial_factor, 1)
    
            cropped_latent = x0_tokens_vision[i][:, :, :, :orig_h_latent, :orig_w_latent].contiguous()
            cropped_latents.append(cropped_latent)
        return cropped_latents
    
    
    def _forward_raw_video_with_action(self, batch, iteration=None) -> Dict[str, torch.Tensor]:
        """Action-policy training pipeline (vision + action joint flow matching).

        Mirrors :meth:`_forward_raw_video` but additionally:
        1. injects per-frame Gaussian noise into the action tokens (skipping
           conditioning frames via the SequencePlan condition_mask),
        2. forwards both noised action and noised vision tokens through the
           MoT,
        3. aggregates a vision + action flow-matching loss with
           ``raw_action_dim`` masking on the padded action channels.
        """
        device = next(self.net.parameters()).device
        dtype = next(self.net.parameters()).dtype
        special_tokens = self._get_special_tokens()

        B = len(batch.videos)
        action_loss_weight = float(self.action_loss_weight)
        loss_scale = float(self.loss_scale)

        # 1. VAE encode each video on the model device (GPU).
        vae = self._get_vae_encoder()

        def _vae(video):
            v = video.to(device, dtype).div_(127.5).sub_(1.0).unsqueeze(0)
            v = vae.encode(v)
            return v.contiguous().float()
        latents = [_vae(video) for video in batch.videos]
        if hasattr(batch, 'image_sizes'):
            latents = self._remove_padding_from_latent(latents, batch.image_sizes)
        latents = [latent[0] for latent in latents]
        
        # 2. Sample timesteps + sigmas — analytic cosmos shift, iteration-seeded.
        t = self.rectified_flow.sample_train_time(B, iteration=iteration)
        timesteps, sigmas = self.rectified_flow.get_timesteps_sigmas_from_shift(
            t, shift=self.shift, max_timestep=self.rectified_flow.noise_scheduler.config.num_train_timesteps,
            tensor_kwargs={"device": "cuda", "dtype": torch.float32},
        )

        # 3. Vision noise injection + velocity targets.
        # Build per-frame condition masks (matches cosmos noisy_mask_vision behavior).
        # cosmos: sigmas_vision[i] = sigmas[i] * (1 - cond_mask), so conditioning frames stay clean.
        condition_masks_vision = []
        for plan, lat in zip(batch.sequence_plans, latents):
            T_lat = lat.shape[1]  # [C, T, H, W]
            cm = torch.zeros(T_lat, 1, 1, device=device, dtype=torch.float32)
            for fi in plan.condition_frame_indexes_vision:
                if 0 <= fi < T_lat:
                    cm[fi] = 1.0
            condition_masks_vision.append(cm)

        # Seeded noise generator (matches cosmos omni_mot_model.py).
        # Offset +32768 distinguishes noise seed from sigma seed in sample_train_time.
        _noise_gen = None
        if iteration is not None and torch.are_deterministic_algorithms_enabled():
            _rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            _noise_gen = torch.Generator(device=device)
            _noise_gen.manual_seed(int(iteration) * 65536 + _rank + 32768)

        noised_latents: list[torch.Tensor] = []
        vt_targets_vision: list[torch.Tensor] = []

        for i, latent in enumerate(latents):
            # Compute interpolation in fp32 then cast to model dtype (matches cosmos behavior).
            latent_fp32 = latent.float()
            noise = torch.randn(latent.shape, device=latent.device, dtype=torch.float32, generator=_noise_gen)
            noisy_mask_v = 1.0 - condition_masks_vision[i]  # [T, 1, 1] fp32
            sigma_i = sigmas[i].to(device=device, dtype=torch.float32).view(-1, 1, 1)  # [1,1,1] in base mode
            sigma_i = sigma_i * noisy_mask_v  # [T, 1, 1] — broadcasts across [C, T, H, W]
            x_t = sigma_i * noise + (1.0 - sigma_i) * latent_fp32  # fp32
            noised_latents.append(x_t.to(dtype=dtype).unsqueeze(0))
            vt_targets_vision.append((noise - latent_fp32).unsqueeze(0))  # fp32, no masking — matches cosmos

        # 4. Action noise injection. Conditioning frames are kept clean by zeroing
        #    sigma along their condition_mask entries (matches cosmos's
        #    sigmas_action = sigma * (1 - condition_mask)). The padded channels
        #    beyond raw_action_dim are zeroed out to keep loss masking correct.
        actions_clean: list[torch.Tensor] = [a.to(device, dtype) for a in batch.actions]
        raw_action_dims: list[torch.Tensor] = [d.to(device) for d in batch.raw_action_dims]
        action_domain_ids: list[torch.Tensor] = [d.to(device) for d in batch.action_domain_ids]

        # condition_mask shape per cosmos: [T, 1] with 1 = clean, 0 = noisy.
        condition_masks_action = []
        for plan, act in zip(batch.sequence_plans, actions_clean):
            T = act.shape[0]
            cm = torch.zeros(T, 1, device=device, dtype=torch.float32)
            for fi in plan.condition_frame_indexes_action:
                if 0 <= fi < T:
                    cm[fi] = 1.0
            condition_masks_action.append(cm)

        noised_actions: list[torch.Tensor] = []
        vt_targets_action: list[torch.Tensor] = []
        for i, act in enumerate(actions_clean):
            T, D = act.shape
            eps = torch.randn(T, D, device=device, dtype=torch.float32, generator=_noise_gen)
            sigma_i = sigmas[i].to(device=device, dtype=torch.float32)
            sigma_i = sigma_i.view(1, 1).expand(T, 1) * (1.0 - condition_masks_action[i])  # [T, 1]
            xt = (sigma_i * eps + (1.0 - sigma_i) * act).float()                                     # [T, D]
            vt = eps - act
            raw_dim = int(raw_action_dims[i].item())
            if raw_dim < D:
                xt[:, raw_dim:] = 0.0
                # NOTE: cosmos does NOT zero vt tail dims; only xt is zeroed.
            noised_actions.append(xt.to(dtype=dtype))
            vt_targets_action.append(vt)  # [T, D] — matches cosmos reference

        # 5. Build GenerationDataClean with both vision and action.
        is_image = all(lat.shape[2] == 1 for lat in noised_latents)
        fps_vision = torch.tensor(batch.fps_values, dtype=torch.float32)
        fps_action = torch.tensor(batch.fps_values, dtype=torch.float32)

        gen_data_clean = GenerationDataClean(
            batch_size=B,
            is_image_batch=is_image,
            x0_tokens_vision=noised_latents,
            fps_vision=fps_vision,
            x0_tokens_action=noised_actions,
            fps_action=fps_action,
            action_domain_id=action_domain_ids,
            raw_action_dim=raw_action_dims,
        )

        input_timesteps = timesteps.unsqueeze(1)  # [B, 1]
        packed_seq = pack_input_sequence(
            sequence_plans=batch.sequence_plans,
            input_text_indexes=batch.text_token_ids,
            gen_data_clean=gen_data_clean,
            input_timesteps=input_timesteps.cpu(),
            special_tokens=special_tokens,
            latent_patch_size=self.latent_patch_size,
            position_embedding_type=self.position_embedding_type,
            unified_3d_mrope_reset_spatial_ids=self.unified_3d_mrope_reset_spatial_ids,
            unified_3d_mrope_temporal_modality_margin=self.unified_3d_mrope_temporal_modality_margin,
            enable_fps_modulation=self.enable_fps_modulation,
            base_fps=self.base_fps,
        )

        # 6. Forward through MoT.
        packed_seq.to_cuda()
        output_dict = self.net(packed_seq, fps_vision=fps_vision.to(device), fps_action=fps_action.to(device))

        # 7. Vision + action flow-matching losses.
        vision = packed_seq.vision
        action = packed_seq.action
        ts_dev = input_timesteps.to(device)
        loss = torch.tensor(0.0, device=device, dtype=torch.float32, requires_grad=True)

        if has_noisy_tokens(vision) and vt_targets_vision:
            loss_vision, _ = compute_flow_matching_loss(
                pred=output_dict["preds_vision"],
                target=vt_targets_vision,
                condition_mask=vision.condition_mask,
                timesteps=ts_dev,
                has_valid_tokens=True,
                rectified_flow=self.rectified_flow,
                tensor_kwargs_fp32={"device": device, "dtype": torch.float32},
            )
            loss = loss + loss_scale * loss_vision
        else:
            loss_vision = None

        if action is not None and has_noisy_tokens(action):
            loss_action, _ = compute_flow_matching_loss(
                pred=output_dict["preds_action"],
                target=vt_targets_action,
                condition_mask=action.condition_mask,
                timesteps=ts_dev,
                has_valid_tokens=True,
                rectified_flow=self.rectified_flow,
                tensor_kwargs_fp32={"device": device, "dtype": torch.float32},
                raw_action_dim=raw_action_dims,
            )
            loss = loss + action_loss_weight * loss_action
        else:
            # Keep action heads in the backward graph so FSDP/DDP sync stays consistent.
            dummy = 0.0 * sum(p.sum() for p in output_dict.get("preds_action", []))
            loss = loss + dummy
            loss_action = None

        return loss, {"vision_loss": loss_vision, "action_loss": loss_action, "total_loss": loss}


    @torch.no_grad()
    def predict_action(self, images, instructions, state=None, **kwargs) -> np.ndarray:
        """Return ``[action_horizon, action_dim]`` RoboLab joint actions for one observation.

        Mirrors the official RoboLab policy path (``action_policy_server_robolab`` +
        ``OmniMoTModel.generate_samples_from_batch`` on one GPU): the observation becomes a
        ``wam`` sample whose frame 0 and state row are clean, both streams are denoised with
        CFG + flow UniPC, and the state/history rows are trimmed from the output.

        Args:
            images: Batch-of-1 view list; the single view is the 3-view mosaic
                (``payload_builders/cosmos3.py``).
            instructions: Batch-of-1 task strings.
            state: DROID 8D state (7 arm joints + gripper, 0 = open).
        """
        cfg = self.cfg
        if state is None:
            raise ValueError("cosmos3 predict_action needs the DROID 8D state")
        view = images[0][0] if isinstance(images[0], (list, tuple)) else images[0]
        sample = self._build_policy_sample(np.asarray(view), str(instructions[0]), state)
        action = self._generate_action(sample, self._next_seed())  # [T, max_action_dim]

        action = action[:, : cfg.action_dim][cfg.history_length :].cpu().numpy()
        # The model works in "1 = open" gripper space; flip back and binarize for the
        # BinaryJointPositionZeroToOneAction controller (0 = open, 1 = close).
        action[:, -1] = 1.0 - action[:, -1]
        action[:, -1] = (action[:, -1] > cfg.gripper_threshold).astype(np.float32)
        return action

    def _next_seed(self) -> int:
        """Per-request noise seed, same policy as the official server."""
        if self.cfg.deterministic_seed:
            return int(self.cfg.seed)
        if self._seed_rng is None:
            self._seed_rng = np.random.default_rng(self.cfg.seed)
        return int(self._seed_rng.integers(0, 2**31))

    def _build_policy_sample(self, image: np.ndarray, instruction: str, state) -> Dict:
        """Observation -> transformed ``wam`` sample (official ``RobolabPolicyService._build_sample``)."""
        cfg = self.cfg
        if not cfg.use_state or cfg.history_length != 1:
            raise NotImplementedError("cosmos3 inference supports use_state=True, history_length=1 only")
        if self._policy_transform is None:
            from loongforge.data.embodied.cosmos3.droid_lerobot_dataset import (
                _CONCAT_VIEW_DESCRIPTION,
                _domain_id_from_name,
            )
            from loongforge.data.embodied.cosmos3.transforms.cosmos3_action_transform import (
                Cosmos3ActionTransform,
            )

            self._policy_transform = Cosmos3ActionTransform(
                tokenizer_path=self._tokenizer_path,
                max_action_dim=cfg.max_action_dim,
                resolution=cfg.resolution,
                action_chunk_length=cfg.action_horizon,
                temporal_compression=cfg.vae_temporal_compression,
                cfg_dropout_rate=0.0,
            )
            self._view_description = _CONCAT_VIEW_DESCRIPTION
            self._domain_id = _domain_id_from_name(cfg.domain_name)

        image = np.ascontiguousarray(image.astype(np.uint8))
        frame = torch.from_numpy(image).permute(2, 0, 1)  # [3,H,W]
        if tuple(frame.shape[1:]) != (cfg.image_height, cfg.image_width):
            frame = F.interpolate(
                frame.unsqueeze(0).float(), size=(cfg.image_height, cfg.image_width),
                mode="bilinear", align_corners=False,
            ).squeeze(0).to(torch.uint8)
        num_frames = cfg.action_horizon + 1
        video = torch.zeros((3, num_frames, cfg.image_height, cfg.image_width), dtype=torch.uint8)
        video[:, 0] = frame

        flat = np.asarray(state, dtype=np.float32).reshape(-1)
        if flat.size != cfg.state_dim:
            raise ValueError(f"cosmos3 expects a {cfg.state_dim}D DROID state, got {flat.size}D")
        action = torch.zeros((num_frames, cfg.action_dim), dtype=torch.float32)
        # Row 0 is the clean current state; the gripper is fed in "1 = open" space.
        action[0] = torch.from_numpy(np.concatenate([flat[:-1], 1.0 - flat[-1:]]))

        return self._policy_transform.apply({
            "video": video,
            "action": action,
            "ai_caption": instruction,
            "viewpoint": "concat_view",
            "additional_view_description": self._view_description,
            "conditioning_fps": torch.tensor(cfg.conditioning_fps),
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "mode": "wam",
        })

    def _encode_condition_latent(self, video: torch.Tensor, image_size: torch.Tensor, device) -> torch.Tensor:
        """VAE-encode only the clean frame 0 and zero-fill the remaining latent frames."""
        vae = self._get_vae_encoder()
        frame0 = video[:, :1].to(device=device, dtype=torch.float32) / 127.5 - 1.0  # [3,1,H,W]
        latent0 = vae.encode(frame0.unsqueeze(0)).contiguous().float()  # [1,C,1,h,w]
        num_latent = 1 + (video.shape[1] - 1) // self.cfg.vae_temporal_compression
        latent = latent0.new_zeros(latent0.shape[:2] + (num_latent,) + latent0.shape[3:])
        latent[:, :, :1] = latent0
        return self._remove_padding_from_latent([latent], [image_size])[0]  # [1,C,T,h',w']

    def _generate_action(self, sample: Dict, seed: int) -> torch.Tensor:
        """CFG + flow UniPC joint denoising of vision and action; returns ``[T, max_action_dim]``."""
        cfg = self.cfg
        param = next(self.net.parameters())
        device, dtype = param.device, param.dtype
        special_tokens = self._get_special_tokens()
        plan = sample["sequence_plan"]
        raw_dim = int(sample["raw_action_dim"])
        fps = torch.tensor([sample["fps"]], dtype=torch.float32)
        domain_id = sample["domain_id"]

        x0_vision = self._encode_condition_latent(sample["video"], sample["image_size"], device)
        x0_action = sample["action"].to(device=device, dtype=torch.float32)  # [T,max_action_dim]
        cm_vision = torch.zeros(x0_vision.shape[2], 1, 1, device=device)
        cm_vision[plan.condition_frame_indexes_vision] = 1.0
        cm_action = torch.zeros(x0_action.shape[0], 1, device=device)
        cm_action[plan.condition_frame_indexes_action] = 1.0

        # Same as cosmos ``misc.arch_invariant_rand``: a fresh ``RandomState(seed)`` on
        # every call. Vision and action deliberately share the same seed (official
        # ``generate_samples_from_batch`` does the same), so the action noise is a
        # prefix of the vision stream -- this is expected, not a bug.
        def _noise(shape) -> torch.Tensor:
            array = np.random.RandomState(seed).standard_normal(tuple(shape)).astype(np.float32)
            return torch.from_numpy(array).to(device)

        x_vision = cm_vision * x0_vision + (1.0 - cm_vision) * _noise(x0_vision.shape)
        x_action = cm_action * x0_action + (1.0 - cm_action) * _noise(x0_action.shape)
        x_action[:, raw_dim:] = 0
        num_vision = x_vision.numel()
        latent = torch.cat([x_vision.reshape(-1), x_action.reshape(-1)])

        cond_tokens = sample["text_token_ids"]
        uncond_tokens = self._policy_transform.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}], tokenize=True, add_generation_prompt=True,
            add_vision_id=False, return_dict=False,
        )

        def _velocity(state: torch.Tensor, timestep: float, text_tokens) -> torch.Tensor:
            gen = GenerationDataClean(
                batch_size=1,
                is_image_batch=False,
                x0_tokens_vision=[state[:num_vision].view(x0_vision.shape).to(dtype)],
                fps_vision=fps,
                x0_tokens_action=[state[num_vision:].view(x0_action.shape).to(dtype)],
                fps_action=fps,
                action_domain_id=[domain_id],
                raw_action_dim=[torch.tensor(raw_dim)],
            )
            packed = pack_input_sequence(
                sequence_plans=[plan],
                input_text_indexes=[list(text_tokens)],
                gen_data_clean=gen,
                input_timesteps=torch.tensor([[timestep]], dtype=torch.float32),
                special_tokens=special_tokens,
                latent_patch_size=self.latent_patch_size,
                position_embedding_type=self.position_embedding_type,
                unified_3d_mrope_reset_spatial_ids=self.unified_3d_mrope_reset_spatial_ids,
                unified_3d_mrope_temporal_modality_margin=self.unified_3d_mrope_temporal_modality_margin,
                enable_fps_modulation=self.enable_fps_modulation,
                base_fps=self.base_fps,
                temporal_compression_factor=cfg.vae_temporal_compression,
                action_dim=cfg.max_action_dim,
            )
            packed.to_cuda()
            out = self.net(packed, fps_vision=fps.to(device), fps_action=fps.to(device))
            v_vision = out["preds_vision"][0].float().reshape(x0_vision.shape) * (1.0 - cm_vision)
            v_action = out["preds_action"][0].float().reshape(x0_action.shape) * (1.0 - cm_action)
            v_action[:, raw_dim:] = 0
            return torch.cat([v_vision.reshape(-1), v_action.reshape(-1)])

        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        scheduler.set_timesteps(cfg.num_steps, device=device, shift=cfg.inference_shift)
        for timestep in scheduler.timesteps:
            t = float(timestep)
            velocity = _velocity(latent, t, cond_tokens)
            if cfg.guidance != 1.0:
                uncond = _velocity(latent, t, uncond_tokens)
                velocity = uncond + cfg.guidance * (velocity - uncond)
            latent = scheduler.step(
                model_output=velocity, timestep=timestep, sample=latent.unsqueeze(0), return_dict=False
            )[0].squeeze(0)

        return latent[num_vision:].view(x0_action.shape)

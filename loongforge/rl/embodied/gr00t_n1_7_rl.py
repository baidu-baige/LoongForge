# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LoongForge GR00T N1.7 model adapter for RLinf LIBERO PPO and GRPO."""

import random
from contextlib import nullcontext
from pathlib import Path

import torch
from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F
from rlinf.models.embodiment.modules.value_head import ValueHead

from loongforge.models.embodied.gr00t_n1_7.model_configuration_gr00t_n1_7 import GrootN1d7Config
from loongforge.models.embodied.gr00t_n1_7.modeling_gr00t_n1_7 import GrootN1d7Policy

from .flow_policy import FlowPPOPolicy, libero_observation, load_json


class _BF16GrootPolicy(GrootN1d7Policy):
    """Keep RLinf's BF16 parameter storage across device moves."""

    def _restore_precision_after_apply(self) -> None:
        # The SFT policy promotes trainable weights back to FP32 after every .to().
        return


class LoongForgeGr00tPolicy(FlowPPOPolicy):
    _no_split_modules = ["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock", "BasicTransformerBlock"]
    forward_velocity = True
    keep_step_logprobs = True
    suffix_critic = False

    def _denoising_blocks(self) -> nn.ModuleList:
        return self.model.model.action_head.model.transformer_blocks

    def _autocast(self):
        if next(self.model.model.action_head.parameters()).dtype == self.compute_dtype:
            return nullcontext()
        return super()._autocast()

    def _eval_autocast(self):
        # Native GR00T evaluates under autocast even with BF16 weights.
        return super()._autocast()

    def _collate_observation(self, images, prompts, state):
        policy = self.model
        processor = policy._get_predict_action_processor(None)
        images = policy._normalize_image_batch(images, prompts)
        images = policy._apply_eval_image_transform(images)
        batch = len(images)
        prompts = policy._normalize_instruction_batch(prompts, batch)
        raw_state = policy._coerce_state_batch(state, batch)
        normalized_state = policy._normalize_state_batch(processor, raw_state)
        samples = [
            {"vlm_content": policy._build_vlm_content(views, prompt)}
            for views, prompt in zip(images, prompts, strict=True)
        ]
        policy._ensure_predict_action_collator()
        inputs = policy.collator(samples).data["inputs"]
        inputs["state"] = torch.as_tensor(normalized_state, dtype=torch.float32, device=self.device)
        inputs["embodiment_id"] = torch.full((batch,), policy.embodiment_id, dtype=torch.long, device=self.device)
        return inputs, raw_state

    def _prepare_observation(self, env_obs):
        images, prompts, state = libero_observation(env_obs)
        # Match RLinf's state rounding before normalization and action decoding.
        inputs, raw_state = self._collate_observation(images, prompts, state.bfloat16().float())
        # RLinf concatenates samples across rollout steps before replay. Keep
        # two fixed-resolution cameras per row and use RLinf's right padding.
        batch = len(images)
        length = inputs["input_ids"].shape[1]
        pad = self.replay_token_length - length
        if pad < 0:
            raise ValueError(f"GR00T sequence length {length} exceeds the replay length {self.replay_token_length}.")
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                inputs[key] = F.pad(inputs[key], (0, pad))
        grids = inputs["image_grid_thw"].reshape(batch, 2, 3)
        patch_counts = grids.prod(-1).sum(-1)
        if not torch.all(patch_counts == patch_counts[0]):
            raise ValueError("GR00T LIBERO replay requires a fixed patch count across samples.")
        inputs["image_grid_thw"] = grids
        inputs["pixel_values"] = inputs["pixel_values"].reshape(batch, int(patch_counts[0]), -1)
        return {key: tensor.to(self.device) for key, tensor in inputs.items()}, raw_state

    def _prepare_condition_inputs(self, inputs):
        inputs = {**inputs, "pixel_values": inputs["pixel_values"].flatten(0, 1),
                  "image_grid_thw": inputs["image_grid_thw"].flatten(0, 1)}
        return self.model.model.prepare_input(inputs)

    def _encode_backbone(self, backbone_inputs):
        config = self.model.model.config
        trainable = config.tune_llm or config.tune_visual or config.tune_top_llm_layers
        backbone_grad = nullcontext() if trainable else torch.no_grad()
        with backbone_grad:
            output = self.model.model.backbone(backbone_inputs)
        # The LoongForge backbone returns FP32 for SFT. Use the RL policy's compute dtype here.
        output["backbone_features"] = output.backbone_features.to(self.compute_dtype)
        return output

    @torch.no_grad()
    def prepare_actor_backbone(self, inputs):
        """Compute features for one Actor microbatch on the caller's CUDA stream."""
        keys = (
            "input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw",
            "pixel_values", "state", "embodiment_id",
        )
        inputs = {key: inputs[key].to(self.device, non_blocking=True).contiguous() for key in keys if key in inputs}
        with self._autocast():
            backbone_inputs, action_inputs = self._prepare_condition_inputs(inputs)
            output = self._encode_backbone(backbone_inputs)
        return dict(output), {"state": action_inputs.state, "embodiment_id": action_inputs.embodiment_id}

    def _condition(self, inputs):
        cached = inputs.get("actor_backbone")
        if cached is None:
            backbone_inputs, action_inputs = self._prepare_condition_inputs(inputs)
            output = self._encode_backbone(backbone_inputs)
        else:
            output, action_inputs = cached
            # The action head accepts the original BatchFeature interface.
            from transformers.feature_extraction_utils import BatchFeature

            output = BatchFeature(data=output)
            action_inputs = BatchFeature(data=action_inputs)
        head = self.model.model.action_head
        output = head.process_backbone_output(output)
        embodiment = action_inputs.embodiment_id
        state = action_inputs.state
        if state.ndim == 2:
            state = state.unsqueeze(1)
        state_features = head.state_encoder(state, embodiment)
        return output.backbone_features, output, state_features, embodiment

    def _velocity(self, condition, action, index):
        visual, output, state, embodiment = condition
        head = self.model.model.action_head
        timestep = index * head.num_timestep_buckets // self.steps
        features = head.action_encoder(action, timestep, embodiment)
        if head.config.add_pos_embed:
            positions = torch.arange(features.shape[1], device=visual.device)
            features = features + head.position_embedding(positions).unsqueeze(0)
        masks = {}
        if head.config.use_alternate_vl_dit:
            masks = {"image_mask": output.image_mask, "backbone_attention_mask": output.backbone_attention_mask}
        hidden, _ = head.model(
            hidden_states=torch.cat((state, features), dim=1),
            encoder_hidden_states=visual,
            encoder_attention_mask=output.backbone_attention_mask,
            timestep=timestep,
            return_all_hidden_states=True,
            **masks,
        )
        # Match RLinf's decoder matrix shape and BF16 rounding by slicing first.
        return head.action_decoder(hidden[:, -action.shape[1]:], embodiment), None

    def _eval_step(self, condition, action: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, None]:
        # Native eval uses Euler directly and draws noise only for the initial action.
        velocity, _ = self._velocity(condition, action, index)
        return action + (1.0 / self.steps) * velocity, None

    def _select_denoising_step(self) -> int:
        return random.randint(0, self.sampled_steps - 1)

    def _initial_action(self, condition, batch: int) -> torch.Tensor:
        features = condition[0]
        return torch.randn(
            (batch, self.horizon, self.width), device=features.device, dtype=features.dtype,
        )

    def _transition(self, condition, action, index, stochastic):
        if self.noise_method != "flow_sde":
            return super()._transition(condition, action, index, stochastic)
        velocity, features = self._velocity(condition, action, index)
        # Keep the time direction, dtype and operation order of RLinf's N1.7 sampler.
        timesteps = torch.linspace(0, 1, self.steps + 1, device=action.device, dtype=condition[0].dtype)
        t = timesteps[index][:, None, None]
        delta = (timesteps[index + 1] - timesteps[index])[:, None, None]
        end = t + delta
        x0_weight = 1 - end
        std = torch.zeros_like(t)
        if stochastic:
            sigmas = self.noise_level * torch.sqrt(
                ((1 - timesteps) / torch.where(timesteps == 0, timesteps[1], timesteps))[:-1]
            )
            sigma = sigmas[index][:, None, None]
            x0_weight = x0_weight - sigma**2 * delta / (2 * (1 - t))
            std = torch.sqrt(delta) * sigma
        mean = (action - velocity * t) * x0_weight + (action + velocity * (1 - t)) * end
        return mean, std.expand_as(action), features

    def _sample_transition(
        self, action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, stochastic: bool,
    ) -> torch.Tensor:
        # RLinf consumes one Gaussian draw on every denoising step, including ODE steps.
        noise = torch.normal(mean=0.0, std=1.0, size=action.shape, device=action.device, dtype=action.dtype)
        return mean + noise * std

    def _postprocess_action(self, action: torch.Tensor, training: bool) -> torch.Tensor:
        if training and self.action_noise_scale > 0:
            return (action + torch.randn_like(action) * self.action_noise_scale).clamp(-1, 1)
        return action

    def _logprob(self, action: torch.Tensor, mean: torch.Tensor | int, std: torch.Tensor) -> torch.Tensor:
        mask = std == 0
        safe_std = torch.where(mask, torch.ones_like(std), std)
        # Match native BF16 rounding of the Gaussian constant and exponent.
        constant = -torch.log(safe_std) - 0.5 * torch.log(2 * torch.pi * torch.ones_like(action))
        exponent = -0.5 * torch.pow((action - mean) / safe_std, 2)
        logprob = constant + exponent
        return torch.where(mask, torch.zeros_like(logprob), logprob)

    def _value(self, condition, features):
        visual, output, state, _ = condition
        mask = output.backbone_attention_mask.bool()
        pooled = (visual * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        if not self.use_vlm_value:
            pooled = torch.cat([pooled, state.flatten(1)], dim=1)
        if self.detach_critic_input:
            pooled = pooled.detach()
        return self.value_head(pooled.to(next(self.value_head.parameters()).dtype)).squeeze(-1).float()

    def _decode(self, actions, state):
        processor = self.model._get_predict_action_processor(None)
        return self.model._decode_action_batch(processor, actions.float().cpu().numpy(), state)


def build_policy(cfg: DictConfig, torch_dtype: torch.dtype | None) -> LoongForgeGr00tPolicy:
    opts = cfg.get("loongforge", {})
    parameter_precision = opts.get("parameter_dtype", "fp32")
    parameter_dtypes = {"fp32": torch.float32, "bf16": torch.bfloat16}
    if parameter_precision not in parameter_dtypes:
        raise ValueError(f"GR00T loongforge.parameter_dtype must be fp32 or bf16, got {parameter_precision!r}.")
    parameter_dtype = parameter_dtypes[parameter_precision]
    if parameter_dtype == torch.bfloat16 and torch_dtype != torch.bfloat16:
        raise ValueError("GR00T BF16 parameter storage requires actor.model.precision=bf16.")
    if torch_dtype == torch.bfloat16 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    weights = Path(cfg.model_path).expanduser()
    checkpoint = weights if weights.is_dir() else weights.parent
    metadata_path = checkpoint / "config.json"
    model_config = load_json(metadata_path) if metadata_path.is_file() else {}
    model_config.update(dict(opts.get("model", {})))
    model_config.update(model_name=str(cfg.backbone_model_path))
    if parameter_dtype == torch.bfloat16:
        model_config["load_bf16"] = True
    config = GrootN1d7Config.from_config(model_config)
    policy_cls = _BF16GrootPolicy if parameter_dtype == torch.bfloat16 else GrootN1d7Policy
    model = policy_cls(config).to(dtype=parameter_dtype)
    model.load_pretrained(str(weights), device=torch.device("cpu"), remember_path=False)
    processor_dir = checkpoint / "processor" if (checkpoint / "processor").is_dir() else checkpoint
    processor_path = Path(opts.get("processor_config_path") or processor_dir / "processor_config.json")
    processor_kwargs = load_json(processor_path)["processor_kwargs"]
    stats = load_json(opts.get("statistics_path") or processor_dir / "statistics.json")
    model.configure_predict_action(checkpoint_statistics=stats, embodiment_tag=cfg.embodiment_tag,
                                   processor_kwargs=processor_kwargs)
    rl_cfg = cfg.rl_head_config
    critic_width = config.backbone_embedding_dim
    if not rl_cfg.get("use_vlm_value", False):
        critic_width += config.input_embedding_dim * config.state_history_length
    value_head = None
    if cfg.get("add_value_head", True):
        value_head = ValueHead(input_dim=critic_width, hidden_sizes=(1024, 512, 256), output_dim=1,
                               activation="relu", bias_last=True).to(dtype=parameter_dtype)
    policy = LoongForgeGr00tPolicy(model, cfg, rl_cfg, torch_dtype, horizon=model.model_action_horizon,
                                   width=config.max_action_dim, steps=cfg.denoising_steps, value_head=value_head)
    if policy.chunk > model.action_horizon or policy.action_dim != model.action_dim:
        raise ValueError("RLinf action shape must match the configured GR00T embodiment.")
    policy.replay_token_length = int(opts.get("replay_token_length", rl_cfg.get("padding_value") or 768))
    policy.action_noise_scale = float(rl_cfg.get("action_noise_scale", 0.1))
    policy.use_vlm_value = bool(rl_cfg.get("use_vlm_value", False))
    policy.detach_critic_input = bool(rl_cfg.get("detach_critic_input", True))
    return policy

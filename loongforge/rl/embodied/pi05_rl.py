# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""LoongForge π0.5 model adapter for RLinf LIBERO PPO and GRPO."""

import copy
from contextlib import nullcontext
from pathlib import Path

import torch
from omegaconf import DictConfig
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.models.embodiment.openpi.sampling import rl_sampler
from torch import nn

from loongforge.models.embodied.pi05.model_configuration_pi05 import Pi05ModelConfig
from loongforge.models.embodied.pi05.modeling_pi05 import (
    PI05Policy,
    _FLEX_FP8_SAFE_KERNEL_OPTIONS,
    _flex_block_mask,
    make_att_2d_masks,
    tokenize_prompts,
)

from .flow_policy import FlowPPOPolicy, libero_observation, load_json


# Smaller backward tiles keep head_dim=256 within Ampere shared memory.
_FLEX_BACKWARD_OPTIONS = {k: v for k, v in _FLEX_FP8_SAFE_KERNEL_OPTIONS.items() if k.startswith("bwd_")}


def _attention_mask(core, mask, backend):
    if backend == "flex_attention":
        return _flex_block_mask(mask)
    return core._prepare_attention_masks_4d(mask)


def _copy_prefix_cache(cache, share_tensors):
    """Isolate mutable layer containers while preserving gradients through the prefix."""
    if share_tensors:
        from transformers.cache_utils import DynamicCache, DynamicLayer

        share_tensors = type(cache) is DynamicCache and all(type(layer) is DynamicLayer for layer in cache.layers)
    if not torch.is_grad_enabled() and not share_tensors:
        return copy.deepcopy(cache)
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    return result


class LoongForgePi05Policy(FlowPPOPolicy):
    reuse_denoise_attention = False

    def _autocast(self):
        if self.device.type == "cpu" and self.compute_dtype == torch.bfloat16:
            return torch.autocast("cpu", dtype=torch.bfloat16)
        return super()._autocast()

    def _denoising_blocks(self) -> list[nn.Module]:
        # Gemma attention mutates the prefix KV cache. The expert MLPs
        # operate only on tensors and can be recomputed without that cache.
        layers = self.model.model.paligemma_with_expert.gemma_expert.model.layers
        return [layer.mlp for layer in layers]

    @property
    def _no_split_modules(self):
        models = self.model.model.paligemma_with_expert
        language_layer = models.paligemma.model.language_model.layers[0]
        expert_layer = models.gemma_expert.model.layers[0]
        return list(dict.fromkeys([type(language_layer).__name__, type(expert_layer).__name__]))

    def _prepare_observation(self, env_obs):
        from loongforge.data.embodied.pi05.transforms.pi05_transform import StateDiscretizationTransform
        from loongforge.data.embodied.transforms.utils.builders import convert_stats
        from loongforge.data.embodied.transforms.utils.image_transform import ImageTransform

        images, prompts, state = libero_observation(env_obs)
        size = self.model._image_size
        if self.image_resize_backend == "pil":
            from loongforge.evaluation.embodied.adapters.libero import resize_with_pad_pil

            images = [[resize_with_pad_pil(view, size) for view in pair] for pair in images]
        transform = ImageTransform(apply_to=[], image_size=size, normalize_mode=self.image_normalize_mode)
        views = [transform.process_batch(list(view)) for view in zip(*images, strict=True)]
        if state.ndim == 1:
            state = state.unsqueeze(0)
        stats = convert_stats(self.statistics.get("observation.state")) if self.statistics else None
        state_transform = StateDiscretizationTransform(
            apply_to=["prompt"], state_key="observation.state", task_key="task", num_bins=256,
            normalization_mode=self.normalization_mode,
            statistics={} if self.normalization_mode in ("identity", "binary") else stats,
        )
        prompts = [
            state_transform.apply({"observation.state": row, "task": task})["prompt"]
            for row, task in zip(state, prompts, strict=True)
        ]
        tokens = tokenize_prompts(prompts, self.model.tokenizer, max_length=200)
        return {
            "images": torch.stack(views, dim=1).to(self.device),
            "image_masks": torch.ones((len(images), len(views)), dtype=torch.bool, device=self.device),
            "tokens": tokens["input_ids"].to(self.device),
            "token_masks": tokens["attention_mask"].bool().to(self.device),
        }, state

    def _build_prefix_cache(self, inputs):
        core = self.model.model
        embeddings, padding, attention = core.embed_prefix(
            inputs["images"].unbind(dim=1), inputs["image_masks"].unbind(dim=1),
            inputs["tokens"], inputs["token_masks"],
        )
        backend = core.prefix_attention_backend
        language = core.paligemma_with_expert.paligemma.model.language_model
        language.config._attn_implementation = backend
        output = language(
            inputs_embeds=embeddings,
            attention_mask=_attention_mask(core, make_att_2d_masks(padding, attention), backend),
            position_ids=padding.cumsum(dim=1) - 1, use_cache=True, adarms_cond=None,
            kernel_options=_FLEX_BACKWARD_OPTIONS if backend == "flex_attention" else None,
        )
        return output.last_hidden_state, padding, output.past_key_values

    def _denoise_attention(self, padding):
        # All action tokens are valid and attend to one another.
        core = self.model.model
        prefix = padding[:, None, :].expand(-1, self.horizon, -1)
        suffix = padding.new_ones((padding.shape[0], self.horizon, self.horizon))
        mask = _attention_mask(core, torch.cat((prefix, suffix), dim=2), core.denoise_attention_backend)
        positions = padding.sum(dim=-1, keepdim=True) + torch.arange(self.horizon, device=padding.device)
        return mask, positions

    def _condition(self, inputs):
        prefix_grad = torch.no_grad() if self.model.config.train_expert_only else nullcontext()
        with prefix_grad:
            prefix, mask, cache = self._build_prefix_cache(inputs)
        attention = None
        if self.reuse_denoise_attention and not torch.is_grad_enabled():
            attention = self._denoise_attention(mask)
        return prefix, mask, cache, attention

    def _velocity(self, condition, action, index):
        _, mask, kv, attention = condition
        core = self.model.model
        suffix, _, _, adarms_cond = core.embed_suffix(action, 1.0 - index.float() / self.steps)
        attention_mask, positions = attention if attention is not None else self._denoise_attention(mask)
        backend = core.denoise_attention_backend
        expert = core.paligemma_with_expert.gemma_expert.model
        expert.config._attn_implementation = backend
        output = expert(
            inputs_embeds=suffix, attention_mask=attention_mask, position_ids=positions,
            past_key_values=_copy_prefix_cache(kv, core.share_prefix_cache_tensors),
            use_cache=False, adarms_cond=adarms_cond,
            kernel_options=_FLEX_BACKWARD_OPTIONS if backend == "flex_attention" else None,
        )
        hidden = output.last_hidden_state[:, -self.horizon:]
        projection = core.action_out_proj
        return projection(hidden.to(projection.weight.dtype)), hidden

    def _value(self, condition, hidden):
        if self.suffix_critic:
            return rl_sampler.value_from_suffix(self.value_head, hidden, action_chunk=self.chunk,
                                                chunk_critic_input=self.chunk_critic_input,
                                                detach_critic_input=self.detach_critic_input)
        prefix, mask = condition[:2]
        return rl_sampler.value_from_prefix(self.value_head, prefix, mask, mode=self.value_mode)

    def _decode(self, actions, state):
        from loongforge.data.embodied.transforms.utils.builders import convert_stats
        from loongforge.data.embodied.transforms.utils.normalizer import Normalizer

        stats = convert_stats(self.statistics.get("action")) if self.statistics else None
        mode = self.normalization_mode
        if stats is not None or mode in ("identity", "binary"):
            normalizer = Normalizer(mode=mode, statistics=stats or {})
            normalizer.statistics = {k: v.to(actions.device) for k, v in normalizer.statistics.items()}
            key = {"q99": "q01", "mean_std": "mean", "min_max": "min", "scale": "min"}.get(mode)
            dim = min(actions.shape[-1], normalizer.statistics[key].numel()) if key else self.model.config.action_dim
            actions = actions.clone()
            actions[..., :dim] = normalizer.inverse(actions[..., :dim]).to(actions.dtype)
        delta_dims = int(self.model.config.delta_action_dims)
        if delta_dims > 0:
            actions = actions.clone()
            actions[..., :delta_dims] += state[:, :delta_dims].to(actions).unsqueeze(1)
        return actions


def _load_rl_weights(model: PI05Policy, weights: Path) -> None:
    """Load SFT or OpenPI weights into the action-only RL model."""
    from safetensors.torch import load_file
    from loongforge.engines.torch.distributed.checkpoint import canonical_state_dict

    path = weights / "model.safetensors" if weights.is_dir() else weights
    prefixes = ("model.architecture.pi05_model.", "architecture.pi05_model.", "model.", "pi05.")
    fixed = {}
    for key, value in load_file(str(path), device="cpu").items():
        name = key
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        name = name.replace("action_time_mlp_in.", "time_mlp_in.").replace("action_time_mlp_out.", "time_mlp_out.")
        if name.startswith("state_proj."):
            continue
        if key.startswith("pi05."):
            fixed.setdefault(name, value)
        else:
            fixed[name] = value

    # Some checkpoints store the tied token embedding only under the LM head.
    head = fixed.pop("paligemma_with_expert.paligemma.lm_head.weight", None)
    fixed.pop("paligemma_with_expert.gemma_expert.lm_head.weight", None)
    if head is not None:
        fixed.setdefault("paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight", head)
    with canonical_state_dict(model.model):
        model.model.load_state_dict(fixed, strict=True)


def _use_openpi_bf16_storage(model: PI05Policy) -> None:
    """Match RLinf OpenPI storage while keeping FSDP1 flat parameters dtype-uniform."""
    backbone = model.model.paligemma_with_expert
    vlm = backbone.paligemma.model
    fp32_modules = [vlm.vision_tower.vision_model.embeddings]
    bf16_modules = [vlm.vision_tower, vlm.multi_modal_projector, vlm.language_model.embed_tokens]
    for gemma in (vlm.language_model, backbone.gemma_expert.model):
        fp32_modules.append(gemma.norm)
        bf16_modules.extend(gemma.layers)
        for layer in gemma.layers:
            fp32_modules.extend((layer.input_layernorm, layer.post_attention_layernorm))

    fp32_params = {param for module in fp32_modules for param in module.parameters()}
    for param in backbone.parameters():
        dtype = torch.float32 if param in fp32_params else torch.bfloat16
        param.data = param.data.to(dtype=dtype)

    # The two Gemma variants can have different layer types with the same
    # class name. Mark their instances and the nested FP32 norms explicitly.
    for module in (*fp32_modules, *bf16_modules):
        module._fsdp_wrap_role = "openpi_storage"


def build_policy(cfg: DictConfig, torch_dtype: torch.dtype | None) -> LoongForgePi05Policy:
    opts = cfg.loongforge
    openpi = cfg.openpi
    resize_backend = opts.get("image_resize_backend", "torch")
    if resize_backend not in ("torch", "pil"):
        raise ValueError(f"Expected image_resize_backend 'torch' or 'pil', got {resize_backend!r}.")
    fp8 = opts.get("fp8", False)
    if fp8:
        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError("LoongForge π0.5 TorchAO FP8 requires an FP8-capable CUDA GPU.")
        capability = torch.cuda.get_device_capability()
        if capability < (8, 9):
            raise RuntimeError(
                "LoongForge π0.5 TorchAO FP8 requires CUDA compute capability 8.9 or newer, "
                f"got {torch.cuda.get_device_name()} ({capability[0]}.{capability[1]})."
            )
    weights = Path(cfg.model_path).expanduser()
    checkpoint = weights if weights.is_dir() else weights.parent
    metadata_path = checkpoint / "config.json"
    metadata = load_json(metadata_path) if metadata_path.is_file() else {}
    model_config = {
        "action_dim": int(cfg.action_dim), "state_dim": 8, "action_horizon": 10,
        "train_expert_only": bool(openpi.get("train_expert_only", True)),
    }
    model_config.update(metadata.get("model", {}))
    model_config.update(dict(opts.get("model", {})))
    prefix_backend = opts.get("prefix_attention_backend", "eager")
    denoise_backend = opts.get("denoise_attention_backend", "eager")
    backends = ("eager", "sdpa", "flex_attention")
    if prefix_backend not in backends or denoise_backend not in backends:
        raise ValueError(
            f"π0.5 attention backends must be one of {backends}, "
            f"got prefix={prefix_backend!r}, denoise={denoise_backend!r}."
        )
    model = PI05Policy(Pi05ModelConfig(**model_config))
    # Keep only the canonical parameter names and the modules used by RLinf.
    del model.pi05
    model.model.paligemma_with_expert.paligemma.lm_head = None
    model.model.paligemma_with_expert.gemma_expert.lm_head = None
    model.model.share_prefix_cache_tensors = bool(opts.get("share_prefix_cache_tensors", False))
    model.model.prefix_attention_backend = prefix_backend
    model.model.denoise_attention_backend = denoise_backend
    if torch_dtype is None:
        torch_dtype = torch.bfloat16
    if torch_dtype == torch.bfloat16:
        _use_openpi_bf16_storage(model)
    else:
        model.float()

    model._tokenizer_path = str(opts.tokenizer_path)
    _load_rl_weights(model, weights)
    if fp8:
        from loongforge.engines.torch.distributed.fp8_utils import apply_fp8_linear_conversion
        from loongforge.training.torch_args import TrainingArgs

        # Convert the base policy before RLinf wraps it. TorchAO keeps the
        # original weight parameters when float8 all-gather is disabled.
        fp8_args = TrainingArgs(fp8=True, fp8_backend="torchao")
        apply_fp8_linear_conversion(model, fp8_args, next(model.parameters()).device)
    suffix_critic = not bool(openpi.get("value_after_vlm", True))
    prefix_width = model.model.paligemma_with_expert.paligemma.config.text_config.hidden_size
    critic_width = model.model.action_out_proj.in_features if suffix_critic else prefix_width
    value_head = None
    if cfg.get("add_value_head", True):
        value_head = ValueHead(input_dim=critic_width, hidden_sizes=(1024, 512, 256), output_dim=1,
                               activation="relu", bias_last=True)
    policy = LoongForgePi05Policy(model, cfg, openpi, torch_dtype, horizon=model.config.action_horizon,
                                  width=model.config.max_action_dim, steps=cfg.num_steps, value_head=value_head)
    policy.image_resize_backend = resize_backend
    policy.reuse_denoise_attention = bool(opts.get("reuse_denoise_attention", False))
    policy.statistics = load_json(opts.get("statistics_path") or checkpoint / "dataset_statistics.json")
    preprocessing = metadata.get("preprocessing", {})
    policy.image_normalize_mode = opts.get("image_normalize_mode", preprocessing.get("eval_image_normalize_mode", "siglip"))
    policy.normalization_mode = opts.get("normalization_mode", preprocessing.get("normalization_mode", "mean_std"))
    policy.suffix_critic = suffix_critic
    policy.chunk_critic_input = bool(openpi.get("chunk_critic_input", False))
    policy.detach_critic_input = bool(openpi.get("detach_critic_input", False))
    policy.value_mode = openpi.get("value_vlm_mode", "mean_token")
    return policy

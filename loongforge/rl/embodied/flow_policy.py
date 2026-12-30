# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Connect LoongForge velocity models to RLinf's flow sampler and PPO interface."""

from contextlib import nullcontext
from functools import partial
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.openpi.sampling import rl_sampler


logger = logging.getLogger(__name__)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        return json.load(stream)


def libero_observation(obs: dict[str, Any]) -> tuple[list[list[np.ndarray]], list[str], torch.Tensor]:
    """Unpack the RLinf LIBERO observation into LoongForge's two-view layout."""
    main = obs["main_images"].cpu().numpy()
    wrist = obs["wrist_images"].cpu().numpy()
    return [list(pair) for pair in zip(main, wrist, strict=True)], obs["task_descriptions"], obs["states"].cpu()


class FlowPPOPolicy(nn.Module, BasePolicy):
    """Train and score the same stochastic denoising transitions."""

    forward_velocity = False
    keep_step_logprobs = False

    def __init__(self, model, cfg, rl_cfg, torch_dtype, *, horizon, width, steps, value_head):
        super().__init__()
        self.model = model
        self.value_head = value_head
        self.horizon = int(horizon)
        self.width = int(width)
        self.steps = int(steps)
        self.chunk = int(cfg.num_action_chunks)
        self.action_dim = int(cfg.action_dim)
        self.joint = bool(rl_cfg.get("joint_logprob", False))
        self.ignore_last = bool(rl_cfg.get("ignore_last", False))
        self.noise_method = str(rl_cfg.get("noise_method", "flow_sde"))
        self.noise_level = float(rl_cfg.get("noise_level", 0.5))
        self.compute_dtype = torch_dtype
        self._compile_mode = None
        self._checkpoint_kwargs = None
        self._denoising_forwards = None
        if not 0 < self.chunk <= self.horizon or not 0 < self.action_dim <= self.width:
            raise ValueError("Rollout chunk and action width must fit the model's action shape.")
        if self.steps < 2 or self.noise_method not in ("flow_sde", "flow_cps") or self.noise_level <= 0:
            raise ValueError("PPO requires at least two denoising steps and a positive flow_sde or flow_cps noise level.")
        if self.noise_method == "flow_cps" and self.joint:
            raise ValueError("The final flow_cps transition has zero variance. Disable joint_logprob.")
        # The last flow_cps step has no density. Flow-SDE can score every step.
        self.sampled_steps = self.steps - int(self.ignore_last or self.noise_method == "flow_cps")
        compile_mode = cfg.get("loongforge", {}).get("compile_mode")
        if compile_mode is not None:
            self.enable_torch_compile(mode=compile_mode)
        self.train(False)
        logger.info("LoongForge RL policy %s with model %s", type(self).__name__, type(self.model).__name__)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def train(self, mode=True):
        super().train(mode)
        # Keep dropout out of both sampling and replay while retaining autograd.
        self.model.eval()
        return self

    def enable_torch_compile(self, mode: str = "max-autotune-no-cudagraphs") -> None:
        self._compile_mode = mode
        self._configure_denoising_blocks()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None) -> None:
        # Explicit checkpointing works even though PPO runs the model in eval
        # mode to keep sampling and log-probability replay deterministic.
        self._checkpoint_kwargs = {**(gradient_checkpointing_kwargs or {}), "use_reentrant": False}
        self._configure_denoising_blocks()

    def _configure_denoising_blocks(self) -> None:
        if self._denoising_forwards is None:
            self._denoising_forwards = [(block, block.forward) for block in self._denoising_blocks()]
        for block, original in self._denoising_forwards:
            forward = original
            if self._checkpoint_kwargs is not None:
                forward = partial(checkpoint, forward, **self._checkpoint_kwargs)
            if self._compile_mode is not None:
                forward = torch.compile(forward, mode=self._compile_mode)
            # Preserve the module, parameter names and FSDP wrapping policy.
            block.forward = forward
        logger.info(
            "LoongForge PPO %s: optimized denoising blocks=%d compile_mode=%s activation_checkpointing=%s",
            type(self).__name__, len(self._denoising_forwards), self._compile_mode, self._checkpoint_kwargs is not None,
        )

    def _mark_cudagraph_step(self) -> None:
        if self._compile_mode in ("reduce-overhead", "max-autotune") and self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()

    def _autocast(self):
        if self.device.type != "cuda":
            return nullcontext()
        enabled = self.compute_dtype in (torch.float16, torch.bfloat16)
        return torch.autocast("cuda", enabled=enabled, dtype=self.compute_dtype if enabled else None)

    def _eval_autocast(self):
        return self._autocast()

    def _action_slice(self, tensor):
        return tensor[..., :self.chunk, :self.action_dim]

    def _transition(self, condition, action, index, stochastic):
        velocity, features = self._velocity(condition, action, index)
        if self.forward_velocity:
            # GR00T uses t=0 for noise. RLinf's OpenPI sampler uses t=1
            # for noise, so its time-reversed velocity is -dx/dt.
            velocity = -velocity
        mean, std = rl_sampler.sample_mean_var(
            action, velocity.float(), index,
            noise_method=self.noise_method if stochastic else "flow_ode",
            noise_level=self.noise_level, num_steps=self.steps,
        )
        return mean, std, features

    def _get_value(self, condition, features):
        if self.value_head is None:
            return torch.zeros(condition[0].shape[0], device=self.device)
        return self._value(condition, features)

    def _select_denoising_step(self) -> int:
        return int(torch.randint(self.sampled_steps, (), device=self.device).item())

    def _initial_action(self, condition, batch: int) -> torch.Tensor:
        return torch.randn((batch, self.horizon, self.width), device=self.device)

    def _sample_transition(
        self, action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, stochastic: bool,
    ) -> torch.Tensor:
        return mean + torch.randn_like(mean) * std if stochastic else mean

    def _eval_step(self, condition, action: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        mean, _, features = self._transition(condition, action, index, False)
        return mean, features

    def _postprocess_action(self, action: torch.Tensor, training: bool) -> torch.Tensor:
        return action.float()

    def _logprob(self, action: torch.Tensor, mean: torch.Tensor | int, std: torch.Tensor) -> torch.Tensor:
        return rl_sampler.gaussian_logprob(action, mean, std)

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: dict[str, Any], mode: str = "train", **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if mode not in ("train", "eval"):
            raise ValueError(f"Unknown rollout mode {mode!r}")
        self._mark_cudagraph_step()
        inputs, decoder_state = self._prepare_observation(env_obs)
        batch = env_obs["states"].shape[0]
        device = self.device
        training = mode == "train"
        selected = torch.arange(self.steps, device=device).tolist() if training and self.joint else []
        if training and not self.joint:
            selected = [self._select_denoising_step()]
        with self._autocast() if training else self._eval_autocast():
            condition = self._condition(inputs)
            action = self._initial_action(condition, batch)
            chain = [action]
            logprobs = []
            values = []
            if training and self.joint:
                logprobs.append(self._action_slice(self._logprob(action, 0, torch.ones_like(action))))
            for step in range(self.steps):
                indices = torch.full((batch,), step, device=device, dtype=torch.long)
                if training:
                    stochastic = step in selected
                    mean, std, features = self._transition(condition, action, indices, stochastic)
                    action = self._sample_transition(action, mean, std, stochastic)
                    chain.append(action)
                    logprobs.append(self._action_slice(self._logprob(action, mean, std)))
                else:
                    action, features = self._eval_step(condition, action, indices)
                if not self.suffix_critic or step in selected or (not training and step == self.steps - 1):
                    if self.suffix_critic or not values:
                        values.append(self._get_value(condition, features))
        actions = self._decode(action, decoder_state)
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)
        actions = self._action_slice(actions).cpu().contiguous()
        actions = self._postprocess_action(actions, training)
        values = torch.stack(values, dim=1).mean(dim=1, keepdim=True).float()
        if not training:
            return actions, {"prev_logprobs": None, "prev_values": values, "forward_inputs": {}}

        old = torch.stack(logprobs, dim=1)
        if not self.keep_step_logprobs:
            old = old.mean(dim=1) if self.joint else old[:, selected[0]]
        denoise_inds = torch.tensor(selected, device=device, dtype=torch.long).expand(batch, -1).contiguous()
        return actions, {
            "prev_logprobs": old.float().contiguous(),
            "prev_values": values,
            "forward_inputs": {**inputs, "chains": torch.stack(chain, dim=1), "denoise_inds": denoise_inds},
        }

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type != ForwardType.DEFAULT:
            return BasePolicy.forward(self, forward_type, **kwargs)
        return self.default_forward(**kwargs)

    def default_forward(self, forward_inputs, compute_values=True, compute_entropy=False, prev_logprobs=None, **kwargs):
        self._mark_cudagraph_step()
        inputs = dict(forward_inputs)
        chains = inputs.pop("chains")
        indices = inputs.pop("denoise_inds")
        rows = torch.arange(chains.shape[0], device=chains.device)
        logprobs, values, entropies = [], [], []
        with self._autocast():
            condition = self._condition(inputs)
            if self.joint:
                initial = chains[:, 0]
                logprobs.append(self._action_slice(self._logprob(initial, 0, torch.ones_like(initial))))
            for step in indices.unbind(dim=1):
                mean, std, features = self._transition(condition, chains[rows, step], step, True)
                logprobs.append(self._action_slice(self._logprob(chains[rows, step + 1], mean, std)))
                if compute_entropy:
                    entropies.append(self._action_slice(rl_sampler.gaussian_entropy(std)))
                if compute_values and (self.suffix_critic or not values):
                    values.append(self._get_value(condition, features))
        output = {
            "logprobs": torch.stack(logprobs).mean(0).float(),
            "values": torch.stack(values).mean(0) if values else None,
            "entropy": torch.stack(entropies).mean(0) if entropies else None,
        }
        if self.keep_step_logprobs and prev_logprobs is not None:
            output["prev_logprobs"] = prev_logprobs.mean(dim=1) if self.joint else prev_logprobs[rows, indices[:, 0]]
            output["prev_logprobs"] = output["prev_logprobs"].float()
        return output

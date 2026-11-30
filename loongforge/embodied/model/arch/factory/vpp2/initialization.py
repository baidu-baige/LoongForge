# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Strict VPP2 video/action/projection init checkpoint loading and validation.

The declaration beside VPP2's rename table records the upstream checkpoint
contract. Video/action inputs are paired; projection init is optional for alignment.
Without a checkpoint, eager cores retain their Linear initialization. Projection
init generation belongs to the offline tool. Meta cores validate without reading
parameter values or materializing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from ..base import RenameRules, remap_state_dict

__all__ = ["InitializationReport", "SplitCheckpointPolicy",
           "SplitCheckpointSpec", "load_split_initializers"]

# Persisted envelope and draw algorithm stay fixed for existing .pt files.
_BUNDLE_FORMAT = "vpp2_random_state_v1"
_ALGORITHM = "cpu_fp32_linear_reset_v1"
_META_KEYS = ("hidden_dim", "ffn_dim", "num_layers", "num_heads",
              "attn_head_dim", "text_dim", "freq_dim", "eps")
_POLICY_KEYS = ("source_step", "model_family", "alpha_scaling", "interpolation",
                "skip_prefixes", "projection_initialization")


@dataclass(frozen=True)
class SplitCheckpointPolicy:
    """The source run's documented initializer policy.

    Every field is compared against the ``policy`` block the action
    checkpoint carries, so a checkpoint produced by a *different* upstream
    recipe is rejected instead of being loaded into a model that assumes this
    one. ``source_step`` is not here: it is pretraining progress recorded by
    the checkpoint, not a property of the policy, and it is cross-checked
    against the video checkpoint's own step.

    Attributes:
        model_family: Upstream backbone family the two checkpoints came from.
        skip_prefixes: Prefixes the upstream initializer did not copy, i.e.
            exactly the parameters optionally supplied by the projection init checkpoint.
        alpha_scaling: Whether the source run scaled by alpha.
        interpolation: Name of the source run's interpolation rule.
        projection_initialization: How the source run initialized the
            projections; ``"random"`` is what the generated bundle reproduces.
    """

    model_family: str
    skip_prefixes: tuple[str, ...]
    alpha_scaling: bool = True
    interpolation: str = "sequential_1d_linear_align_corners_true"
    projection_initialization: str = "random"


@dataclass(frozen=True)
class SplitCheckpointSpec:
    """VPP2's split warm-start declaration.

    Attributes:
        rename_rules: The model's authoritative rename table, reused so the
            split envelope cannot drift from ``load_pretrained``'s table.
        linear_prefixes: Module paths of the projection biased Linears,
            in the order the offline canonical algorithm draws them. The
            order is part of the numbers: one generator feeds all of them.
        video_format: Accepted ``format`` of the video checkpoint.
        action_formats: Accepted ``format`` values of the action checkpoint.
        policy: The source run's policy, compared field by field.
        action_stream: Stream whose spec the action ``meta`` block describes.
    """

    rename_rules: RenameRules
    linear_prefixes: tuple[str, ...]
    video_format: str
    action_formats: tuple[str, ...]
    policy: SplitCheckpointPolicy
    action_stream: str = "action"

    @property
    def random_parameter_keys(self) -> tuple[str, ...]:
        """State-dict keys of the generated parameters."""
        return tuple(f"{p}.{k}" for p in self.linear_prefixes
                     for k in ("weight", "bias"))


@dataclass(frozen=True)
class InitializationReport:
    video_tensors: int
    action_tensors: int
    random_tensors: int
    validation_only: bool


def _keys(value, required, optional, label):
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    missing = required - value.keys()
    unexpected = value.keys() - required - optional
    if missing or unexpected:
        raise ValueError(f"{label}: missing={sorted(missing)}, "
                         f"unexpected={sorted(unexpected, key=str)}")
    return value


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("random seed must be an integer in [0, 2**64)")


def _load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def _tensor_shapes(state, target, label):
    state = _keys(state, set(target), set(), label)
    for key, expected in target.items():
        value = state[key]
        if (not isinstance(value, Tensor) or value.is_meta
                or value.device.type != "cpu" or value.layout != torch.strided
                or not value.is_floating_point()):
            raise ValueError(f"{label}: {key} must be a dense CPU floating tensor")
        if value.shape != expected.shape:
            raise ValueError(f"{label}: shape mismatch for {key}: "
                             f"{tuple(value.shape)} != {tuple(expected.shape)}")


def _random_targets(core, spec):
    state = core.state_dict()
    if not set(spec.random_parameter_keys) <= state.keys():
        raise ValueError("core is missing canonical random parameters")
    targets = {k: state[k] for k in spec.random_parameter_keys}
    for prefix in spec.linear_prefixes:
        module = core.get_submodule(prefix)
        weight, bias = targets[f"{prefix}.weight"], targets[f"{prefix}.bias"]
        if (not isinstance(module, nn.Linear) or weight.ndim != 2
                or weight.shape[1] <= 0 or bias.shape != (weight.shape[0],)
                or not weight.is_floating_point() or not bias.is_floating_point()):
            raise ValueError(f"{prefix} must be a biased floating Linear")
    return targets


def _load_projection_init(core, spec, path):
    payload = _keys(_load(path), {"format", "algorithm", "seed", "state_dict"},
                    set(), "projection init checkpoint")
    if payload["format"] != _BUNDLE_FORMAT or payload["algorithm"] != _ALGORITHM:
        raise ValueError("Unsupported projection init checkpoint format/algorithm")
    _seed(payload["seed"])
    state = payload["state_dict"]
    _tensor_shapes(state, _random_targets(core, spec), "projection init checkpoint")
    if any(v.dtype != torch.float32 for v in state.values()):
        raise ValueError("projection init checkpoint must contain canonical FP32 tensors")
    return dict(state)


def _validate_meta(core, spec, meta):
    meta = _keys(meta, set(_META_KEYS), {"action_dim", "use_gradient_checkpointing"},
                 "action meta")
    action = core.blocks[spec.action_stream]
    stream = action.spec
    expected = {
        "hidden_dim": stream.residual_width,
        "ffn_dim": (stream.ffn_width if stream.ffn_width is not None
                    else 4 * stream.residual_width),
        "num_layers": stream.num_layers, "num_heads": stream.num_heads,
        "attn_head_dim": stream.head_dim,
        "text_dim": action.world.condition("text").width,
        "freq_dim": stream.timestep_embed_width,
        "eps": action.blocks[0].norm1.eps,
        "action_dim": action.action_encoder.in_features,
    }
    for key, value in meta.items():
        if key == "use_gradient_checkpointing":
            if type(value) is not bool:
                raise ValueError("action meta use_gradient_checkpointing must be bool")
        elif key == "eps":
            if (type(value) not in (float, int) or not math.isfinite(value)
                    or not math.isclose(value, expected[key], rel_tol=0, abs_tol=1e-12)):
                raise ValueError("action meta eps mismatch")
        elif type(value) is not int or value != expected[key]:
            raise ValueError(f"action meta {key} mismatch: {value!r} != {expected[key]}")


def _validate_policy(spec, policy, video_step):
    policy = _keys(policy, set(_POLICY_KEYS), set(), "action policy")
    step = policy["source_step"]
    if type(step) is not int or step < 0 or (video_step is not None and step != video_step):
        raise ValueError("action policy source_step mismatch")
    declared = spec.policy
    if (policy["model_family"] != declared.model_family
            or policy["alpha_scaling"] is not declared.alpha_scaling
            or policy["interpolation"] != declared.interpolation
            or not isinstance(policy["skip_prefixes"], (list, tuple))
            or tuple(policy["skip_prefixes"]) != tuple(declared.skip_prefixes)
            or policy["projection_initialization"]
            != declared.projection_initialization):
        raise ValueError("Unsupported action initializer policy")


def _split_to_arch(spec, states):
    # The model's own rename table is reused: the split envelope is
    # initializer business, and a second table would drift from the first.
    out = {}
    for stream, state in states.items():
        if not isinstance(state, Mapping):
            raise ValueError(f"{stream} state must be a mapping")
        if any(not isinstance(k, str) or not k or k.startswith("mixtures.")
               for k in state):
            raise ValueError(f"{stream} state requires bare expert keys")
        mapped = remap_state_dict(
            {f"mixtures.{stream}.{k}": v for k, v in state.items()},
            spec.rename_rules)
        if out.keys() & mapped.keys():
            raise ValueError("Duplicate split checkpoint destination keys")
        out.update(mapped)
    return out


def load_split_initializers(core: nn.Module, spec: SplitCheckpointSpec,
                            video_path: str | Path, action_path: str | Path, *,
                            projection_init_checkpoint: str | Path | None = None
                            ) -> InitializationReport:
    """Validate everything before one strict load; meta cores validate only."""
    video = _keys(_load(video_path), {"format", "dit"}, {"step"},
                  "video checkpoint")
    action = _keys(_load(action_path),
                   {"format", "backbone_state_dict", "meta", "policy"},
                   set(), "action checkpoint")
    if video["format"] != spec.video_format:
        raise ValueError("Unsupported video checkpoint format")
    if action["format"] not in spec.action_formats:
        raise ValueError("Unsupported action checkpoint format")
    step = video.get("step")
    if "step" in video and (type(step) is not int or step < 0):
        raise ValueError("video checkpoint step must be a nonnegative integer")
    _validate_meta(core, spec, action["meta"])
    _validate_policy(spec, action["policy"], step)
    random_targets = _random_targets(core, spec)
    state = _split_to_arch(spec, {"video": video["dit"],
                                  "action": action["backbone_state_dict"]})
    target = core.state_dict()
    backbone = {k: v for k, v in target.items()
                if k not in spec.random_parameter_keys}
    _tensor_shapes(state, backbone, "split backbone")
    meta_flags = {v.is_meta for v in target.values()}
    if len(meta_flags) != 1:
        raise ValueError("core must be entirely meta or entirely materialized")
    validation_only = True in meta_flags
    random_state = (_load_projection_init(core, spec, projection_init_checkpoint)
                    if projection_init_checkpoint else random_targets)
    if not validation_only:
        # Current eager values may be on a training device. They are already
        # validated targets, and must retain their constructor initialization.
        state.update(random_state)
        core.load_state_dict(state, strict=True)
    return InitializationReport(len(video["dit"]),
                                len(action["backbone_state_dict"]),
                                len(random_targets), validation_only)

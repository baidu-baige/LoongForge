# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Write a live VPP2 policy out as a bundle the PhyAI ``vpp2`` plugin loads.

The plugin resolves everything from ``checkpoint_dir``, but it does not
use the single-``model.safetensors`` layout ``write_bundle`` produces.
``VPP2Entry.setup`` (``models/vpp2/main_vpp2.py:111-167``) reads
``config.json`` as a *release manifest* and loads the two experts from
separate files::

    config.json     variants.<variant>.{video_checkpoint, action_checkpoint}
                    shared_assets.wan_model_dir
    video/          the video expert, canonical safetensors
    action.pt       the action expert, plus the config as metadata

So this exporter assembles the layout itself out of the shared
primitives rather than calling :func:`~..export.write_bundle`.

Three details of that layout are forced by the receiving side rather
than chosen here:

* **The video expert is a directory of safetensors.** The plugin copies
  any checkpoint whose keys are not already canonical into a cache
  (``weights_vpp2.py:159-233``), and a 28 GiB copy on first load is
  worth avoiding. Writing canonical names makes
  ``canonical_vpp2_safetensors`` true and the copy disappears. A
  directory covers the sharded and unsharded cases with one spelling,
  because ``find_checkpoint_files`` resolves either.
* **The action expert is a ``.pt``, not safetensors.** With no
  ``VPP2Args.config`` supplied, ``setup`` *refuses* an action checkpoint
  that is a directory or a safetensors file and recovers the config from
  the checkpoint's own metadata instead (``main_vpp2.py:146-151``).
  Carrying ``resolved_config.model`` in the ``.pt`` is what lets
  ``server.yaml`` name nothing but ``checkpoint_dir``.
* **The three frozen towers are referenced, not copied.** umT5, CLIP and
  the Wan VAE are unmodified upstream Wan2.1 artefacts, some 15-20 GiB
  of them, and the plugin wants them under one directory with their
  released filenames -- which is exactly what ``model_id`` already
  points at. ``shared_assets.wan_model_dir`` therefore holds that
  absolute path. The bundle is correspondingly *not* self-contained,
  which is recorded rather than left to be discovered.
"""

from __future__ import annotations

import pathlib
import shutil
from collections.abc import Mapping
from typing import Any

import torch

from ..export import (CAPABILITIES_FILENAME, CONFIG_FILENAME,
                      MANIFEST_FILENAME, Capabilities, ConfigSchema, Drop,
                      ExportError, ExportReport, KeyMap, NativeManifest,
                      Upstream, finalise_config, materialise, prepare_dest,
                      write_json, write_weights)

PLUGIN_NAME = "vpp2"
MODEL_TYPE = "vpp2"

# ``VPP2Args.variant`` defaults to this name (``main_vpp2.py:42``), and
# ``setup`` fails on a variant the manifest does not declare. Writing the
# default means a server YAML needs ``checkpoint_dir`` and nothing else.
# It is the manifest *key*, not a claim about which release this is; the
# checkpoint's own identity lives in the manifest's ``variant`` field.
DEFAULT_VARIANT = "robodojo_joint2b_100k"

VIDEO_SUBDIR = "video"
ACTION_FILENAME = "action.pt"

SUPPORTED_TRAINING_STAGES = frozenset({"action", "joint"})

# The canonical top-level prefixes, i.e. the submodules ``VPP2Model``
# declares (``modeling_vpp2.py:1027-1056``). Every exported key starts
# with one of these, and which file it goes to follows from which.
VIDEO_PREFIX = "video_expert."
ACTION_PREFIXES = ("action_expert.", "proprio_encoder.")

# Aliases of the two experts. ``VPP2`` registers each expert three times
# -- directly, inside ``MoT.mixtures``, and again through ``self.dit =
# self.mot`` (``modules/vpp2.py:103-106``) -- so a live state dict holds
# every expert tensor under three names. Two of the three are dropped.
ALIAS_PREFIXES = ("mot.", "dit.")

# Frozen towers. They are loaded from ``shared_assets.wan_model_dir`` on
# the PhyAI side, so shipping a second copy inside the bundle would be
# both redundant and a different serialisation of the same upstream
# artefact.
TOWER_PREFIXES = ("vae.", "clip_encoder.", "text_encoder.")

# Filenames the plugin expects under ``wan_model_dir``
# (``main_vpp2.py:178-191``). Checked at export time so a mistyped
# ``model_id`` surfaces here rather than at model load.
WAN_ASSET_FILENAMES = (
    "models_t5_umt5-xxl-enc-bf16.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    "Wan2.1_VAE.pth",
)

# CLIP token count of the pinned Wan2.1 image tower: 224/14 = 16, so
# 16*16 patches plus one class token. Only needed when the policy was
# built without the CLIP tower; otherwise it is read off
# ``clip_encoder.visual.pos_embedding`` and this value is cross-checked.
PINNED_IMAGE_TOKENS = 257

# Inlined copies of the field names PhyAI declares
# (``models/vpp2/configuration_vpp2.py``). They are inlined rather than
# reflected over an import because the bundle is the only interface
# between the two repositories. ``PretrainedConfig.from_dict`` filters
# its input to declared names and defaults everything absent, so a
# forgotten field would not raise -- it would run the policy on numbers
# nobody chose. ``tests/embodied/unit/test_vpp2_export.py`` parses the
# upstream dataclasses with ``ast`` and compares both directions.
_VIDEO_FIELDS = frozenset({
    "hidden_dim", "ffn_dim", "text_dim", "freq_dim", "eps", "num_heads",
    "attn_head_dim", "num_layers", "in_dim", "out_dim", "patch_size",
    "text_len", "image_dim", "image_tokens", "condition_channels",
    "qk_norm", "cross_attn_norm", "max_position_embeddings",
    "video_attention_mask_mode", "model_type",
})

_ACTION_FIELDS = frozenset({
    "hidden_dim", "action_dim", "ffn_dim", "text_dim", "freq_dim", "eps",
    "num_heads", "attn_head_dim", "num_layers", "qk_norm",
    "cross_attn_norm", "max_position_embeddings",
})

_TOP_FIELDS = frozenset({
    "video", "action", "proprio_dim", "action_chunk_size",
    "action_visible_video_frames", "action_only_first_frame_fast_path",
    "video_num_train_timesteps", "action_num_train_timesteps",
    "video_infer_shift", "action_infer_shift",
    "vae_temporal_downsample_factor",
})

CONFIG_SCHEMA = ConfigSchema(
    name="",
    fields=_TOP_FIELDS,
    children={
        "video": ConfigSchema(name="video", fields=_VIDEO_FIELDS),
        "action": ConfigSchema(name="action", fields=_ACTION_FIELDS),
    },
)

# Live attributes naming the experimental paths
# ``VPP2Config.from_checkpoint_metadata`` refuses outright
# (``configuration_vpp2.py:159-169``). Checking them here turns a load
# that would die on an unreadable config into an export that says which
# switch is responsible.
_REJECTED_OPTIONS = (
    "use_video_tokens", "joint_denoising", "use_fixed_video_layers",
    "action_clean_first_frame_start_layer",
    "action_clean_first_frame_timestep_cutoff",
    "action_video_timestep_cutoff",
)


def key_map() -> KeyMap:
    """Return the key transform, which only ever drops.

    The two namespaces already agree name for name: ``VPP2Model``
    declares ``video_expert``, ``action_expert`` and ``proprio_encoder``
    under those exact names, and the submodules beneath them carry the
    same spellings on both sides down to ``img_emb.proj.1`` and
    ``time_projection.1``. The one place they differ -- ``ffn.0`` /
    ``ffn.2`` against ``ffn.fc1`` / ``ffn.fc2`` -- is rewritten by the
    plugin's own ``vpp2_weight_remap`` (``modeling_vpp2.py:46-47``), so
    rewriting it here as well would break the load rather than help it.

    What is left to do is remove what must not be written: the two
    module aliases, which would otherwise collide, and the frozen
    towers, which are referenced instead.

    Returns:
        The :class:`~..export.KeyMap` holding the two drops.
    """
    return KeyMap(ops=(
        Drop(prefixes=ALIAS_PREFIXES,
             reason="MoT and the self.dit alias re-register both experts; "
                    "the direct names are the canonical ones"),
        Drop(prefixes=TOWER_PREFIXES,
             reason="frozen towers load from shared_assets.wan_model_dir"),
    ))


def _tensor(state: Mapping[str, torch.Tensor], key: str) -> torch.Tensor:
    """Return one state-dict entry, or say which one was missing.

    Args:
        state: A live ``state_dict()``.
        key: The entry to read.

    Returns:
        The tensor.

    Raises:
        ExportError: The key is absent, which means the live module tree
            is not the one this exporter was written against.
    """
    try:
        return state[key]
    except KeyError:
        raise ExportError(
            f"the live model has no {key!r}; this is not the VPP2 module "
            f"tree export_vpp2 was written against"
        ) from None


def probe_model(model: torch.nn.Module) -> dict[str, Any]:
    """Read off the live policy what its config does not carry.

    Five of the plugin's fields have no counterpart in
    ``VPP2ModelConfig``: the CLIP geometry (``image_dim``,
    ``image_tokens``), the RoPE table length
    (``max_position_embeddings``), the VAE's temporal stride, and
    whether the attention norms exist at all. All five are properties of
    the built module rather than of the config, so they are measured
    instead of assumed -- a pinned constant would be a guess that no
    longer held the moment the backbone changed.

    Args:
        model: A live ``VPP2Model``.

    Returns:
        A flat mapping consumed by :func:`translate_config` and
        :func:`_variant`.

    Raises:
        ExportError: The model does not expose the VPP2 module tree, or
            it has no action expert to export.
    """
    if getattr(model, "action_expert", None) is None:
        raise ExportError(
            "the policy has no action expert; a video-only bundle has "
            "no action checkpoint for the plugin to recover its config "
            "from, so it cannot be exported"
        )
    state = model.state_dict()
    video_block = f"{VIDEO_PREFIX}blocks.0."
    action_block = "action_expert.blocks.0."

    # ``qk_norm`` and ``cross_attn_norm`` are not stored anywhere; on
    # both sides they decide whether parameters exist. Presence is
    # therefore the measurement, not a proxy for it.
    probe: dict[str, Any] = {
        "image_dim": int(
            _tensor(state, f"{VIDEO_PREFIX}img_emb.proj.1.weight").shape[0]),
        "vae_temporal_downsample_factor": int(
            model.vae.temporal_downsample_factor),
        "video_qk_norm": f"{video_block}self_attn.norm_q.weight" in state,
        "video_cross_attn_norm": f"{video_block}norm3.weight" in state,
        "action_qk_norm": f"{action_block}self_attn.norm_q.weight" in state,
        "action_cross_attn_norm": f"{action_block}norm3.weight" in state,
        "video_num_layers": len(model.video_expert.blocks),
        "action_num_layers": len(model.action_expert.blocks),
        "video_hidden_dim": int(
            _tensor(state, f"{VIDEO_PREFIX}patch_embedding.weight").shape[0]),
        "action_hidden_dim": int(
            _tensor(state, "action_expert.action_encoder.weight").shape[0]),
        "action_dim": int(
            _tensor(state, "action_expert.action_encoder.weight").shape[1]),
    }

    # The RoPE tables are precomputed to exactly the length the plugin
    # then refuses to exceed (``modeling_vpp2.py:721,923``), so the two
    # are the same number and the video expert's table is its source.
    # The video expert splits its table over three axes; the action
    # expert keeps one.
    probe["max_position_embeddings"] = int(model.video_expert.freqs[0].shape[0])
    probe["action_max_position_embeddings"] = int(
        model.action_expert.freqs.shape[0])

    clip_pos = state.get("clip_encoder.visual.pos_embedding")
    probe["image_tokens"] = (PINNED_IMAGE_TOKENS if clip_pos is None
                             else int(clip_pos.shape[1]))
    probe["image_tokens_probed"] = clip_pos is not None
    return probe


def _video(model_cfg: Any, probe: Mapping[str, Any]) -> dict[str, object]:
    """Render the ``video`` sub-config.

    Args:
        model_cfg: A ``VPP2ModelConfig``.
        probe: :func:`probe_model` output.

    Returns:
        Every field :class:`VPP2VideoConfig` declares.
    """
    dit = model_cfg.video_dit_config
    in_dim = int(dit["in_dim"])
    out_dim = int(dit["out_dim"])
    return {
        "hidden_dim": int(dit["hidden_dim"]),
        "ffn_dim": int(dit["ffn_dim"]),
        "text_dim": int(dit["text_dim"]),
        "freq_dim": int(dit["freq_dim"]),
        "eps": float(dit["eps"]),
        "num_heads": int(dit["num_heads"]),
        "attn_head_dim": int(dit["attn_head_dim"]),
        "num_layers": int(dit["num_layers"]),
        "in_dim": in_dim,
        "out_dim": out_dim,
        "patch_size": tuple(int(p) for p in dit["patch_size"]),
        "text_len": int(dit["text_len"]),
        "image_dim": probe["image_dim"],
        "image_tokens": probe["image_tokens"],
        # Wan's conditioning occupies whatever the latent channels do
        # not; the plugin asserts both that identity and that the
        # remainder is the latent width plus four mask channels, so
        # deriving it keeps one number instead of two that can disagree.
        "condition_channels": in_dim - out_dim,
        "qk_norm": probe["video_qk_norm"],
        "cross_attn_norm": probe["video_cross_attn_norm"],
        "max_position_embeddings": probe["max_position_embeddings"],
        "video_attention_mask_mode": str(dit["video_attention_mask_mode"]),
        "model_type": str(dit["model_type"]),
    }


def _action(model_cfg: Any, probe: Mapping[str, Any]) -> dict[str, object]:
    """Render the ``action`` sub-config.

    Args:
        model_cfg: A ``VPP2ModelConfig``.
        probe: :func:`probe_model` output.

    Returns:
        Every field :class:`VPP2ActionConfig` declares.
    """
    dit = model_cfg.action_dit_config
    return {
        "hidden_dim": int(dit["hidden_dim"]),
        "action_dim": int(dit["action_dim"]),
        "ffn_dim": int(dit["ffn_dim"]),
        "text_dim": int(dit["text_dim"]),
        "freq_dim": int(dit["freq_dim"]),
        "eps": float(dit["eps"]),
        "num_heads": int(dit["num_heads"]),
        "attn_head_dim": int(dit["attn_head_dim"]),
        "num_layers": int(dit["num_layers"]),
        "qk_norm": probe["action_qk_norm"],
        "cross_attn_norm": probe["action_cross_attn_norm"],
        "max_position_embeddings": probe["action_max_position_embeddings"],
    }


def translate_config(model_cfg: Any, *,
                     probe: Mapping[str, Any],
                     ) -> dict[str, object]:
    """Render the plugin's nested ``VPP2Config`` payload.

    Args:
        model_cfg: A ``VPP2ModelConfig``.
        probe: :func:`probe_model` output. Required, because five of the
            fields have no source in the config.

    Returns:
        The validated, JSON-ready payload. It is written into the action
        checkpoint's metadata, not into ``config.json``, which the
        plugin reserves for the release manifest.

    Raises:
        ConfigBridgeError: A declared field was not written, or a
            written key is not declared.
    """
    payload: dict[str, object] = {
        "video": _video(model_cfg, probe),
        "action": _action(model_cfg, probe),
        "proprio_dim": (None if model_cfg.proprio_dim is None
                        else int(model_cfg.proprio_dim)),
        "action_chunk_size": int(model_cfg.action_chunk_size),
        "action_visible_video_frames": int(
            model_cfg.action_visible_video_frames),
        "action_only_first_frame_fast_path": bool(
            model_cfg.action_only_first_frame_fast_path),
        "video_num_train_timesteps": int(
            model_cfg.video_scheduler["num_train_timesteps"]),
        "action_num_train_timesteps": int(
            model_cfg.action_scheduler["num_train_timesteps"]),
        "video_infer_shift": float(model_cfg.video_scheduler["infer_shift"]),
        "action_infer_shift": float(model_cfg.action_scheduler["infer_shift"]),
        "vae_temporal_downsample_factor": probe[
            "vae_temporal_downsample_factor"],
    }
    return finalise_config(CONFIG_SCHEMA, payload)


def _variant(model_cfg: Any, probe: Mapping[str, Any]) -> dict[str, object]:
    """Fingerprint what the two sides would otherwise default apart on.

    Six values differ between a LoongForge VPP2 policy and the plugin's
    own defaults -- the proprio width, the visible-frame count, the
    fast-path switch, the action expert's residual width, the action
    width, and the action shift. Each is written explicitly into the
    config, so none of them can silently take a default; recording them
    here is what lets a reader tell two bundles apart without opening
    the checkpoint.

    Args:
        model_cfg: A ``VPP2ModelConfig``.
        probe: :func:`probe_model` output.

    Returns:
        Scalars for the manifest.
    """
    return {
        "training_stage": str(model_cfg.training_stage),
        "dtype": str(model_cfg.dtype),
        "loongforge_action_horizon": int(model_cfg.action_horizon),
        "proprio_dim": (0 if model_cfg.proprio_dim is None
                        else int(model_cfg.proprio_dim)),
        "action_visible_video_frames": int(
            model_cfg.action_visible_video_frames),
        "action_only_first_frame_fast_path": bool(
            model_cfg.action_only_first_frame_fast_path),
        "action_hidden_dim": probe["action_hidden_dim"],
        "action_dim": probe["action_dim"],
        "action_infer_shift": float(model_cfg.action_scheduler["infer_shift"]),
        "video_num_layers": probe["video_num_layers"],
        "video_hidden_dim": probe["video_hidden_dim"],
    }


def _split(tensors: Mapping[str, torch.Tensor],
           ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor],
                      tuple[str, ...]]:
    """Sort canonical keys into the plugin's two checkpoints.

    Args:
        tensors: Canonical-name tensors, after the key transform.

    Returns:
        The video group, the action group, and any key belonging to
        neither. The third element is returned rather than raised on, so
        that the report names the stray keys before the write refuses.
    """
    video: dict[str, torch.Tensor] = {}
    action: dict[str, torch.Tensor] = {}
    stray: list[str] = []
    for key in sorted(tensors):
        if key.startswith(VIDEO_PREFIX):
            video[key] = tensors[key]
        elif key.startswith(ACTION_PREFIXES):
            action[key] = tensors[key]
        else:
            stray.append(key)
    return video, action, tuple(stray)


def _write_video(dest: pathlib.Path,
                 tensors: Mapping[str, torch.Tensor],
                 max_shard_bytes: int | None) -> tuple[str, ...]:
    """Write the video expert as its own checkpoint directory.

    The directory is cleared first. Reusing one would leave shards from
    a previous export behind, and the plugin's resolver globs
    ``*.safetensors`` when no index names them, so a stale shard would
    be loaded as part of the new checkpoint.

    Args:
        dest: Bundle directory, already prepared.
        tensors: Materialised video tensors.
        max_shard_bytes: Soft per-shard cap; ``None`` writes one file.

    Returns:
        The written names, relative to the bundle.
    """
    folder = dest / VIDEO_SUBDIR
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    return tuple(f"{VIDEO_SUBDIR}/{name}"
                 for name in write_weights(folder, tensors, max_shard_bytes))


def _write_action(dest: pathlib.Path,
                  tensors: Mapping[str, torch.Tensor],
                  config: Mapping[str, object]) -> str:
    """Write the action expert with the config alongside it.

    The layout is the one ``from_checkpoint_metadata`` reads: the config
    under ``resolved_config.model``, the tensors flat beside it. The
    plugin's tensor reader skips every non-tensor value, and its config
    reader skips every tensor, so the two coexist in one mapping.

    Only plain containers and tensors are written, because the plugin
    loads this file with ``weights_only=True``.

    Args:
        dest: Bundle directory, already prepared.
        tensors: Materialised action and proprio tensors.
        config: :func:`translate_config` output.

    Returns:
        The written name, relative to the bundle.
    """
    payload: dict[str, object] = {"resolved_config": {"model": dict(config)}}
    payload.update(tensors)
    torch.save(payload, dest / ACTION_FILENAME)
    return ACTION_FILENAME


def _release_manifest(variant: str, assets: pathlib.Path,
                      ) -> dict[str, object]:
    """Render ``config.json``: what ``setup`` resolves paths from.

    Args:
        variant: Key under ``variants``.
        assets: Directory holding the three Wan towers.

    Returns:
        The release manifest.
    """
    return {
        "variants": {
            variant: {
                "video_checkpoint": VIDEO_SUBDIR,
                "action_checkpoint": ACTION_FILENAME,
            },
        },
        # Absolute, and left absolute: ``setup`` joins this onto the
        # bundle directory, and joining an absolute path discards the
        # left side, which is the behaviour being relied on here.
        "shared_assets": {"wan_model_dir": str(assets)},
    }


def export(model: torch.nn.Module,
           model_cfg: Any,
           dest: str,
           *,
           variant: str = DEFAULT_VARIANT,
           variant_probe: Mapping[str, Any] | None = None,
           upstream: tuple[Upstream, ...] = (),
           max_shard_bytes: int | None = None,
           overwrite: bool = False) -> ExportReport:
    """Write a bundle the ``vpp2`` plugin can load from ``checkpoint_dir``.

    Args:
        model: A live ``VPP2Model``.
        model_cfg: Its ``VPP2ModelConfig``.
        dest: Bundle directory. Created if absent.
        variant: Key to declare under ``variants``. The default matches
            ``VPP2Args.variant``, so a server YAML needs no ``variant``.
        variant_probe: Override for :func:`probe_model`, so that a test
            can exercise the config path without a real backbone.
        upstream: Pinned pretrained artefacts. Empty is allowed but
            recorded as an unmet gate rather than ignored, because the
            revisions are not knowable from a path-only config.
        max_shard_bytes: Soft per-shard cap for the video expert;
            ``None`` writes one file.
        overwrite: Whether an existing bundle may be replaced.

    Returns:
        The :class:`~..export.ExportReport` that was written.

    Raises:
        ExportError: A required gate failed, or a deferred one did. The
            report is not written in that case, by design: a bundle on
            disk without a passing report would be indistinguishable
            from a good one at load time.
    """
    probe = (dict(variant_probe) if variant_probe is not None
             else probe_model(model))
    transform = key_map()
    report = ExportReport(model_type=MODEL_TYPE, plugin=PLUGIN_NAME,
                          key_ops=transform.describe())

    report.require(
        "G3_training_stage_supported",
        model_cfg.training_stage in SUPPORTED_TRAINING_STAGES,
        f"training_stage={model_cfg.training_stage!r}, supported="
        f"{sorted(SUPPORTED_TRAINING_STAGES)}",
    )
    enabled = [name for name in _REJECTED_OPTIONS if getattr(model, name, None)]
    report.require(
        "G3_no_experimental_options",
        not enabled,
        f"the plugin refuses a checkpoint built with {enabled}"
        if enabled else "none of the refused switches is on",
    )
    # The plugin builds both experts from one attention geometry and
    # raises when they disagree (``configuration_vpp2.py:173-180``).
    # Saying so here names the two numbers; saying so there does not.
    video_cfg = model_cfg.video_dit_config
    action_cfg = model_cfg.action_dit_config
    shared = [key for key in ("num_heads", "attn_head_dim", "num_layers",
                              "text_dim")
              if int(video_cfg[key]) != int(action_cfg[key])]
    report.require(
        "G3_experts_share_attention_geometry",
        not shared,
        "; ".join(f"{key}: video={video_cfg[key]!r} action={action_cfg[key]!r}"
                  for key in shared)
        if shared else "heads, head dim, depth and text width all agree",
    )

    # The config is what the plugin rebuilds the experts from, so a
    # config that no longer describes the module it was exported
    # alongside would load without complaint and then mismatch on the
    # weights. Comparing the two here says which number drifted.
    measured = {
        "video.num_layers": (int(video_cfg["num_layers"]),
                             probe["video_num_layers"]),
        "video.hidden_dim": (int(video_cfg["hidden_dim"]),
                             probe["video_hidden_dim"]),
        "action.num_layers": (int(action_cfg["num_layers"]),
                              probe["action_num_layers"]),
        "action.hidden_dim": (int(action_cfg["hidden_dim"]),
                              probe["action_hidden_dim"]),
        "action.action_dim": (int(action_cfg["action_dim"]),
                              probe["action_dim"]),
    }
    disagreed = {name: pair for name, pair in measured.items()
                 if pair[0] != pair[1]}
    report.record(
        "G3_config_describes_the_built_model",
        not disagreed,
        "; ".join(f"{name}: config={cfg}, model={live}"
                  for name, (cfg, live) in sorted(disagreed.items()))
        if disagreed else f"{len(measured)} geometry fields agree",
    )

    config = translate_config(model_cfg, probe=probe)
    report.config_fields = len(config)

    result = transform.apply_state_dict(model.state_dict())
    report.source_keys = len(result.tensors) + len(result.dropped)
    report.dropped_keys = result.dropped
    report.fanned_out = dict(result.fanned_out)
    video_tensors, action_tensors, stray = _split(result.tensors)

    report.record(
        "G3_every_key_is_canonical",
        not stray and not result.renamed and not result.fanned_out,
        f"{len(stray)} key(s) outside the plugin's three submodules: "
        f"{list(stray[:5])}" if stray else
        f"{len(video_tensors)} video and {len(action_tensors)} action key(s), "
        f"all written under the names the plugin declares",
    )
    report.record(
        "G3_both_experts_present",
        bool(video_tensors) and bool(action_tensors),
        f"{len(video_tensors)} video and {len(action_tensors)} action "
        f"key(s); the plugin loads one checkpoint per expert and recovers "
        f"its config from the action one, so neither may be empty",
    )

    assets = pathlib.Path(model_cfg.model_id).expanduser()
    missing = [name for name in WAN_ASSET_FILENAMES
               if not (assets / name).is_file()]
    report.advise(
        "wan_shared_assets_present",
        assets.is_dir() and not missing,
        f"{assets} is missing {missing}" if missing else
        f"all three Wan towers found under {assets}",
    )
    report.advise("G8_upstream_pinned", bool(upstream),
                  f"{len(upstream)} artefact(s) pinned")
    if not probe.get("image_tokens_probed", True):
        report.advise(
            "clip_geometry_measured", False,
            f"the policy carries no CLIP tower, so image_tokens falls back "
            f"to the pinned {PINNED_IMAGE_TOKENS}",
        )

    report.variant = _variant(model_cfg, probe)
    if report.failed:
        raise ExportError(
            f"refusing to write a bundle with failed blocking gates: "
            f"{list(report.failed)}"
        )

    path = prepare_dest(dest, overwrite)
    video_files = _write_video(path, materialise(video_tensors),
                               max_shard_bytes)
    action_file = _write_action(path, materialise(action_tensors), config)
    write_json(path / CONFIG_FILENAME, _release_manifest(variant, assets))
    manifest = NativeManifest(
        model_type=MODEL_TYPE, plugin=PLUGIN_NAME, variant=report.variant,
        upstream=tuple(upstream),
        entry_args={"variant": variant, "load_encoders": True,
                    "dtype": str(model_cfg.dtype)},
        weight_files=(*video_files, action_file),
    )
    write_json(path / MANIFEST_FILENAME, manifest.to_dict())
    write_json(path / CAPABILITIES_FILENAME, Capabilities(
        level="EXACT",
        notes=("the three Wan towers are referenced through "
               "shared_assets.wan_model_dir, not copied, so the bundle is "
               "not self-contained",),
    ).to_dict())
    report.dest = str(path)
    report.written_keys = len(video_tensors) + len(action_tensors)
    write_json(report.path(path), report.to_dict())
    return report

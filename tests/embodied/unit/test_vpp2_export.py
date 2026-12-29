# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The VPP2 exporter's inlined PhyAI field list, and the layout it writes.

Two things are checked here, and the first is the reason the second
exists.

``PretrainedConfig.from_dict`` filters its input down to declared field
names and every field carries a default
(``models/configuration.py:97-134``), so a geometry key the exporter
forgot or misspelled does not fail the load -- it silently takes the
default, and the policy runs on numbers nobody chose. ``export_vpp2``
answers that by writing every field explicitly from an inlined copy of
the names PhyAI declares, which only holds for as long as the copy
stays in sync. Keeping it so is what this file is for.

Nothing here imports PhyAI. Neither repository imports the other, so
the upstream dataclasses are read with ``ast``. Reading a class body is
exact rather than approximate: ``PretrainedConfig`` declares no
dataclass fields of its own (``nested_sources`` is a ``ClassVar``,
which ``fields()`` does not collect) and the three VPP2 config classes
inherit it directly, so the annotated assignments in a class body *are*
that class's field list.

Only the comparison cases need a PhyAI checkout, so only they are
skipped without one. The rest -- the key transform, the gate
severities, and an end-to-end export onto a fake module tree -- run
anywhere, because a file that skips wholesale reports nothing at all on
the machines that have no PhyAI source.
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import safe_open

from loongforge.models.embodied.export import ExportError
from loongforge.models.embodied.vpp2 import export_vpp2


def _phyai_root() -> pathlib.Path:
    """Return the directory that should hold the ``phyai`` package.

    ``$PHYAI_SOURCE_ROOT`` wins outright, so a checkout elsewhere needs
    no edit here and a typo in it surfaces as a skip naming the path
    rather than as a silent fall-through to some other tree. Without it
    the sibling ``phyai/`` tree of the usual working copy is tried,
    which nests the package two levels down.
    """
    env = os.environ.get("PHYAI_SOURCE_ROOT")
    if env:
        return pathlib.Path(env)
    return (pathlib.Path(__file__).resolve().parents[3].parent / "phyai"
            / "phyai" / "src")


_ROOT = _phyai_root()
_SOURCE = _ROOT / "phyai" / "models" / "vpp2" / "configuration_vpp2.py"
_NO_PHYAI = pytest.mark.skipif(
    not _SOURCE.is_file(),
    reason=f"no phyai configuration_vpp2.py under {_ROOT}; point "
           f"$PHYAI_SOURCE_ROOT at the directory holding the package",
)

# Schema node name to upstream class name; the empty string is the root.
CLASSES = {"": "VPP2Config",
           "video": "VPP2VideoConfig",
           "action": "VPP2ActionConfig"}


def _class_def(tree: ast.Module, cls: str,
               path: pathlib.Path) -> ast.ClassDef:
    """Return one top-level class, or say which file was searched.

    Only the top level is searched, because a config dataclass nested
    inside a function or another class would not be importable as
    ``phyai.models.vpp2.configuration_vpp2.<cls>`` either.

    Args:
        tree: A parsed module.
        cls: Class name.
        path: Path the tree came from, used in the message.

    Returns:
        The class definition node.

    Raises:
        LookupError: No such top-level class.
    """
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return node
    raise LookupError(f"{cls} is not declared at the top level of {path}")


def _is_class_var(annotation: ast.expr) -> bool:
    """Say whether an annotation is a ``ClassVar``, which is not a field.

    ``PretrainedConfig.nested_sources`` is the live example;
    ``dataclasses.fields`` skips it and so must this.

    Args:
        annotation: The annotation expression.

    Returns:
        Whether the outermost name is ``ClassVar``.
    """
    head = annotation.value if isinstance(annotation,
                                          ast.Subscript) else annotation
    if isinstance(head, ast.Attribute):
        return head.attr == "ClassVar"
    return isinstance(head, ast.Name) and head.id == "ClassVar"


def _annotated(node: ast.ClassDef) -> list[ast.AnnAssign]:
    """Return the class body's annotated assignments to plain names.

    Args:
        node: A class definition.

    Returns:
        The statements, in source order.
    """
    return [stmt for stmt in node.body
            if isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and not stmt.target.id.startswith("_")
            and not _is_class_var(stmt.annotation)]


def declared_fields(path: pathlib.Path, cls: str) -> frozenset[str]:
    """Return one upstream dataclass's field names.

    Args:
        path: PhyAI config module.
        cls: Class name.

    Returns:
        The declared field names.

    Raises:
        LookupError: No such top-level class.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    return frozenset(stmt.target.id
                     for stmt in _annotated(_class_def(tree, cls, path)))


def nested_fields(path: pathlib.Path, cls: str) -> frozenset[str]:
    """Return the field names whose type is a sibling config class.

    These are the fields ``from_dict`` rebuilds recursively from a
    nested dict, which is why a flat payload would leave them at their
    defaults.

    Args:
        path: PhyAI config module.
        cls: Class name.

    Returns:
        The sub-config field names.

    Raises:
        LookupError: No such top-level class.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    siblings = {node.name for node in tree.body
                if isinstance(node, ast.ClassDef)}
    return frozenset(stmt.target.id
                     for stmt in _annotated(_class_def(tree, cls, path))
                     if isinstance(stmt.annotation, ast.Name)
                     and stmt.annotation.id in siblings)


def _node(name: str):
    """Return one schema node by name; the empty string is the root."""
    schema = export_vpp2.CONFIG_SCHEMA
    return schema if not name else schema.children[name]


@_NO_PHYAI
@pytest.mark.parametrize("node", sorted(CLASSES),
                         ids=lambda n: n or "root")
def test_the_inlined_field_list_matches_the_upstream_dataclass(node):
    """One case per dataclass, so a failure names which one drifted.

    Both directions matter. A field upstream declares but the exporter
    omits is the silent-default failure; a field the exporter would
    write but upstream no longer declares is dropped by ``from_dict``,
    which is the same failure with the blame reversed.
    """
    cls = CLASSES[node]
    mine = _node(node).fields
    theirs = declared_fields(_SOURCE, cls)
    assert theirs, f"{cls} parsed as having no fields at all"
    assert mine == theirs, (
        f"{cls}: upstream declares and the exporter lacks "
        f"{sorted(theirs - mine)}; the exporter writes and upstream "
        f"lacks {sorted(mine - theirs)}")


@_NO_PHYAI
def test_the_schema_nests_exactly_what_upstream_rebuilds():
    """The nesting is not cosmetic, so it is checked against upstream too.

    ``from_dict`` only recurses into a field whose default is itself a
    config, so a child the schema flattened would load as all-defaults
    and a child the schema invented would be dropped whole.
    """
    children = set(export_vpp2.CONFIG_SCHEMA.children)
    assert children == nested_fields(_SOURCE, CLASSES[""])
    assert children == set(CLASSES) - {""}


# A reader that quietly returned nothing would pass every comparison
# above, so it is handed a class body holding one of each thing it has
# to skip: a ``ClassVar``, a private name, and a bare assignment.
_SNIPPET = """
from typing import ClassVar


class Inner:
    a: int = 1


class Outer:
    nested_sources: ClassVar[dict] = {}
    inner: Inner = field(default_factory=Inner)
    b: int = 2
    _hidden: int = 3
    c = 4
"""


def test_the_field_reader_skips_class_vars_private_and_bare_names(tmp_path):
    """Check the checker, and pin the sub-config rule it infers from a type."""
    path = tmp_path / "configuration_fake.py"
    path.write_text(_SNIPPET, encoding="utf-8")
    assert declared_fields(path, "Outer") == {"inner", "b"}
    assert nested_fields(path, "Outer") == {"inner"}
    assert not nested_fields(path, "Inner")
    with pytest.raises(LookupError, match="Missing"):
        declared_fields(path, "Missing")


# A state dict shaped like a live ``VPP2Model``'s, two blocks deep
# instead of forty. Every tensor the exporter probes is present with a
# real shape; everything else is a scalar, because only the names and
# the routing are under test.
_VIDEO_HIDDEN = 8
_ACTION_HIDDEN = 4
_ACTION_DIM = 7
_IMAGE_DIM = 6
_IMAGE_TOKENS = 257
_LAYERS = 2


def _expert_keys() -> tuple[list[str], list[str]]:
    """Return the video and action key names, without their aliases."""
    video = ["video_expert.patch_embedding.weight",
             "video_expert.img_emb.proj.1.weight",
             "video_expert.head.weight"]
    action = ["action_expert.action_encoder.weight",
              "action_expert.head.weight"]
    for index in range(_LAYERS):
        video += [f"video_expert.blocks.{index}.self_attn.norm_q.weight",
                  f"video_expert.blocks.{index}.norm3.weight",
                  f"video_expert.blocks.{index}.ffn.0.weight"]
        # No ``norm3`` on the action side: its cross-attention norm has
        # no affine parameters, which is how cross_attn_norm is read.
        action += [f"action_expert.blocks.{index}.self_attn.norm_q.weight",
                   f"action_expert.blocks.{index}.ffn.0.weight"]
    return video, action


def _state_dict() -> dict[str, torch.Tensor]:
    """Return the fake live state dict, aliases and frozen towers included."""
    shaped = {
        "video_expert.patch_embedding.weight": torch.zeros(_VIDEO_HIDDEN, 2),
        "video_expert.img_emb.proj.1.weight": torch.zeros(_IMAGE_DIM,
                                                          _IMAGE_DIM),
        "action_expert.action_encoder.weight": torch.zeros(_ACTION_HIDDEN,
                                                           _ACTION_DIM),
    }
    video, action = _expert_keys()
    state = {name: shaped.get(name, torch.zeros(2))
             for name in (*video, *action)}
    state["proprio_encoder.weight"] = torch.zeros(2)
    # ``MoT.mixtures`` and the ``self.dit`` alias re-register both
    # experts, so each tensor appears three times in a live state dict.
    for name in (*video, *action):
        expert, rest = name.split(".", 1)
        inner = "video" if expert == "video_expert" else "action"
        state[f"mot.mixtures.{inner}.{rest}"] = state[name]
        state[f"dit.mixtures.{inner}.{rest}"] = state[name]
    state["vae.encoder.weight"] = torch.zeros(2)
    state["clip_encoder.visual.pos_embedding"] = torch.zeros(
        1, _IMAGE_TOKENS, _IMAGE_DIM)
    return state


def _model() -> SimpleNamespace:
    """Return a fake policy exposing what :func:`probe_model` reads."""
    state = _state_dict()
    blocks = [object()] * _LAYERS
    return SimpleNamespace(
        state_dict=lambda: state,
        video_expert=SimpleNamespace(blocks=blocks,
                                     freqs=(torch.zeros(1024, 22),)),
        action_expert=SimpleNamespace(blocks=blocks,
                                      freqs=torch.zeros(1024, 64)),
        vae=SimpleNamespace(temporal_downsample_factor=4),
    )


def _model_cfg(**overrides) -> SimpleNamespace:
    """Return a fake ``VPP2ModelConfig`` matching :func:`_model`."""
    base = dict(
        model_type="vpp2",
        training_stage="action",
        model_id="/nonexistent/wan21-assets",
        dtype="bfloat16",
        proprio_dim=8,
        action_horizon=32,
        action_chunk_size=1,
        action_visible_video_frames=3,
        action_only_first_frame_fast_path=True,
        video_dit_config={
            "model_type": "i2v", "patch_size": [1, 2, 2], "text_len": 512,
            "in_dim": 36, "out_dim": 16, "hidden_dim": _VIDEO_HIDDEN,
            "ffn_dim": 16, "freq_dim": 256, "text_dim": 4096,
            "num_heads": 2, "attn_head_dim": 128, "num_layers": _LAYERS,
            "eps": 1e-6, "qk_norm": True, "cross_attn_norm": True,
            "video_attention_mask_mode": "bidirectional",
        },
        action_dit_config={
            "action_dim": _ACTION_DIM, "hidden_dim": _ACTION_HIDDEN,
            "ffn_dim": 8, "num_layers": _LAYERS, "num_heads": 2,
            "attn_head_dim": 128, "text_dim": 4096, "freq_dim": 256,
            "eps": 1e-6,
        },
        video_scheduler={"infer_shift": 3.0, "num_train_timesteps": 1000},
        action_scheduler={"infer_shift": 5.0, "num_train_timesteps": 1000},
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _export(dest, **kwargs):
    """Run the exporter over the fake model."""
    return export_vpp2.export(_model(), _model_cfg(), str(dest), **kwargs)


def test_the_key_transform_drops_the_aliases_and_the_frozen_towers():
    """Three copies of each expert go in; one canonical copy comes out."""
    result = export_vpp2.key_map().apply_state_dict(_state_dict())
    video, action = _expert_keys()
    assert set(result.tensors) == {*video, *action, "proprio_encoder.weight"}
    assert not result.renamed, "the two namespaces agree name for name"
    assert not result.fanned_out
    assert any(key.startswith("mot.") for key in result.dropped)
    assert any(key.startswith("vae.") for key in result.dropped)


def test_the_probe_measures_what_the_config_cannot_say():
    """The five fields with no counterpart in ``VPP2ModelConfig``.

    ``qk_norm`` and ``cross_attn_norm`` decide whether parameters exist
    on both sides, so parameter presence is the measurement itself --
    and the two experts disagree on the cross-attention norm, which is
    exactly the case a single pinned constant would get wrong.
    """
    probe = export_vpp2.probe_model(_model())
    assert probe["image_dim"] == _IMAGE_DIM
    assert probe["image_tokens"] == _IMAGE_TOKENS
    assert probe["image_tokens_probed"] is True
    assert probe["max_position_embeddings"] == 1024
    assert probe["vae_temporal_downsample_factor"] == 4
    assert probe["video_qk_norm"] and probe["video_cross_attn_norm"]
    assert probe["action_qk_norm"] and not probe["action_cross_attn_norm"]


def test_a_policy_without_an_action_expert_cannot_be_exported():
    """The action checkpoint is where the plugin recovers its config."""
    model = _model()
    model.action_expert = None
    with pytest.raises(ExportError, match="no action expert"):
        export_vpp2.probe_model(model)


def test_the_config_covers_every_field_and_derives_the_rest():
    """Explicit coverage is the point; two values are derived, not copied."""
    config = export_vpp2.translate_config(
        _model_cfg(), probe=export_vpp2.probe_model(_model()))
    assert config.keys() == export_vpp2.CONFIG_SCHEMA.fields
    assert config["video"].keys() == _node("video").fields
    assert config["action"].keys() == _node("action").fields
    # Wan's conditioning is whatever the latent channels are not.
    assert config["video"]["condition_channels"] == 36 - 16
    assert config["video"]["patch_size"] == [1, 2, 2], "tuples become lists"
    assert config["action"]["cross_attn_norm"] is False


def test_the_bundle_is_the_layout_the_plugin_resolves(tmp_path):
    """``checkpoint_dir`` plus the default variant has to be enough.

    ``setup`` reads ``config.json`` as a release manifest, resolves both
    checkpoints from the named variant, and joins ``wan_model_dir`` onto
    the bundle -- which an absolute path discards.
    """
    dest = tmp_path / "bundle"
    report = _export(dest)
    assert report.failed == ()

    manifest = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    variant = manifest["variants"][export_vpp2.DEFAULT_VARIANT]
    assert (dest / variant["video_checkpoint"]).is_dir()
    assert (dest / variant["action_checkpoint"]).is_file()
    assert manifest["shared_assets"]["wan_model_dir"].startswith("/")
    for name in ("arch_manifest.json", "capabilities.json",
                 "export_report.json"):
        assert (dest / name).is_file(), name


def test_the_video_checkpoint_carries_only_canonical_names(tmp_path):
    """Canonical names are what spare the plugin a full cache copy."""
    dest = tmp_path / "bundle"
    _export(dest)
    with safe_open(str(dest / "video" / "model.safetensors"),
                   framework="pt") as handle:
        names = set(handle.keys())
    assert names == set(_expert_keys()[0])


def test_the_action_checkpoint_carries_the_config_beside_its_tensors(tmp_path):
    """``from_checkpoint_metadata`` reads one, the tensor reader the other.

    The plugin loads this file with ``weights_only=True``, so the
    assertion is that it reads back under that restriction at all.
    """
    dest = tmp_path / "bundle"
    _export(dest)
    payload = torch.load(dest / "action.pt", weights_only=True,
                         map_location="cpu")
    config = payload["resolved_config"]["model"]
    assert config.keys() == export_vpp2.CONFIG_SCHEMA.fields
    tensors = {name for name, value in payload.items()
               if isinstance(value, torch.Tensor)}
    assert tensors == {*_expert_keys()[1], "proprio_encoder.weight"}


def test_a_sharded_video_expert_is_written_with_an_index(tmp_path):
    """The sharded path, which the plugin resolves through the index."""
    dest = tmp_path / "bundle"
    _export(dest, max_shard_bytes=64)
    folder = dest / "video"
    index = folder / "model.safetensors.index.json"
    assert index.is_file()
    weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    assert set(weight_map) == set(_expert_keys()[0])
    assert len(set(weight_map.values())) > 1, "expected more than one shard"


def test_an_unpinned_upstream_is_recorded_without_blocking(tmp_path):
    """The default call path: nothing pinned, no asset directory present."""
    report = _export(tmp_path / "bundle")
    assert report.failed == ()
    assert set(report.unmet) == {"G8_upstream_pinned",
                                 "wan_shared_assets_present"}
    video, action = _expert_keys()
    written = len(video) + len(action) + 1  # the proprio projection
    assert report.written_keys == written
    # Two aliases per expert tensor, plus the VAE and the CLIP tower.
    assert len(report.dropped_keys) == 2 * (len(video) + len(action)) + 2


def test_an_unsupported_training_stage_raises_before_anything_is_written(
        tmp_path):
    """``require`` fails at its call site, so the directory stays absent."""
    dest = tmp_path / "bundle"
    with pytest.raises(ExportError, match="G3_training_stage_supported"):
        export_vpp2.export(_model(), _model_cfg(training_stage="video"),
                           str(dest))
    assert not dest.exists()


def test_experts_that_disagree_on_attention_geometry_are_refused(tmp_path):
    """The plugin builds both experts from one geometry and raises if not."""
    cfg = _model_cfg()
    cfg.action_dit_config = {**cfg.action_dit_config, "num_heads": 3}
    with pytest.raises(ExportError, match="num_heads"):
        export_vpp2.export(_model(), cfg, str(tmp_path / "bundle"))


def test_a_config_that_no_longer_describes_the_model_blocks_the_write(
        tmp_path):
    """A deferred gate: recorded at its call site, refused at the write."""
    cfg = _model_cfg()
    cfg.video_dit_config = {**cfg.video_dit_config, "hidden_dim": 999}
    cfg.action_dit_config = {**cfg.action_dit_config, "num_layers": _LAYERS}
    dest = tmp_path / "bundle"
    with pytest.raises(ExportError, match="blocking gates"):
        export_vpp2.export(_model(), cfg, str(dest))
    assert not dest.exists()


def test_a_second_export_needs_overwrite(tmp_path):
    """A half-replaced bundle is worse than a refusal."""
    dest = tmp_path / "bundle"
    _export(dest)
    with pytest.raises(ExportError, match="overwrite"):
        _export(dest)
    assert _export(dest, overwrite=True).failed == ()

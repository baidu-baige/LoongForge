# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for canonical generation and real Wan split warm starts."""

from dataclasses import asdict, replace

import pytest
import torch
from torch import nn

from loongforge.embodied.model.arch.factory.vpp2.initialization import (
    SplitCheckpointPolicy,
    SplitCheckpointSpec,
    load_split_initializers,
)
from loongforge.embodied.model.arch.factory.vpp2.transfer import VPP2_SPLIT_CHECKPOINT
from tools.embodied.generate_vpp2_projection_init import (
    canonical_projection_init,
    export_projection_init,
)

from test_arch_blocks import tiny_spec
from test_arch_transfer import _to_legacy
from test_arch_world_model import world


def core(device="cpu", dtype=torch.float32):
    model = nn.Module()
    model.first = nn.Linear(3, 4, device=device, dtype=dtype)
    model.second = nn.Linear(4, 2, device=device, dtype=dtype)
    return model


def declaration():
    return SplitCheckpointSpec(
        rename_rules=(),
        linear_prefixes=("first", "second"),
        video_format="test_video",
        action_formats=("test_action",),
        policy=SplitCheckpointPolicy(model_family="test", skip_prefixes=()),
    )


def test_generation_preserves_rng_parameter_identity_and_values():
    model = core()
    parameters = dict(model.named_parameters())
    original = {key: value.detach().clone() for key, value in parameters.items()}
    rng = torch.get_rng_state().clone()
    generated = canonical_projection_init(model, declaration(), seed=42)
    assert torch.equal(torch.get_rng_state(), rng)
    for key, parameter in model.named_parameters():
        assert parameter is parameters[key]
        assert torch.equal(parameter, original[key])
        assert generated[key].dtype == torch.float32
        assert generated[key].device.type == "cpu"


def test_generation_matches_sequential_fp32_linear_reset():
    model = core()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = core()
    generated = canonical_projection_init(model, declaration(), seed=42)
    for key, value in reference.state_dict().items():
        assert torch.equal(generated[key], value), key


def test_meta_and_bf16_targets_generate_identical_fp32_values():
    spec = declaration()
    expected = canonical_projection_init(core(), spec)
    for model in (core(dtype=torch.bfloat16), core(device="meta")):
        actual = canonical_projection_init(model, spec)
        assert actual.keys() == expected.keys()
        for key in expected:
            assert torch.equal(actual[key], expected[key]), key


@pytest.fixture
def split_case(tmp_path):
    """Real provider/core and on-disk envelopes using the authoritative rules."""
    model = world(tiny_spec("vpp2"))
    spec = VPP2_SPLIT_CHECKPOINT
    states = {"video": {}, "action": {}}
    expected = {}
    for index, (key, value) in enumerate(model.state_dict().items()):
        if key in spec.random_parameter_keys:
            continue
        legacy = _to_legacy(key)
        _, stream, bare = legacy.split(".", 2)
        # Distinct deterministic source values make a no-op load fail.
        source = torch.full_like(value, (index + 1) / 100)
        states[stream][bare] = source
        expected[key] = source
    action = model.blocks["action"]
    stream = action.spec
    video = {"format": spec.video_format, "step": 7, "dit": states["video"]}
    payload = {
        "format": spec.action_formats[0],
        "backbone_state_dict": states["action"],
        "meta": {
            "hidden_dim": stream.residual_width,
            "ffn_dim": stream.ffn_width,
            "num_layers": stream.num_layers,
            "num_heads": stream.num_heads,
            "attn_head_dim": stream.head_dim,
            "text_dim": action.world.condition("text").width,
            "freq_dim": stream.timestep_embed_width,
            "eps": action.blocks[0].norm1.eps,
            "action_dim": action.action_encoder.in_features,
        },
        "policy": {"source_step": 7, **asdict(spec.policy)},
    }
    video_path, action_path = tmp_path / "video.pt", tmp_path / "action.pt"
    torch.save(video, video_path)
    torch.save(payload, action_path)
    return model, spec, video_path, action_path, video, payload, expected


def save_bundle(path, state, seed=42):
    torch.save({
        "format": "vpp2_random_state_v1",
        "algorithm": "cpu_fp32_linear_reset_v1",
        "seed": seed,
        "state_dict": state,
    }, path)


def assert_untouched(model, parameters, values, rng):
    assert torch.equal(torch.get_rng_state(), rng)
    assert dict(model.named_parameters()).keys() == parameters.keys()
    for key, parameter in model.named_parameters():
        assert parameter is parameters[key], key
        assert torch.equal(parameter, values[key]), key


@pytest.mark.parametrize("seed", [0, 2**64 - 1])
def test_split_strict_load_preserves_identity_and_rng(split_case, tmp_path,
                                                     seed):
    model, spec, video_path, action_path, video, action, expected = split_case
    random = canonical_projection_init(model, spec, seed)
    path = tmp_path / "projection_init.pt"
    export_projection_init(model, spec, path, seed)
    expected = {**expected, **random}
    assert expected.keys() == model.state_dict().keys()
    parameters = dict(model.named_parameters())
    assert any(not torch.equal(p, expected[k]) for k, p in parameters.items())
    rng = torch.get_rng_state().clone()

    report = load_split_initializers(
        model, spec, video_path, action_path, projection_init_checkpoint=path)

    assert not report.validation_only
    assert report.video_tensors == len(video["dit"])
    assert report.action_tensors == len(action["backbone_state_dict"])
    assert report.random_tensors == len(spec.random_parameter_keys) == 6
    assert torch.equal(torch.get_rng_state(), rng)
    for key, parameter in model.named_parameters():
        assert parameter is parameters[key], key
    for key, value in model.state_dict().items():
        assert torch.equal(value, expected[key]), key


@pytest.mark.parametrize("failure", ["backbone_shape", "bundle_dtype"])
def test_split_rejects_before_any_parameter_mutation(split_case, tmp_path, failure):
    model, spec, video_path, action_path, video, action, _ = split_case
    path = tmp_path / "projection_init.pt"
    export_projection_init(model, spec, path)
    kwargs = {"projection_init_checkpoint": path}
    if failure == "backbone_shape":
        # Corrupt the action half: the valid video half must not be copied first.
        state = action["backbone_state_dict"]
        key = next(iter(state))
        state[key] = torch.zeros((*state[key].shape, 1))
        torch.save(action, action_path)
        message = "split backbone: shape mismatch"
    else:
        random = canonical_projection_init(model, spec)
        key = next(iter(random))
        random[key] = random[key].to(torch.bfloat16)
        path = tmp_path / "invalid-projection-init.pt"
        save_bundle(path, random)
        kwargs["projection_init_checkpoint"] = path
        message = "projection init checkpoint must contain canonical FP32"
    parameters = dict(model.named_parameters())
    values = {k: p.detach().clone() for k, p in parameters.items()}
    rng = torch.get_rng_state().clone()

    with pytest.raises(ValueError, match=message):
        load_split_initializers(model, spec, video_path, action_path, **kwargs)

    assert_untouched(model, parameters, values, rng)


def test_split_meta_validation_with_cpu_sources(split_case, tmp_path):
    model, spec, video_path, action_path, video, action, expected = split_case
    assert all(v.device.type == "cpu" and not v.is_meta for v in expected.values())
    path = tmp_path / "projection_init.pt"
    export_projection_init(model, spec, path)
    with torch.device("meta"):
        target = world(tiny_spec("vpp2"))
    parameters = dict(target.named_parameters())
    rng = torch.get_rng_state().clone()

    report = load_split_initializers(
        target, spec, video_path, action_path, projection_init_checkpoint=path)

    assert report.validation_only
    assert report.video_tensors == len(video["dit"])
    assert report.action_tensors == len(action["backbone_state_dict"])
    assert report.random_tensors == 6
    assert torch.equal(torch.get_rng_state(), rng)
    for key, parameter in target.named_parameters():
        assert parameter is parameters[key]
        assert parameter.is_meta
    assert all(v.is_meta for v in target.state_dict().values())


@pytest.mark.parametrize("entry", ["video", "action"])
@pytest.mark.parametrize("bundle", [False, True])
def test_model_split_checkpoint_entry_points(split_case, tmp_path, entry, bundle):
    from test_arch_gate import make_shell

    source, spec, video_path, action_path, _, _, expected = split_case
    path = tmp_path / "vpp2_projection_init_seed42.pt"
    export_projection_init(source, spec, path)
    model = make_shell(tiny_spec("vpp2"))
    model.config = replace(
        model.config, video_checkpoint_path=str(video_path),
        action_dit_pretrained_path=str(action_path),
        projection_init_checkpoint=str(path) if bundle else None)
    random = (canonical_projection_init(source, spec) if bundle else {
        k: model.core.state_dict()[k].clone() for k in spec.random_parameter_keys})
    expected = {**expected, **random}
    rng = torch.get_rng_state().clone()
    assert model.load_pretrained(video_path if entry == "video" else action_path) is None
    assert torch.equal(torch.get_rng_state(), rng)
    for key, value in model.core.state_dict().items():
        assert torch.equal(value, expected[key]), key


@pytest.mark.parametrize("missing", ["video", "action"])
def test_model_split_requires_paired_paths(split_case, missing):
    from test_arch_gate import make_shell

    _, _, video_path, action_path, _, _, _ = split_case
    model = make_shell(tiny_spec("vpp2"))
    with pytest.raises(ValueError, match="both video and action"):
        model._load_initializers(None if missing == "video" else video_path,
                                 None if missing == "action" else action_path)


@pytest.mark.parametrize("seed", [True, -1, 2**64, 1.5, "42"])
def test_split_seed_validation_is_atomic(split_case, tmp_path, seed):
    model, spec, video_path, action_path, _, _, _ = split_case
    path = tmp_path / "invalid-seed.pt"
    save_bundle(path, canonical_projection_init(model, spec), seed)
    parameters = dict(model.named_parameters())
    values = {k: p.detach().clone() for k, p in parameters.items()}
    rng = torch.get_rng_state().clone()

    with pytest.raises(ValueError, match="random seed must be an integer"):
        load_split_initializers(
            model, spec, video_path, action_path, projection_init_checkpoint=path)

    assert_untouched(model, parameters, values, rng)


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("path", [None, ""])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_split_optional_bundle_preserves_random_parameters(split_case, device, path, dtype):
    model, spec, video_path, action_path, _, _, expected = split_case
    model = model.to(dtype=dtype)
    if device == "meta":
        model = model.to("meta")
    parameters = dict(model.named_parameters())
    original = {k: v.clone() for k, v in model.state_dict().items()
                if k in spec.random_parameter_keys}
    rng = torch.get_rng_state().clone()
    report = load_split_initializers(
        model, spec, video_path, action_path, projection_init_checkpoint=path)
    assert report.validation_only == (device == "meta")
    assert report.random_tensors == 6
    assert torch.equal(torch.get_rng_state(), rng)
    for key, value in model.named_parameters():
        assert value is parameters[key]
        if device == "meta":
            assert value.is_meta
        else:
            reference = original[key] if key in original else expected[key].to(dtype)
            assert torch.equal(value, reference), key


@pytest.mark.parametrize("failure", ["missing", "extra", "shape"])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_no_bundle_still_requires_strict_backbone(split_case, failure, device):
    model, spec, video_path, action_path, _, action, _ = split_case
    state = action["backbone_state_dict"]
    key = next(iter(state))
    if failure == "missing":
        del state[key]
    elif failure == "extra":
        state["unexpected"] = torch.zeros(1)
    else:
        state[key] = torch.zeros(1)
    torch.save(action, action_path)
    model = model.to(device)
    with pytest.raises(ValueError, match="split backbone"):
        load_split_initializers(model, spec, video_path, action_path)


def test_meta_shell_to_empty_initializes_projections(split_case):
    from test_arch_gate import make_shell

    _, spec, video_path, action_path, _, _, expected = split_case
    model = make_shell(tiny_spec("vpp2"))
    model.core.to("meta")
    model.to_empty(device="cpu")
    original = {k: model.core.state_dict()[k].clone()
                for k in spec.random_parameter_keys}
    for value in original.values():
        assert torch.isfinite(value).all()
        assert value.abs().max() <= 1
        assert torch.count_nonzero(value) > 0
    load_split_initializers(model.core, spec, video_path, action_path)
    for key, value in model.core.state_dict().items():
        assert torch.equal(value, original[key] if key in original else expected[key])
    with pytest.raises(NotImplementedError, match="use eager construction"):
        model.materialize("cpu", torch.float32)


def test_export_preserves_rng_and_refuses_overwrite(tmp_path):
    model, spec = core(device="meta"), declaration()
    path = tmp_path / "vpp2_projection_init_seed42.pt"
    rng = torch.get_rng_state().clone()
    export_projection_init(model, spec, path)
    assert torch.equal(torch.get_rng_state(), rng)
    original = path.read_bytes()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        export_projection_init(model, spec, path, seed=7)
    assert path.read_bytes() == original
    payload = torch.load(path, mmap=True, weights_only=True)
    assert payload["format"] == "vpp2_random_state_v1"
    assert payload["algorithm"] == "cpu_fp32_linear_reset_v1"
    assert payload["seed"] == 42
    for key, value in canonical_projection_init(model, spec).items():
        assert torch.equal(payload["state_dict"][key], value)


@pytest.mark.parametrize("seed", [True, -1, 2**64, 1.5, "42"])
def test_offline_export_rejects_invalid_seed_without_output(tmp_path, seed):
    path = tmp_path / "invalid.pt"
    with pytest.raises(ValueError, match="random seed must be an integer"):
        export_projection_init(core(device="meta"), declaration(), path, seed)
    assert not path.exists()


def test_offline_command_uses_production_meta_core_and_legacy_draw_order(
        monkeypatch, tmp_path):
    import sys

    from tools.embodied import generate_vpp2_projection_init as tool

    path = tmp_path / "production-projection-init.pt"
    rng = torch.get_rng_state().clone()
    export = tool.export_projection_init
    observed = {}

    def check_meta(core, spec, path, seed):
        assert all(p.is_meta for p in core.parameters())
        observed.update(shapes={
            key: tuple(core.state_dict()[key].shape)
            for key in spec.random_parameter_keys
        })
        export(core, spec, path, seed)

    monkeypatch.setattr(tool, "export_projection_init", check_meta)
    monkeypatch.setattr(sys, "argv", ["generate_vpp2_projection_init", "--output", str(path)])
    tool.main()
    assert torch.equal(torch.get_rng_state(), rng)
    payload = torch.load(path, mmap=True, weights_only=True)
    assert len(payload["state_dict"]) == 6
    # Independent old Linear.reset oracle, including VPP2's real prefix order.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        for prefix in VPP2_SPLIT_CHECKPOINT.linear_prefixes:
            rows, cols = observed["shapes"][f"{prefix}.weight"]
            reference = nn.Linear(cols, rows, device="cpu", dtype=torch.float32)
            assert torch.equal(payload["state_dict"][f"{prefix}.weight"],
                               reference.weight)
            assert torch.equal(payload["state_dict"][f"{prefix}.bias"],
                               reference.bias)
    assert not torch.cuda.is_initialized()

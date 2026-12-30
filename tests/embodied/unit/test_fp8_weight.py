# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""CPU stand-in coverage for FP8 primary storage and master-weight contracts."""

from __future__ import annotations

import dataclasses
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from loongforge.engines.torch.distributed.fp8_checkpoint import (
    FP8_DATA_SUFFIX,
    FP8_SCALE_SUFFIX,
    dequantize_blockwise_2d,
    pack_fp8_state_dict,
    unpack_fp8_state_dict,
)
from loongforge.engines.torch.fp8.model_policy import (
    policy_for_model,
    policy_for_model_type,
    warn_if_fp8_weight_unvalidated,
)
from loongforge.engines.torch.fp8.targets import resolve_fp8_targets
from loongforge.engines.torch.fp8.config import fp8_recipe_name, fp8_weight_enabled
from loongforge.engines.torch.optimizer.optimizer import (
    _has_fp8_params,
    _make_fp32_master_optimizer_class,
    _master_init_from,
    build_optimizer,
)
from loongforge.training.torch_args import TrainingArgs, build_arg_parser
from loongforge.training.torch_args import _validate_fp8_weight


def _args(**overrides):
    base = dict(
        fp8=True,
        fp8_backend="te",
        fp8_te_recipe="blockwise",
        fp8_param=True,
        distributed_strategy="ddp",
        zero_optimizer=False,
        optimizer="AdamW",
        save_format="safetensors",
    )
    base.update(overrides)
    return dataclasses.replace(TrainingArgs(), **base)


class Float8BlockwiseQTensor(torch.Tensor):
    """Stand-in carrying the buffers read by checkpoint packing."""

    @staticmethod
    def make(dense, data, scale):
        tensor = torch.Tensor._make_subclass(Float8BlockwiseQTensor, dense)
        tensor._rowwise_data = data
        tensor._rowwise_scale_inv = scale
        tensor._is_2D_scaled = True
        tensor._fp8_dtype = "TE_DType.kFloat8E4M3"
        return tensor


class Float8StandInParam(nn.Parameter):
    """Ordinary CPU storage recognized by the TE tensor-class guard."""


def _fake_fp8_weight(rows, cols):
    gen = torch.Generator().manual_seed(0)
    data = (torch.randn(rows, cols, generator=gen) * 4).to(torch.float8_e4m3fn)
    blocks = (-(-rows // 128), -(-cols // 128))
    scale = 2.0 ** torch.randint(-6, 2, blocks, generator=gen).float()
    dense = dequantize_blockwise_2d(data, scale)
    return Float8BlockwiseQTensor.make(dense, data.view(torch.uint8), scale), dense


def test_defaults_are_off_and_validation_is_a_noop():
    args = TrainingArgs()
    assert args.fp8_param is False
    assert args.fp8_weight_master_dtype == "native"
    _validate_fp8_weight(args)


def test_parser_accepts_interleaved_launcher_dotlists_and_fp8_flags():
    parser = build_arg_parser()
    parsed = parser.parse_intermixed_args([
        "model.enable_torch_compile=true", "--fp8-param",
        "--fp8-weight-master-dtype", "native", "model.enable_torch_compile=false",
    ])
    assert parsed.fp8_param is True and parsed.fp8_weight_master_dtype == "native"
    assert parsed.overrides == [
        "model.enable_torch_compile=true", "model.enable_torch_compile=false",
    ]


def test_te_format_cli_reaches_recipe():
    from loongforge.engines.torch.fp8.te.recipe import _recipe_kwargs

    te = SimpleNamespace(Format=SimpleNamespace(E4M3=object()))
    assert "fp8_format" not in _recipe_kwargs("blockwise", TrainingArgs(), te)
    parsed = build_arg_parser().parse_args(["--fp8-te-format", "e4m3"])
    args = TrainingArgs(fp8_te_format=parsed.fp8_te_format)
    assert _recipe_kwargs("blockwise", args, te)["fp8_format"] is te.Format.E4M3


def test_parser_accepts_boolean_storage_option():
    parser = build_arg_parser()
    args = parser.parse_args(["--fp8-param", "--no-fp8-param", "--fp8-recipe", "tensorwise"])
    assert args.fp8_param is False and args.fp8_recipe == "tensorwise"
    with pytest.raises(SystemExit):
        parser.parse_args(["--fp8-weight"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--fp8-torchao-recipe", "rowwise"])


@pytest.mark.parametrize("strategy,model_name", [
    ("ddp", "fastwam"), ("ddp", "pi05"), ("ddp", "xvla"), ("ddp", "gr00t_n1_7"),
    ("fsdp", "cosmos3_nano"), ("fsdp", "lingbot_va_libero"),
    ("fsdp", "pi05"), ("fsdp", "dreamzero_full_wan22_5b"),
])
@pytest.mark.parametrize("flags,compute,primary", [
    ([], False, False),
    (["--fp8"], True, False),
    (["--fp8", "--fp8-param"], True, True),
])
def test_fp8_modes_for_embodied_launchers(strategy, model_name, flags, compute, primary):
    from loongforge.models.catalog import get_model_spec

    parsed = vars(build_arg_parser().parse_intermixed_args([
        "--model-name", model_name, "--distributed-strategy", strategy,
        "--no-zero-optimizer", "--save-format", "safetensors", "--cuda-graph-impl", "none",
        *flags,
    ]))
    assert not parsed.pop("overrides")
    args = TrainingArgs(**parsed)
    policy = policy_for_model_type(get_model_spec(args.model_name).model_family)
    assert policy is not None and args.distributed_strategy in policy.fp8_weight_strategies
    assert args.fp8 is compute
    assert fp8_weight_enabled(args) is primary
    _validate_fp8_weight(args)


def test_canonical_recipe_overrides_legacy():
    assert fp8_recipe_name(_args(fp8_recipe="tensorwise")) == "tensorwise"
    assert fp8_recipe_name(_args(fp8_te_recipe="current")) == "tensorwise"
    assert fp8_recipe_name(_args(fp8_recipe="current")) == "tensorwise"


@pytest.mark.parametrize("recipe", ["rowwise", "rowwise_with_gw_hp", "blockwise", "current"])
def test_torchao_is_tensorwise_only(recipe):
    with pytest.raises(ValueError, match="supports only"):
        fp8_recipe_name(_args(fp8_backend="torchao", fp8_recipe=recipe))


def test_torchao_rejects_primary_before_importing_backend():
    from loongforge.engines.torch.fp8.torchao.linear_conversion import (
        build_torchao_config,
    )
    with pytest.raises(ValueError, match="primary storage is unsupported"):
        build_torchao_config(_args(fp8_backend="torchao", fp8_recipe="tensorwise"))


def test_validator_accepts_the_supported_combination():
    _validate_fp8_weight(_args())
    _validate_fp8_weight(_args(fp8_param=True, fp8_recipe="blockwise"))


@pytest.mark.parametrize('model_type', ['pi05', 'lingbot_va', 'dreamzero', 'cosmos3'])
def test_fsdp_primary_training_adapter(model_type):
    cfg = SimpleNamespace(model_type=model_type)
    _validate_fp8_weight(_args(distributed_strategy='fsdp'), cfg)
    with pytest.raises(ValueError, match='dcp'):
        _validate_fp8_weight(_args(distributed_strategy='fsdp', save_format='dcp'), cfg)


@pytest.mark.parametrize(
    "override, message",
    [
        (dict(fp8=False), "requires --fp8"),
        (dict(fp8_backend="torchao"), "--fp8-backend te"),
        (dict(fp8_te_recipe="current"), "blockwise"),
        (dict(distributed_strategy="deepspeed"), "DDP or FSDP2"),
        (dict(zero_optimizer=True), "zero-optimizer"),
        (dict(optimizer="muon"), "master-weight guard"),
        (dict(optimizer="dmuon"), "master-weight guard"),
        (dict(save_format="dcp"), "safetensors"),
    ],
)
def test_validator_rejects_unsupported_combinations(override, message):
    with pytest.raises(ValueError, match=message):
        _validate_fp8_weight(_args(**override))


@pytest.mark.parametrize("optimizer", ["muon", "dmuon"])
@pytest.mark.parametrize("primary_flag", [True, False])
def test_stock_muon_cannot_bypass_primary_master_guard(monkeypatch, optimizer, primary_flag):
    from loongforge.engines.torch.optimizer import optimizer as module

    def unsafe_builder(*args, **kwargs):
        pytest.fail("Stock Muon builder must not receive primary FP8 weights")

    monkeypatch.setattr(module, "_build_plain_muon_optimizer", unsafe_builder)
    monkeypatch.setattr(module, "build_dmuon_optimizer", unsafe_builder)
    model = nn.Module()
    # Both configuration and tensor detection must guard early-return builders.
    model.weight = (
        nn.Parameter(torch.zeros(4, 4))
        if primary_flag else Float8StandInParam(torch.zeros(4, 4))
    )
    with pytest.raises(ValueError, match="master-weight guard"):
        build_optimizer(model, _args(optimizer=optimizer, fp8_param=primary_flag))


def test_unvalidated_fp8_weight_warns_instead_of_rejecting(caplog):
    unregistered = type("NewPolicy", (nn.Module,), {})()
    with caplog.at_level("WARNING"):
        warn_if_fp8_weight_unvalidated(policy_for_model(unregistered), "NewPolicy", "ddp")
    assert "has not been validated for NewPolicy" in caplog.text
    caplog.clear()
    pi05 = type("PI05Policy", (nn.Module,), {})()
    with caplog.at_level("WARNING"):
        for strategy in ("ddp", "fsdp"):
            warn_if_fp8_weight_unvalidated(policy_for_model(pi05), "PI05Policy", strategy)
    assert not caplog.text
    assert policy_for_model_type("lingbot_va").fp8_weight_strategies == {"fsdp"}


def _model_named(name, **attrs):
    model = type(name, (nn.Module,), attrs)()
    model.blocks = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
    model.head = nn.Linear(16, 16)
    model.norm = nn.LayerNorm(16)
    return model


def test_target_resolution_prefers_policy_then_model_then_auto(caplog):
    args = _args(fp8_module_patterns=None, fp8_skip_modules=None)
    # Framework policy wins over the model's own declaration.
    lingbot = _model_named(
        "LingBotVAEmbodiedModel",
        default_fp8_targets=staticmethod(lambda: {"module_patterns": ["model"], "skip_modules": []}),
    )
    assert resolve_fp8_targets(lingbot, args)[0] == ["model.blocks.*.ffn"]
    # Without patterns in the policy, the model's declaration is used.
    xvla = _model_named(
        "XVLAPolicy",
        default_fp8_targets=staticmethod(lambda: {"module_patterns": ["blocks"], "skip_modules": []}),
    )
    assert resolve_fp8_targets(xvla, args) == (["blocks"], [])
    # A model with no FP8 knowledge still converts every Linear subtree.
    with caplog.at_level("WARNING"):
        assert resolve_fp8_targets(_model_named("NewPolicy"), args)[0] == ["blocks", "head"]
    assert "declares no FP8 targets" in caplog.text
    # CLI patterns override every default.
    cli = _args(fp8_module_patterns=["head"], fp8_skip_modules=None)
    assert resolve_fp8_targets(lingbot, cli)[0] == ["head"]


def test_policy_overrides_model_unsupported_reason():
    args = _args(fp8_module_patterns=None, fp8_skip_modules=None)
    reason = staticmethod(lambda backend="te": "materialized after FSDP")
    cosmos = _model_named("Cosmos3", fp8_unsupported_reason=reason)
    assert resolve_fp8_targets(cosmos, args)[0] == ["net.language_model.model.layers.*.mlp_moe_gen"]
    with pytest.raises(ValueError, match="materialized after FSDP"):
        resolve_fp8_targets(_model_named("NewPolicy", fp8_unsupported_reason=reason), args)
    # Upstream providers may still implement the zero-argument hook.
    legacy = _model_named("NewPolicy", fp8_unsupported_reason=lambda self: "frozen")
    with pytest.raises(ValueError, match="frozen"):
        resolve_fp8_targets(legacy, args)


class RecordingLinear(nn.Linear):
    """Stands in for te.Linear; rejects token counts TE FP8 GEMMs refuse."""

    def forward(self, inp):
        assert (inp.numel() // inp.shape[-1]) % 16 == 0
        return super().forward(inp)


@pytest.mark.parametrize("shape", [(2, 50, 16), (3, 257, 16), (1000, 16), (4, 16, 16)])
def test_token_aligned_linear_matches_unpadded_forward_and_backward(shape):
    from loongforge.engines.torch.fp8.te.linear_conversion import (
        _token_aligned_linear_cls,
    )

    torch.manual_seed(0)
    reference = nn.Linear(16, 32)
    aligned = _token_aligned_linear_cls(RecordingLinear)(16, 32)
    aligned.load_state_dict(reference.state_dict())
    x = torch.randn(*shape, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out = aligned(x)
    expected = reference(x_ref)
    assert out.shape == expected.shape
    assert torch.allclose(out, expected)
    grad = torch.randn_like(out)
    out.backward(grad)
    expected.backward(grad)
    assert torch.allclose(x.grad, x_ref.grad)
    # Zero rows add nothing, but a different reduction order changes float rounding.
    assert torch.allclose(aligned.weight.grad, reference.weight.grad, rtol=1e-5, atol=1e-4)
    assert torch.allclose(aligned.bias.grad, reference.bias.grad, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("trainable", [False, True])
def test_conversion_allocates_in_primary_context_and_stashes_exact_source(
    monkeypatch, primary, trainable
):
    from loongforge.engines.torch.fp8.te import linear_conversion

    active = []

    @contextmanager
    def init_context(args):
        active.append(args)
        yield
        active.pop()

    class FakeLinear(nn.Linear):
        def __init__(self, in_features, out_features, *, bias, device, params_dtype):
            assert len(active) == 1
            assert active[0] is (args if primary else None)
            super().__init__(in_features, out_features, bias=bias, device=device, dtype=params_dtype)

    monkeypatch.setattr(linear_conversion, "_fp8_model_init_ctx", init_context)
    args = _args()
    source = nn.Linear(4, 4)
    source.requires_grad_(trainable)
    converted = linear_conversion._build_te_linear(
        FakeLinear, source, torch.device("cpu"), args if primary else None
    )
    assert torch.equal(converted.weight, source.weight)
    assert converted.weight.requires_grad == trainable
    assert hasattr(converted.weight, "_pretrained_hp") == (primary and trainable)
    if primary and trainable:
        stash = converted.weight._pretrained_hp
        assert torch.equal(stash, source.weight)
        assert stash.data_ptr() != source.weight.data_ptr()
        assert not stash.requires_grad


def test_primary_model_init_uses_shared_canonical_recipe(monkeypatch):
    from loongforge.engines.torch.fp8.te import linear_conversion, recipe

    captured = {}
    sentinel_recipe, sentinel_context = object(), object()

    def build(name, recipe_args):
        captured.update(name=name, recipe_args=recipe_args)
        return sentinel_recipe

    def model_init(**kwargs):
        captured.update(kwargs)
        return sentinel_context

    monkeypatch.setattr(recipe, "build_fp8_recipe", build)
    monkeypatch.setitem(
        sys.modules, "transformer_engine.pytorch", SimpleNamespace(fp8_model_init=model_init)
    )
    args = _args(fp8_recipe="blockwise", fp8_te_recipe="current")
    assert linear_conversion._fp8_model_init_ctx(args) is sentinel_context
    assert captured == {
        "name": "blockwise",
        "recipe_args": args,
        "enabled": True,
        "recipe": sentinel_recipe,
        "preserve_high_precision_init_val": False,
    }
    with linear_conversion._fp8_model_init_ctx(None):
        pass


@pytest.mark.parametrize("native, dtype", [(True, torch.bfloat16), (False, torch.float32)])
def test_master_is_seeded_from_the_stash_not_the_fp8_value(native, dtype):
    exact = torch.randn(8, 8).to(torch.bfloat16)
    param = nn.Parameter(torch.zeros(8, 8, dtype=torch.bfloat16))
    param._pretrained_hp = exact.clone()
    master = _master_init_from(param, native_master=native)
    assert master.dtype == dtype
    assert torch.equal(master.to(torch.bfloat16), exact)
    assert not hasattr(param, "_pretrained_hp")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_native_master_uses_training_dtype_not_fp32_checkpoint(dtype):
    source = torch.linspace(-0.12345, 0.98765, 64).reshape(8, 8)
    param = nn.Parameter(torch.zeros_like(source))
    param._pretrained_hp = source.clone()
    master = _master_init_from(param, native_master=True, native_dtype=dtype)
    assert master.dtype == dtype and torch.equal(master, source.to(dtype))
    assert not hasattr(param, "_pretrained_hp")


def test_fp32_master_ignores_native_dtype_override():
    param = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    source = torch.tensor([0.12345, 0.23456, 0.34567, 0.45678])
    param._pretrained_hp = source.clone()
    master = _master_init_from(param, native_master=False, native_dtype=torch.bfloat16)
    assert master.dtype == torch.float32 and torch.equal(master, source)


def test_native_factory_propagates_dtype_and_warns_on_old_fp32_masters(caplog):
    source = torch.linspace(-0.45, 0.85, 16).reshape(4, 4)

    def build(dtype):
        param = Float8StandInParam(torch.zeros_like(source))
        param._pretrained_hp = source.clone()
        cls = _make_fp32_master_optimizer_class(
            torch.optim.AdamW, native_master=True, fp8_only=True, native_dtype=dtype
        )
        return param, cls([param], lr=1e-3)

    old_param, old = build(torch.float32)
    old_param.grad = torch.ones_like(old_param)
    old.step()
    saved = old.local_checkpoint_state_dict()
    new_param, new = build(torch.bfloat16)
    new.load_local_checkpoint_state_dict(saved, sync_params=True)
    master = new._owned_pairs[0][1]
    assert master.dtype == torch.bfloat16
    assert torch.equal(master, saved["master_params"][0].to(torch.bfloat16))
    assert new._optimizer.state[master]["exp_avg"].dtype == torch.bfloat16
    assert new._optimizer.state[master]["exp_avg_sq"].dtype == torch.bfloat16
    assert torch.equal(new_param, master.to(new_param.dtype))
    assert "precision migration, not a bitwise continuation" in caplog.text


@pytest.mark.parametrize("mode, count, dtype", [
    ("native", 1, torch.bfloat16), ("fp32", 2, torch.float32),
])
def test_build_optimizer_resolves_native_dtype_and_preserves_coverage(mode, count, dtype):
    model = nn.Module()
    model.weight = Float8StandInParam(torch.zeros(4, 4))
    source = torch.linspace(-0.12345, 0.98765, 16).reshape(4, 4)
    model.weight._pretrained_hp = source.clone()
    model.bias = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    opt = build_optimizer(model, _args(dtype="bfloat16", fp8_weight_master_dtype=mode))
    assert len(opt._owned_pairs) == count
    master = opt._model_to_master[model.weight]
    assert master.dtype == dtype and torch.equal(master, source.to(dtype))


def test_fp16_native_adamw_rejects_zero_epsilon():
    model = nn.Module()
    model.weight = Float8StandInParam(torch.zeros(4))
    with pytest.raises(ValueError, match="epsilon that rounds to zero"):
        build_optimizer(model, _args(dtype="float16", adam_eps=1e-8))


def test_groot_primary_uses_shared_optimizer_and_rejects_graph(monkeypatch):
    from loongforge.training.embodied.custom.gr00t_n1_7 import gr00t_optimizer
    from loongforge.training.embodied.custom.gr00t_n1_7.gr00t_trainer import (
        _validate_fp8_cuda_graph_args,
    )

    sentinel = object()
    args = _args(cuda_graph_impl="none")
    monkeypatch.setattr(gr00t_optimizer, "build_generic_optimizer", lambda model, args: sentinel)
    assert gr00t_optimizer.build_groot_optimizer(nn.Linear(1, 1), args, capturable=False) is sentinel
    with pytest.raises(ValueError, match="cuda-graph-impl none"):
        gr00t_optimizer.build_groot_optimizer(nn.Linear(1, 1), args, capturable=True)
    _validate_fp8_cuda_graph_args(args)
    with pytest.raises(ValueError, match="cuda-graph-impl none"):
        _validate_fp8_cuda_graph_args(dataclasses.replace(args, cuda_graph_impl="local"))


def test_has_fp8_params_ignores_plain_params():
    assert not _has_fp8_params([{"params": [nn.Parameter(torch.zeros(2))]}])


def test_optimizer_flag_and_params_must_agree():
    model = nn.Linear(4, 4)
    with pytest.raises(RuntimeError, match="no trainable FP8 parameter"):
        build_optimizer(model, _args())
    assert build_optimizer(model, _args(fp8_param=False, fp8=False)) is not None


def test_pack_unpack_roundtrip_is_exact_including_unaligned_shapes():
    for rows, cols in [(256, 256), (300, 200)]:
        weight, dense = _fake_fp8_weight(rows, cols)
        bias = torch.randn(4)
        packed, info = pack_fp8_state_dict({"w": weight, "b": bias})
        assert set(packed) == {"b", "w" + FP8_DATA_SUFFIX, "w" + FP8_SCALE_SUFFIX}
        assert info["w"]["shape"] == [rows, cols]
        restored = unpack_fp8_state_dict(packed)
        assert torch.equal(restored["w"], dense) and torch.equal(restored["b"], bias)


def test_pack_unpack_are_noops_without_fp8_tensors():
    state = {"a": torch.randn(3, 3)}
    packed, info = pack_fp8_state_dict(state)
    assert info == {} and packed == state
    assert unpack_fp8_state_dict(state) is state


def _adapter(params, fp8_only):
    cls = _make_fp32_master_optimizer_class(
        torch.optim.AdamW, native_master=True, fp8_only=fp8_only
    )
    return cls([{"params": params, "lr": 1e-2, "weight_decay": 0.01}], betas=(0.9, 0.95))


def _params(seed=0):
    torch.manual_seed(seed)
    return [
        Float8StandInParam(torch.randn(4, 4, dtype=torch.bfloat16)),
        nn.Parameter(torch.randn(4, dtype=torch.bfloat16)),
        nn.Parameter(torch.randn(4, dtype=torch.float32)),
    ]


def _give_grads(params, step):
    gen = torch.Generator().manual_seed(100 + step)
    for param in params:
        param.grad = torch.randn(param.shape, generator=gen).to(param.dtype)


def test_fp8_only_masters_cover_fp8_params_only():
    params = _params()
    opt = _adapter(params, fp8_only=True)
    assert len(opt._owned_pairs) == 1 and opt._owned_pairs[0][0] is params[0]
    inner = opt._optimizer.param_groups[0]["params"]
    assert inner[1] is params[1] and inner[2] is params[2]
    assert inner[0] is not params[0]


def test_fp8_only_matches_the_same_dtype_all_parameter_master_bitwise():
    a, b = _params(), _params()
    legacy, lean = _adapter(a, fp8_only=False), _adapter(b, fp8_only=True)
    for step in range(4):
        _give_grads(a, step)
        _give_grads(b, step)
        legacy.step()
        lean.step()
        legacy.zero_grad()
        lean.zero_grad()
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_fp8_only_shares_the_gradient_instead_of_copying():
    params = _params()
    opt = _adapter(params, fp8_only=True)
    _give_grads(params, 0)
    opt.step()
    assert opt._owned_pairs[0][1].grad.data_ptr() == params[0].grad.data_ptr()


def test_resume_rejects_a_master_layout_from_before_fp8_only_masters():
    opt = _adapter(_params(), fp8_only=True)
    state = opt.local_checkpoint_state_dict()
    state["master_params"] = state["master_params"] + [torch.zeros(4)]
    with pytest.raises(ValueError, match="before masters were limited"):
        opt.load_local_checkpoint_state_dict(state)


@pytest.mark.parametrize("primary", [False, True])
def test_ddp_primary_disables_only_constructor_sync(monkeypatch, caplog, primary):
    from loongforge.engines.torch.distributed import parallel

    captured = {}

    def fake_ddp(model, *, init_sync=True, broadcast_buffers=True):
        captured.update(init_sync=init_sync, broadcast_buffers=broadcast_buffers)
        return model

    monkeypatch.setattr(parallel, "DDP", fake_ddp)
    ctx = SimpleNamespace(device=torch.device("cpu"))
    args = _args(fp8_param=primary, ddp_init_sync=True)
    model = nn.Linear(4, 4)
    assert parallel._wrap_ddp(model, args, ctx, torch.float32) is model
    assert captured["init_sync"] is (not primary)
    assert captured["broadcast_buffers"] == args.ddp_broadcast_buffers
    if primary:
        assert "automatically disable DDP init_sync" in caplog.text


def test_ddp_primary_requires_public_init_sync_support(monkeypatch):
    from loongforge.engines.torch.distributed import parallel

    def old_ddp(model):
        pytest.fail("Unsupported DDP must not be constructed")

    monkeypatch.setattr(parallel, "DDP", old_ddp)
    with pytest.raises(RuntimeError, match="supporting init_sync=False"):
        parallel._wrap_ddp(
            nn.Linear(4, 4), _args(), SimpleNamespace(device=torch.device("cpu")), torch.float32
        )

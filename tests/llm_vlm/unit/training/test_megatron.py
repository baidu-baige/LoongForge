# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run Megatron configuration and training contracts in the Megatron test environment."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from loongforge.models.catalog import (
    DiffusionModelFamilies, MODEL_CONFIG_REGISTRY, TrainingEngine, get_config_from_model_name,
)

_MODELS = MODEL_CONFIG_REGISTRY[TrainingEngine.MEGATRON]
_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module", autouse=True)
def runtime():
    pytest.importorskip("transformer_engine")
    pytest.importorskip("megatron.training")
    from loongforge.engines.megatron import parser

    return parser


@pytest.fixture(autouse=True)
def reset_parser(monkeypatch, runtime):
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf.basecontainer import BaseContainer

    from loongforge.engines.megatron.utils import global_vars

    monkeypatch.syspath_prepend(str(_ROOT / "tools"))
    monkeypatch.setenv("LOONGFORGE_PATH", str(_ROOT))
    for name, value in dict(OMPI_COMM_WORLD_RANK=-1, OMPI_COMM_WORLD_SIZE=-1, RANK=1, WORLD_SIZE=2).items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    for name in ("_GLOBAL_ARGS_DICT", "_GLOBAL_HYDRA_CONFIG", "_GLOBAL_MODEL_CONFIG", "_GLOBAL_DATA_CONFIG"):
        monkeypatch.setattr(global_vars, name, None)
    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 42)
    monkeypatch.setattr(global_vars, "_GLOBAL_LOONGFORGE_TOKENIZER", SimpleNamespace(tokenizer=tokenizer))
    hydra = GlobalHydra.instance()
    monkeypatch.setattr(hydra, "hydra", None)
    monkeypatch.setattr(BaseContainer, "_resolvers", BaseContainer._resolvers.copy())
    runtime.register_custom_resolvers()


class _FamilyMismatch(AssertionError):
    pass


@pytest.mark.parametrize("family,name", [
    pytest.param(family, name, marks=pytest.mark.xfail(
        name in {"internlm2.5-8b", "internlm2.5-20b"}, strict=True, raises=_FamilyMismatch,
        reason="InternLM 2.5 declares an unregistered model_type",
    ))
    for family, names in _MODELS.items() for name in names
])
def test_megatron_schema(family, name, runtime, monkeypatch):
    import hydra
    from megatron.core.transformer import TransformerConfig
    from omegaconf import OmegaConf
    from loongforge.engines.megatron.utils.global_vars import get_model_config
    from loongforge.models.common.vlm_model_config import VLMModelConfig

    directory, stem = get_config_from_model_name(name)
    with hydra.initialize_config_dir(config_dir=directory, version_base=None):
        cfg = hydra.compose(config_name=stem)
        resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    actual = resolved.get("model", resolved)["model_type"]
    if (family, actual) == ("internlm2.5", "internlm"):
        raise _FamilyMismatch(f"{family} declares {actual}")
    assert actual == family
    # The parser checks hardware capabilities for grouped GEMM and VLM defaults.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *args: SimpleNamespace(major=8, minor=0))
    monkeypatch.setattr(sys, "argv", [
        "train.py", "--model-name", name, "--micro-batch-size", "1", "--seq-length", "128",
        "--max-position-embeddings", "128", "--bf16", "--no-rope-fusion", "--moe-token-dispatcher-type", "alltoall",
    ])
    args = runtime.parse_train_args()
    runtime.parse_args_from_config(args)
    assert isinstance(get_model_config(), (TransformerConfig, VLMModelConfig))


def test_registered_phases(monkeypatch, runtime):
    from loongforge.training import trainer_builder

    engine = TrainingEngine.MEGATRON
    monkeypatch.setattr(runtime, "parse_train_args", lambda: SimpleNamespace(model_family="", training_phase=""))
    trainer_builder.ENGINES[engine]()
    registry = trainer_builder.TRAINERS_BY_ENGINE[engine]
    for family in _MODELS:
        phases = {"pretrain"} if family in DiffusionModelFamilies.names() else {"pretrain", "sft"}
        for phase in phases:
            assert callable(registry[family.lower()][phase])


@pytest.mark.parametrize("chunk", [False, True])
def test_masked_loss_and_chunk_scaling(monkeypatch, chunk):
    from loongforge.training.llm import sft_llm as sft

    args = SimpleNamespace(
        check_for_nan_in_loss_and_grad=False, check_for_spiky_loss=False, calculate_per_token_loss=False,
        chunkpipe_group_total_tokens=8, chunkpipe_step_num_groups=3, context_parallel_size=1,
        legacy_reporting_loss_reduction=False, variable_seq_lengths=False,
    )
    monkeypatch.setattr(sft, "get_args", lambda: args)
    monkeypatch.setattr(sft, "get_rerun_state_machine", lambda: None)
    monkeypatch.setattr(sft, "get_model_config", lambda: SimpleNamespace(sft_chunkpipe_mode=chunk))
    monkeypatch.setattr(sft, "get_num_microbatches", lambda: 6)
    monkeypatch.setattr(sft.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(sft.mpu, "get_data_parallel_world_size", lambda: 4)
    for valid in (0, 1):
        outputs = torch.tensor([float("inf"), float("nan"), 3.0], requires_grad=True)
        loss, *rest = sft.loss_func(torch.tensor([0, 0, valid]), outputs)
        loss.backward()
        scale = 0.5 if chunk else 1
        assert loss.item() == 3 * valid * scale
        assert outputs.grad.tolist() == [0, 0, valid * scale]
        if chunk:
            assert rest[0]["lm loss"].item() == valid
        else:
            assert rest[0].item() == valid and rest[1]["lm loss"].tolist() == [3 * valid, valid]


def test_rerun_replays_before_advancing(monkeypatch):
    from loongforge.data.dp_balance import rerun_iterator as rerun

    machine = SimpleNamespace(get_mode=lambda: rerun.RerunMode.VALIDATE_RESULTS)
    monkeypatch.setattr(rerun, "get_rerun_state_machine", lambda: machine)
    reader = iter(rerun.RerunDataIterator(iter(range(5))))
    assert [next(reader), next(reader)] == [0, 1]
    reader.rewind()
    assert [next(reader), next(reader)] == [0, 1]
    reader.advance()
    assert next(reader) == 2


def test_image_grid_positions(monkeypatch):
    from loongforge.models.omni_models import get_position_idx_func as positions

    monkeypatch.setattr(positions, "get_model_config", lambda: SimpleNamespace())
    tokens = torch.tensor([[9, 151652, 151655, 151655, 151655, 151655, 8]])
    batch = dict(tokens=tokens, attn_mask=torch.zeros_like(tokens), image_grid_thw=torch.tensor([[1, 4, 4]]))
    ids, delta = positions.get_mrope_index(batch)
    assert ids[:, 0].tolist() == [[0, 1, 2, 2, 2, 2, 4], [0, 1, 2, 2, 3, 3, 4], [0, 1, 2, 3, 2, 3, 4]]
    assert delta.item() == -2


def test_wan_latent_noise_and_timestep(monkeypatch):
    from loongforge.training.diffusion import pretrain_wan as wan

    args = SimpleNamespace(model_name="wan2-1-i2v", max_timestep_boundary=0.201, min_timestep_boundary=0.2)
    monkeypatch.setattr(wan, "get_args", lambda: args)
    # Redirect only the recipe's explicit CUDA device request.
    monkeypatch.setattr(wan, "torch", SimpleNamespace(device=lambda _: torch.device("cpu"), tensor=torch.tensor))
    latents = torch.ones(1, 2, 3, 2, 2)

    def sample(seed):
        return wan.gen_time_steps({"input_latents": latents.clone(), "seed": seed})

    step, noisy, target, weight = sample(12)
    assert step.item() == wan.scheduler.timesteps[200].item()
    assert noisy.shape == target.shape == latents.shape[1:]
    assert torch.isfinite(weight).all() and torch.isfinite(noisy).all()
    torch.testing.assert_close(sample(12), (step, noisy, target, weight), atol=0, rtol=0)
    assert not torch.equal(sample(13)[1], noisy)


def test_qwen_image_flow_match_timestep(monkeypatch):
    from loongforge.training.diffusion import pretrain_qwen_image as qwen

    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    args = SimpleNamespace(max_timestep_boundary=0.4, min_timestep_boundary=0.2)
    monkeypatch.setattr(qwen, "get_args", lambda: args)
    latents = torch.ones(1, 1, 4, 2, 2)

    def sample(seed):
        return qwen.gen_time_steps({"input_latents": latents.clone(), "seed": seed})

    step, noisy, target, scale, height, width = sample(12)
    assert noisy.shape == target.shape == (1, 4, 2, 2)
    assert (height, width) == (16, 16)
    assert torch.isfinite(noisy).all() and torch.isfinite(target).all() and torch.isfinite(scale).all()
    torch.testing.assert_close(sample(12)[:4], (step, noisy, target, scale), atol=0, rtol=0)
    assert not torch.equal(sample(13)[1], noisy)

    monkeypatch.setattr(qwen, "get_args", lambda: SimpleNamespace(max_timestep_boundary=0.25, min_timestep_boundary=0.25))
    fixed_step, *_ = sample(12)
    assert fixed_step.item() == qwen._scheduler_for_shape(16, 16).timesteps[250].item()

    monkeypatch.setattr(qwen, "get_args", lambda: SimpleNamespace(max_timestep_boundary=0.1, min_timestep_boundary=0.5))
    with pytest.raises(ValueError, match="timestep boundaries"):
        sample(12)

class _MaskedNonfinite(AssertionError):
    pass


@pytest.mark.xfail(strict=True, raises=_MaskedNonfinite, reason="InternVL multiplies masked infinity by zero")
def test_internvl_masked_loss(monkeypatch):
    from loongforge.engines.megatron import get_loss_func

    args = SimpleNamespace(check_for_nan_in_loss_and_grad=False, legacy_reporting_loss_reduction=False,
                           variable_seq_lengths=False)
    monkeypatch.setattr(get_loss_func, "get_args", lambda: args)
    outputs = torch.tensor([float("inf")], requires_grad=True)
    loss, count, metrics = get_loss_func.loss_func_internvl(torch.zeros(1), None, outputs)
    loss.backward()
    assert outputs.grad.item() == 0 and count.item() == 1
    if loss.isnan() and metrics["lm loss"][0].isnan():
        raise _MaskedNonfinite("All-masked rank produced NaN")
    assert loss.item() == 0 and metrics["lm loss"].tolist() == [0, 1]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2 inference CPU contract tests; fake core, no weights/simulator/downloads.

Official-parity checks AST-isolate the original helper/function bodies instead
of re-implementing reference algorithms. Set VPP2_OFFICIAL_ROOT to point at the
upstream checkout; without it (and no sibling checkout) only the official
parity tests are skipped while plain contract tests still run. Every
monkeypatch is scoped to a single fixture.
"""

from __future__ import annotations

import ast
from dataclasses import fields, is_dataclass
import importlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[4]
MODEL = "loongforge.models.embodied.vpp2"
NORMALIZER = "loongforge.data.embodied.vpp2.transforms.normalizer"


def _load_module(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _isolated_definitions(path, names, globals_dict=None):
    """Execute original AST definitions, dropping simulator/model top-level imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                selected.append(node)
    namespace = {"np": np, "torch": torch, "math": math, "Any": object,
                 "Optional": __import__("typing").Optional}
    namespace.update(globals_dict or {})
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    assert names <= namespace.keys(), f"Missing isolated definitions from {path}"
    return SimpleNamespace(**namespace)


@pytest.fixture
def api(monkeypatch):
    """Import the real eval modules, isolating only eager training __init__.

    BaseModelConfig, HF, Megatron and torch are not replaced. Training-package
    isolation keeps fake-core numerics CPU-only; the standalone subprocess below
    additionally checks the un-isolated standard import, so this fixture must
    not mask real import dependencies.
    """
    packages = (
        MODEL, "loongforge.data", "loongforge.data.embodied",
        "loongforge.data.embodied.vpp2",
        "loongforge.data.embodied.vpp2.transforms",
    )
    stubs = {}
    for name in packages:
        module = ModuleType(name)
        module.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        stubs[name] = module
    # Compat logic runs the original LF definition without Wan encoder imports.
    compat = _isolated_definitions(
        ROOT / "loongforge/models/embodied/vpp2/modules/checkpoint.py",
        {"ACTION_FORMAT", "_LEGACY_ACTION_FORMATS", "_LEGACY_NAMESPACES",
         "_LEGACY_TARGET_PARTS", "canonicalize_config", "action_config"},
    )
    compat_module = ModuleType(f"{MODEL}.modules.checkpoint")
    compat_module.__dict__.update(vars(compat))
    stubs[compat_module.__name__] = compat_module
    names = (
        NORMALIZER, f"{MODEL}.modeling_vpp2_infer",
        "loongforge.evaluation.embodied.factories.registry",
        "loongforge.evaluation.embodied.payload_builders.registry",
        "loongforge.evaluation.embodied.payload_builders.vpp2",
        "loongforge.evaluation.embodied.factories.vpp2_factory",
    )
    with monkeypatch.context() as scoped:
        for name, module in stubs.items():
            scoped.setitem(sys.modules, name, module)
        # Registry side effects are scoped to the re-imported registries; restore
        # only those modules instead of clearing sys.modules (torchvision/dtensor
        # operator registrations cannot survive cache eviction + reimport).
        for name in names:
            parent_name, _, child_name = name.rpartition(".")
            parent = importlib.import_module(parent_name)
            scoped.setattr(parent, child_name, None, raising=False)
            scoped.setitem(sys.modules, name, None)
            sys.modules.pop(name, None)
        norm, infer, _, _, payload, factory = [importlib.import_module(name) for name in names]
        yield SimpleNamespace(infer=infer, payload=payload, factory=factory, norm=norm)


@pytest.fixture
def official():
    root = Path(os.environ.get("VPP2_OFFICIAL_ROOT", str(ROOT.parent / "video-prediction-policy-2")))
    src = root / "src/vpp2"
    if not (src / "libero/eval_libero_single.py").is_file():
        pytest.skip("Official checkout unavailable; set VPP2_OFFICIAL_ROOT for isolated parity")
    import torchvision.transforms.functional as transforms_F

    helpers = _isolated_definitions(
        src / "libero/eval_helpers.py",
        {"_training_direct_resize", "_center_crop_resize", "compose_libero_camera_views"},
        {"transforms_F": transforms_F, "Image": __import__("PIL.Image", fromlist=["Image"])},
    )
    utils = _isolated_definitions(
        src / "libero/libero_utils.py",
        {"quat2axisangle", "invert_gripper_action", "get_libero_image"},
    )
    prompt = _isolated_definitions(src / "datasets/lerobot/robot_video_dataset.py", {"DEFAULT_PROMPT"})
    evaluate = _isolated_definitions(
        src / "libero/eval_libero_single.py",
        {"_extract_sim_state", "_normalize_proprio", "_denormalize_action", "_predict_action_chunk",
         "_get_num_video_frames"},
        {"quat2axisangle": utils.quat2axisangle, "invert_gripper_action": utils.invert_gripper_action,
         "DEFAULT_PROMPT": prompt.DEFAULT_PROMPT, "DictConfig": object, "VPP2Processor": object,
         "Image": SimpleNamespace(Image=object), "inspect": __import__("inspect")},
    )
    protocols = _isolated_definitions(src / "libero/protocols.py", {"PROTOCOLS"})
    return SimpleNamespace(helpers=helpers, utils=utils, prompt=prompt, evaluate=evaluate,
                           protocols=protocols)


def _stats():
    return {
        "action": {"default": {
            "global_min": [-2.0] * 6 + [0.0], "global_max": [4.0] * 6 + [1.0],
        }},
        "state": {"default": {
            "global_min": [-1.0] * 8, "global_max": [1.0] * 8,
        }},
    }


def _images():
    rng = np.random.default_rng(17)
    return [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
            rng.integers(0, 256, (241, 319, 3), dtype=np.uint8)]


class FakeCore:
    """Records calls only; contains and loads no numerical weights."""

    device = torch.device("cpu")
    torch_dtype = torch.bfloat16

    def __init__(self):
        self.calls = []
        self.action = torch.zeros(32, 7)
        self.action[:, -1] = torch.tensor([-1.0, -0.02, 0.0, 0.02, 1.0] * 6 + [0.0, 1.0])

    def infer_action(self, **kwargs):
        assert not torch.is_grad_enabled()
        self.calls.append(kwargs)
        return {"action": self.action.clone()}

    def load_checkpoint(self, path, **kwargs):
        self.loaded = (path, kwargs)

    def eval(self):
        self.eval_called = True
        return self

    def to(self, device):
        # Device-only move without dtype; asserts VAE fp32 / CLIP fp16 are kept.
        self.to_calls = getattr(self, "to_calls", []) + [(device,)]
        self.device = torch.device(device)
        return self


def test_plain_config_and_real_omegaconf_merge_contract(api):
    cfg = api.infer.VPP2InferConfig()
    assert is_dataclass(cfg) and type(cfg).__bases__ == (object,)
    assert api.factory.VPP2ModelFactory.model_config_cls is type(cfg)
    assert not type(cfg).__dataclass_params__.frozen
    structured = OmegaConf.merge(OmegaConf.structured(type(cfg)), {
        "model_id": "/offline/wan", "video_checkpoint_path": "/offline/video.pt",
        "dataset_statistics_path": "/offline/stats.json",
        "tokenizer_model_id": "/offline/wan/google/umt5-xxl",
    })
    restored = OmegaConf.to_object(structured)
    assert restored.tokenizer_max_len == 128
    assert restored.action_horizon == 32
    assert restored.dtype == "bfloat16"
    assert restored.model_id == "/offline/wan"
    assert restored.dataset_statistics_path == "/offline/stats.json"
    unwanted = {"init_on_meta", "training_stage", "num_layers", "hidden_size",
                "num_attention_heads", "convert_file", "peft_config", "freeze"}
    assert not unwanted & {f.name for f in fields(restored)}
    with pytest.raises(ValueError):
        OmegaConf.to_object(OmegaConf.merge(structured, {"sigma_shift": 1.0}))


@pytest.mark.parametrize("name", ["libero_standard.yaml", "libero_standard_parallel.yaml"])
def test_real_yaml_all_eval_fields_survive_omegaconf_merge(api, name):
    """Real YAML eval fields merge verbatim; no Megatron or legacy aliases."""
    path = ROOT / "examples/vpp2/eval/configs/libero" / name
    raw = OmegaConf.to_container(OmegaConf.load(path).model, resolve=True)
    model = {key: value for key, value in raw.items() if key not in {"backend", "name"}}
    known = {f.name for f in fields(api.infer.VPP2InferConfig)}
    assert set(model) <= known
    restored = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(api.infer.VPP2InferConfig), model,
    ))
    for key, value in model.items():
        assert getattr(restored, key) == value


@pytest.mark.parametrize("isolate_training_package", [False, True])
def test_subprocess_real_import_and_omegaconf_without_megatron(isolate_training_package):
    """Fresh-process import of the real wrapper/factory; LLM/Megatron forbidden.

    is_standard runs production default imports (all __init__ execute); isolated
    skips the VPP2 training-package __init__ to prove the inference module does
    not need training dependencies.
    """
    code = textwrap.dedent("""
        import importlib.abc
        import sys
        from pathlib import Path
        from types import ModuleType
        from dataclasses import fields, is_dataclass

        class RejectTrainingStack(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                non_embodied_model = (
                    fullname.startswith("loongforge.models.")
                    and not (
                        fullname == "loongforge.models.embodied"
                        or fullname.startswith("loongforge.models.embodied.")
                    )
                )
                if (
                    fullname == "megatron"
                    or fullname.startswith("megatron.")
                    or fullname == "loongforge.engines.megatron"
                    or fullname.startswith("loongforge.engines.megatron.")
                    or non_embodied_model
                ):
                    raise AssertionError("Unexpected training-stack import: " + fullname)
                return None

        sys.meta_path.insert(0, RejectTrainingStack())
        root = Path(sys.argv[1])
        sys.path.insert(0, str(root))
        if sys.argv[2] == "isolated":
            package = ModuleType("loongforge.models.embodied.vpp2")
            package.__path__ = [str(root / "loongforge/models/embodied/vpp2")]
            sys.modules[package.__name__] = package

        from loongforge.models.embodied.vpp2.modeling_vpp2_infer import (
            VPP2InferConfig, VPP2InferModel, build_libero_normalizer,
        )
        from loongforge.evaluation.embodied.factories.vpp2_factory import VPP2ModelFactory
        from loongforge.evaluation.embodied.factories.registry import MODEL_CONFIG_REGISTRY, MODEL_FACTORY_REGISTRY
        from omegaconf import OmegaConf
        merged = OmegaConf.merge(OmegaConf.structured(VPP2InferConfig), {
            "model_id": "/offline/wan", "video_checkpoint_path": "/offline/video.pt",
            "dataset_statistics_path": "/offline/stats.json",
            "tokenizer_model_id": "/offline/wan/google/umt5-xxl",
        })
        cfg = OmegaConf.to_object(merged)
        assert is_dataclass(cfg) and type(cfg).__bases__ == (object,)
        assert cfg.dtype == "bfloat16" and cfg.model_id == "/offline/wan"
        assert cfg.action_horizon == 32 and cfg.tokenizer_max_len == 128
        assert VPP2ModelFactory.model_config_cls is VPP2InferConfig
        assert MODEL_CONFIG_REGISTRY["vpp2"] is VPP2InferConfig
        assert MODEL_FACTORY_REGISTRY["vpp2"] is VPP2ModelFactory
        assert VPP2InferModel.supports_batching is False
        assert not {"num_layers", "hidden_size", "num_attention_heads", "convert_file"} & {
            f.name for f in fields(cfg)
        }
        if sys.argv[2] == "standard":
            # No dataset isolation: the normalizer parent imports really run; the
            # CPU fake core still touches no model weights or simulator.
            import numpy as np
            import torch
            from loongforge.models.embodied.vpp2.modeling_vpp2_infer import _normalizer_module
            LinearNormalizer = _normalizer_module().LinearNormalizer
            stats = {
                "action": {"default": {"global_min": [-1.] * 6 + [0.],
                                       "global_max": [1.] * 7}},
                "state": {"default": {"global_min": [-1.] * 8, "global_max": [1.] * 8}},
            }
            normalizer = build_libero_normalizer(stats)
            assert isinstance(normalizer, LinearNormalizer)

            class FakeCore:
                device = torch.device("cpu")
                def infer_action(self, **kwargs):
                    assert kwargs["action_horizon"] == 32
                    return {"action": torch.zeros(32, 7)}

            wrapper = VPP2InferModel(FakeCore(), cfg, stats)
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            actions = wrapper.predict_action([[image, image]], ["warmup"], np.zeros(8), None)
            assert actions.shape == (10, 7) and np.isfinite(actions).all()
        assert not any(
            name == "megatron"
            or name.startswith(("megatron.", "loongforge.engines.megatron"))
            or (
                name.startswith("loongforge.models.")
                and not (name == "loongforge.models.embodied" or name.startswith("loongforge.models.embodied."))
            )
            for name in sys.modules
        )
        print("real_import_and_omegaconf_ok")
    """)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(ROOT),
         "isolated" if isolate_training_package else "standard"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "real_import_and_omegaconf_ok" in result.stdout


@pytest.mark.parametrize("kwargs", [
    {"sigma_shift": 1.0}, {"action_horizon": 10}, {"seed": None}, {"rand_device": "cuda"},
    {"video_seed": 42}, {"tokenizer_max_len": 512}, {"sampler": "dpm"},
    {"load_text_encoder": False}, {"action_dit_pretrained_path": "/init.pt"},
])
def test_config_rejects_nonofficial_protocol(api, kwargs):
    with pytest.raises(ValueError):
        api.infer.VPP2InferConfig(**kwargs)


def test_payload_prompt_state_camera_order_and_no_flip(api, official):
    primary, wrist = _images()
    canonical = {
        "images": {"primary": primary, "wrist": wrist},
        "instruction": "Pick UP the cup.\nThen place it on the plate",
        "state_raw": {"eef_pos": np.array([0.1, -0.3, 0.6], np.float32),
                      "eef_quat": np.array([0.0, 0.6, 0.0, -0.8], np.float32),
                      "gripper_qpos": np.array([0.037, -0.031], np.float32)},
    }
    payload = api.payload.VPP2PayloadBuilder().build(canonical, {})
    assert payload["images"][0] is primary and payload["images"][1] is wrist
    assert payload["instructions"] == [
        official.prompt.DEFAULT_PROMPT.format(task=canonical["instruction"])
    ]
    raw = canonical["state_raw"]
    reference = official.evaluate._extract_sim_state({
        "robot0_eef_pos": raw["eef_pos"], "robot0_eef_quat": raw["eef_quat"].copy(),
        "robot0_gripper_qpos": raw["gripper_qpos"],
    })
    np.testing.assert_array_equal(payload["state"], reference)
    assert payload["state"].dtype == np.float32
    assert np.linalg.norm(payload["state"][3:6]) > np.pi  # no hemisphere canonicalization
    np.testing.assert_array_equal(payload["state"][-2:], raw["gripper_qpos"])


@pytest.mark.parametrize("w", [1.0, -1.0, 1.00001, -1.00001, 0.99999994, -0.8, 0.0])
def test_quaternion_exact_float32_parity(api, official, w):
    q = np.array([0.01, -0.04, 0.1, w], dtype=np.float32)
    before = q.copy()
    expected = official.utils.quat2axisangle(q.copy()).astype(np.float32)
    np.testing.assert_array_equal(api.payload._quat_to_axisangle(q), expected)
    np.testing.assert_array_equal(q, before)


def test_native_quaternion_preserved_until_axisangle_then_cast(api, official):
    q = np.array([1e-4, 0.0, 0.0, math.sqrt(1 - 1e-8)], dtype=np.float64)
    raw = {"eef_pos": np.zeros(3, np.float32), "eef_quat": q.astype(np.float32),
           "eef_quat_native": q, "gripper_qpos": np.zeros(2, np.float32)}
    state = api.payload.encode_libero_state_ee8(raw)
    expected = official.evaluate._extract_sim_state({
        "robot0_eef_pos": raw["eef_pos"], "robot0_eef_quat": q.copy(),
        "robot0_gripper_qpos": raw["gripper_qpos"],
    })
    np.testing.assert_array_equal(state, expected)
    assert state.dtype == np.float32 and state[3] > 0
    np.testing.assert_array_equal(q, raw["eef_quat_native"])


@pytest.mark.parametrize("mode", ["uint8", "unit_float", "pixel_float", "negative_stride"])
def test_camera_exact_official_tensor_resize_and_fractional_255(api, official, mode):
    images = _images()
    if mode == "unit_float":
        images = [a.astype(np.float32) / 255.0 for a in images]
    elif mode == "pixel_float":
        images = [a.astype(np.float32) + 0.001 for a in images]
        images = [np.minimum(a, 255.0) for a in images]
    elif mode == "negative_stride":
        images = [a[::-1, ::-1] for a in images]
    expected = official.helpers.compose_libero_camera_views(
        {"image": images[0], "wrist_image": images[1]}, concatenation="horizontal",
        image_shapes=[[3, 224, 224], [3, 224, 224]], num_cameras=2,
        preprocess_mode="training_exact",
    )
    actual = api.infer.pack_libero_images([images])
    assert actual.shape == (1, 3, 224, 448) and actual.dtype == torch.float32
    np.testing.assert_array_equal(actual[0].permute(1, 2, 0).numpy(), expected)
    assert np.any(expected != np.round(expected))


def test_wrapper_protocol_shape_normalizer_and_bf16_order(api):
    core = FakeCore()
    model = api.infer.VPP2InferModel(core, api.infer.VPP2InferConfig(), _stats())
    images = _images()
    actions = model.predict_action([images], ["wrapped prompt"], np.zeros(8, np.float32), None)
    assert actions.shape == (10, 7) and actions.dtype == np.float32
    assert not model.supports_batching
    np.testing.assert_allclose(actions[:, :6], np.ones((10, 6), np.float32), rtol=0, atol=1e-7)
    np.testing.assert_array_equal(actions[:5, -1], [1.0, 1.0, 0.0, -1.0, -1.0])
    call = core.calls[-1]
    assert {k: v for k, v in call.items() if k not in {"input_image", "proprio"}} == {
        "prompt": "wrapped prompt", "action_horizon": 32, "negative_prompt": "",
        "text_cfg_scale": 1.0, "num_inference_steps": 10, "sigma_shift": 5.0,
        "seed": 42, "video_seed": 43, "rand_device": "cpu", "tiled": False,
        "num_video_frames": 17,
    }
    packed = api.infer.pack_libero_images(images)
    expected = packed.to(torch.bfloat16) * (2.0 / 255.0) - 1.0
    torch.testing.assert_close(call["input_image"], expected, rtol=0, atol=0)
    wrong = (packed * (2.0 / 255.0) - 1.0).to(torch.bfloat16)
    assert not torch.equal(wrong, expected)
    assert call["proprio"].shape == (1, 8) and call["proprio"].dtype == torch.float32
    again = model.predict_action(images, ["wrapped prompt"], np.zeros((1, 8)), _stats())
    np.testing.assert_array_equal(again, actions)


def test_wrapper_official_denorm_postprocessing_end_to_end(api, official):
    core = FakeCore()
    model = api.infer.VPP2InferModel(core, api.infer.VPP2InferConfig(), _stats())
    processor = SimpleNamespace(
        shape_meta={"action": [{"key": "default"}], "state": [{"key": "default"}]},
        normalizer=model.normalizer,
        action_state_transform=lambda batch: batch,
    )
    expected_state = official.evaluate._normalize_proprio(np.arange(8, dtype=np.float32), processor)
    model.predict_action(_images(), ["prompt"], np.arange(8, dtype=np.float32))
    torch.testing.assert_close(core.calls[-1]["proprio"], expected_state, rtol=0, atol=0)
    # Run the original _predict_action_chunk body with injected obs converter + fake core.
    func = official.evaluate._predict_action_chunk
    func.__globals__["_obs_to_model_input"] = lambda *a, **k: (
        core.calls[-1]["input_image"], expected_state, {}
    )
    cfg = OmegaConf.create({
        "seed": 42, "data": {"train": {"num_frames": 65, "action_video_freq_ratio": 4}},
        "EVALUATION": {"num_inference_steps": 10, "sigma_shift": 5.0,
                       "video_seed_offset": 0, "binarize_gripper": True},
    })
    action, _, _ = func({}, "a task", core, processor, cfg, action_horizon=32,
                        input_w=448, input_h=224, model_device="cpu")
    actual = model.predict_action(_images(), ["prompt"], np.arange(8, dtype=np.float32))
    np.testing.assert_array_equal(actual, action[:10])
    assert official.protocols.PROTOCOLS["standard"]["seed"] == 42
    assert official.protocols.PROTOCOLS["standard"]["name"] == "original2000"


@pytest.mark.parametrize("state", [None, np.zeros(7), np.zeros((2, 8)), [float("nan")] * 8])
def test_bad_state_is_rejected_before_core(api, state):
    core = FakeCore()
    model = api.infer.VPP2InferModel(core, api.infer.VPP2InferConfig(), _stats())
    with pytest.raises(ValueError):
        model.predict_action(_images(), ["prompt"], state)
    assert not core.calls


def test_batching_and_missing_camera_rejected(api):
    model = api.infer.VPP2InferModel(FakeCore(), api.infer.VPP2InferConfig(), _stats())
    for images, instructions in [([_images(), _images()], ["a", "b"]),
                                 ([_images(), _images()], ["a"]),
                                 ([_images()[0]], ["a"]),
                                 (_images(), ["a", "b"])]:
        with pytest.raises(ValueError):
            model.predict_action(images, instructions, np.zeros(8))
    with pytest.raises(ValueError):
        api.payload.VPP2PayloadBuilder().build({
            "images": {"primary": _images()[0]}, "instruction": "a", "state_raw": {},
        }, {})


@pytest.mark.parametrize("kind", ["action6", "state7", "nan", "reverse", "unknown_key"])
def test_invalid_stats_rejected(api, kind):
    stats = _stats()
    if kind == "action6":
        stats["action"]["default"]["global_min"] = [0.0] * 6
    elif kind == "state7":
        stats["state"]["default"]["global_max"] = [0.0] * 7
    elif kind == "nan":
        stats["action"]["default"]["global_max"][1] = float("nan")
    elif kind == "reverse":
        stats["state"]["default"]["global_max"][1] = -2.0
    else:
        stats["action"]["extra"] = stats["action"]["default"]
    with pytest.raises(ValueError):
        api.infer.VPP2InferModel(FakeCore(), api.infer.VPP2InferConfig(), stats)


def test_constant_dim_clamp_and_nonfinite_output(api):
    stats = _stats()
    stats["state"]["default"]["global_min"][1] = 3.0
    stats["state"]["default"]["global_max"][1] = 3.0
    core = FakeCore()
    model = api.infer.VPP2InferModel(core, api.infer.VPP2InferConfig(), stats)
    state = np.full(8, 100.0, np.float32)
    state[1] = 3.0
    model.predict_action(_images(), ["prompt"], state)
    torch.testing.assert_close(core.calls[-1]["proprio"], torch.tensor([[5., 0., 5., 5., 5., 5., 5., 5.]]))
    core.action[0, 0] = float("inf")
    with pytest.raises(ValueError):
        model.predict_action(_images(), ["prompt"], state)
    core.action = torch.zeros(10, 7)
    with pytest.raises(ValueError):
        model.predict_action(_images(), ["prompt"], state)


def _checkpoint_pair(api):
    cfg = {
        "train_mode": "action_only", "checkpoint_mode": "action_only",
        "batch_size": 32, "max_steps": 30000,
        "data": {"train": {
            "video_size": [224, 448], "num_frames": 65, "action_horizon": 32,
            "action_video_freq_ratio": 4, "concat_multi_camera": "horizontal",
            "context_len": 128, "val_set_proportion": 0, "dataset_dirs": ["a", "b", "c", "d"],
            "processor": {
                "norm_default_mode": "min/max", "use_stepwise_action_norm": False,
                "action_state_transforms": None, "norm_exception_mode": None,
                "shape_meta": {"action": [{"key": "default", "raw_shape": 7, "shape": 7}],
                               "state": [{"key": "default", "raw_shape": 8, "shape": 8}]},
            },
        }},
        "model": {
            "video_dit_config": api.infer._video_config(),
            "action_dit_config": api.infer._action_config(), "proprio_dim": 8,
            "action_visible_video_frames": 3, "action_chunk_size": 1,
            "action_only_first_frame_fast_path": True,
            "video_scheduler": {"train_sampling_strategy": "pure_noise"},
            "action_scheduler": {"train_shift": 5.0, "infer_shift": 5.0},
        },
    }
    action = {
        "format": "vpp2_wan21_action_v1", "step": 30000, "resolved_config": cfg,
        "action_expert": {"action_encoder.weight": torch.empty(512, 7)},
        "proprio_encoder": {"weight": torch.empty(4096, 8)},
        "video_checkpoint": {"path": "/unavailable/original/video.pt"},
    }
    video = {"format": "wan21_video_v1", "step": 10000, "dit": {"dummy": torch.zeros(1)}}
    return action, video


@pytest.mark.parametrize("change", ["format", "training", "initializer", "video_step", "video_format",
                                   "robodojo", "action_hidden", "state_dim"])
def test_checkpoint_rejects_unknown_training_and_robodojo(api, change):
    action, video = _checkpoint_pair(api)
    if change == "format":
        action["format"] = "unknown"
    elif change == "training":
        action["mot"] = {}
    elif change == "initializer":
        action["step"] = None
    elif change == "video_step":
        video["step"] = 9999
    elif change == "video_format":
        video["format"] = "robodojo"
    elif change == "robodojo":
        action["resolved_config"]["data"]["train"]["concat_multi_camera"] = "pretrain_tshape"
    elif change == "action_hidden":
        action["action_expert"]["action_encoder.weight"] = torch.empty(1024, 7)
    else:
        action["proprio_encoder"]["weight"] = torch.empty(4096, 16)
    with pytest.raises(ValueError):
        api.infer.validate_libero_checkpoints(action, video)


@pytest.mark.parametrize("format_name", ["vpp2_wan21_action_v1", "wan21_action_v1", "fastwam_wan21_action_v1"])
def test_official_compact_formats_supported(api, format_name):
    action, video = _checkpoint_pair(api)
    action["format"] = format_name
    api.infer.validate_libero_checkpoints(action, video)


def test_loader_exact_flags_and_explicit_video_override(api, monkeypatch):
    action, video = _checkpoint_pair(api)
    core = FakeCore()
    module = ModuleType(f"{MODEL}.modules.libero_action_model")
    constructor_calls = []

    class FakeLiberoActionModel:
        @classmethod
        def from_wan21_14b_pretrained(cls, **kwargs):
            constructor_calls.append(kwargs)
            return core

    module.LiberoActionModel = FakeLiberoActionModel
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # No fake checkpoint files: loader I/O is replaced in memory; paths have own tests.
    monkeypatch.setattr(api.infer, "require_local_path", lambda value, *a, **k: Path(value))
    stats_calls = []

    def stats_load(path):
        stats_calls.append(path)
        return _stats()

    monkeypatch.setattr(api.norm, "load_dataset_stats_from_json", stats_load)
    load_calls = []

    def load(path, **kwargs):
        load_calls.append((str(path), kwargs))
        return action if str(path) == "/offline/action.pt" else video

    monkeypatch.setattr(torch, "load", load)
    cfg = api.infer.VPP2InferConfig(model_id="/offline/wan", video_checkpoint_path="/offline/video.pt")
    model = api.infer.VPP2InferModel.from_pretrained(
        cfg, checkpoint_path="/offline/action.pt", stats_path="/offline/stats.json", device="cpu",
    )
    assert stats_calls == ["/offline/stats.json"]
    assert load_calls == [
        ("/offline/action.pt", {"map_location": "cpu", "weights_only": True, "mmap": True}),
        ("/offline/video.pt", {"map_location": "cpu", "weights_only": True, "mmap": True}),
    ]
    kwargs = constructor_calls[0]
    assert kwargs["load_text_encoder"] and kwargs["tokenizer_max_len"] == 128
    assert kwargs["skip_dit_load_from_pretrain"] and kwargs["action_dit_pretrained_path"] is None
    assert kwargs["tokenizer_model_id"] == "/offline/wan/google/umt5-xxl"
    assert kwargs["torch_dtype"] == torch.bfloat16
    assert kwargs["action_visible_video_frames"] == 3
    assert kwargs["joint_denoising_sampler"] == "euler"
    assert core.loaded == ("/offline/action.pt", {"video_checkpoint_override": "/offline/video.pt"})
    assert core.eval_called
    assert core.to_calls == [("cpu",)]
    # Generic server warmup signature; None stats reuses the loaded normalizer.
    assert model.predict_action([_images()], ["warmup"], np.zeros(8), None).shape == (10, 7)
    action["step"] = 123
    with pytest.raises(ValueError):
        api.infer.VPP2InferModel.from_pretrained(
            cfg, checkpoint_path="/offline/action.pt", stats_path="/offline/stats.json", device="cpu",
        )
    assert len(constructor_calls) == 1  # checkpoint validation precedes allocation


@pytest.mark.parametrize("value", ["", "relative/model.pt", "https://example.org/model.pt",
                                  "/definitely/nonexistent/vpp2.pt"])
def test_loader_only_accepts_explicit_existing_offline_paths(api, value):
    with pytest.raises((ValueError, FileNotFoundError)):
        api.infer.require_local_path(value, "checkpoint")


def test_factory_registry_metadata_and_warmup(api, monkeypatch):
    cfg = api.infer.VPP2InferConfig(
        model_id="/offline/wan", video_checkpoint_path="/offline/video.pt",
        dataset_statistics_path="/offline/stats.json",
    )
    model = api.infer.VPP2InferModel(FakeCore(), cfg, _stats())
    calls = []

    def from_pretrained(config, **kwargs):
        calls.append((config, kwargs))
        return model

    monkeypatch.setattr(api.factory.VPP2InferModel, "from_pretrained", from_pretrained)
    Args = sys.modules["loongforge.evaluation.embodied.servers.eval_server_config"].EvalServerArgs
    args = Args(model_type="vpp2", ckpt_path="/offline/action.pt", device="cpu")
    spec = api.factory.VPP2ModelFactory.build(cfg, args)
    assert spec.model is model
    assert spec.metadata["supports_batching"] is False
    assert spec.metadata["num_camera_views"] == 2 and spec.metadata["state_dim"] == 8
    assert spec.metadata["chunk_execute_steps"] == 10
    assert calls[0][1]["stats_path"] == "/offline/stats.json"
    registry = sys.modules["loongforge.evaluation.embodied.factories.registry"]
    assert registry.MODEL_FACTORY_REGISTRY["vpp2"] is api.factory.VPP2ModelFactory
    assert registry.MODEL_CONFIG_REGISTRY["vpp2"] is api.infer.VPP2InferConfig
    payload_registry = sys.modules["loongforge.evaluation.embodied.payload_builders.registry"]
    assert payload_registry.PAYLOAD_BUILDER_REGISTRY["vpp2"] is api.payload.VPP2PayloadBuilder
    dummy = np.zeros((224, 224, 3), np.uint8)
    spec.model.predict_action(images=[[dummy] * spec.metadata["num_camera_views"]],
                              instructions=["warmup"],
                              state=np.zeros(spec.metadata["state_dim"], np.float32), dataset_stats=None)
    args.random_init = True
    with pytest.raises(ValueError):
        api.factory.VPP2ModelFactory.build(cfg, args)
    args.random_init = False
    args.chunk_execute_steps = -1
    with pytest.raises(ValueError):
        api.factory.VPP2ModelFactory.build(cfg, args)


def test_existing_core_seeded_noise_and_euler_schedule_without_weights(api):
    """Run the original core infer_action body + scheduler; only encoders/cache swapped."""
    scheduler_module = ModuleType(f"{MODEL}.modules.scheduler")
    scheduler_path = ROOT / "loongforge/models/embodied/vpp2/modules/scheduler.py"
    spec = importlib.util.spec_from_file_location(scheduler_module.__name__, scheduler_path)
    scheduler_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scheduler_module)
    Scheduler = scheduler_module.WanContinuousFlowMatchScheduler
    tree = ast.parse((ROOT / "loongforge/models/embodied/vpp2/modules/vpp2.py").read_text())
    original_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VPP2")
    methods = [n for n in original_class.body if isinstance(n, ast.FunctionDef)
               and n.name in {"infer_action", "_sample_action_video_latents", "_unpack_action_tokens"}]
    namespace = {"torch": torch, "Optional": __import__("typing").Optional, "Any": object}
    isolated_class = ast.ClassDef(name="IsolatedCore", bases=[], keywords=[], body=methods,
                                 decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[isolated_class], type_ignores=[])),
                 "<LF core original infer_action>", "exec"), namespace)
    core = namespace["IsolatedCore"]()
    core.device = torch.device("cpu")
    core.torch_dtype = torch.bfloat16
    core.action_chunk_size = 1
    core.action_visible_video_frames = 3
    core.action_expert = SimpleNamespace(action_dim=7)
    core.video_expert = SimpleNamespace(video_attention_mask_mode="bidirectional")
    core.vae = SimpleNamespace(temporal_downsample_factor=4)
    core.proprio_dim = 8
    core.train_video_scheduler = Scheduler(num_train_timesteps=1000, shift=5.0)
    core.infer_action_scheduler = Scheduler(num_train_timesteps=1000, shift=5.0)
    core.eval = lambda: None
    core._encode_input_image_latents_tensor = lambda **k: torch.zeros(1, 16, 1, 2, 4, dtype=torch.bfloat16)
    core._encode_clip_fea_from_image = lambda image: torch.zeros(1)
    core.encode_prompt = lambda prompt: (torch.zeros(1, 128, 1), torch.ones(1, 128, dtype=torch.bool))
    core._append_proprio_to_context = lambda context, context_mask, proprio: (context, context_mask)
    noise = {}
    timesteps = []

    def cache(**kwargs):
        noise["video"] = kwargs["latents"].clone()
        return [], torch.zeros(1), 1

    def predict(**kwargs):
        noise.setdefault("action", kwargs["latents_action"].clone())
        timesteps.append(kwargs["timestep_action"].clone())
        return torch.zeros_like(kwargs["latents_action"])

    core._build_frozen_video_cache = cache
    core._predict_action_noise_with_cache = predict
    model = api.infer.VPP2InferModel(core, api.infer.VPP2InferConfig(), _stats())
    rng_before = torch.random.get_rng_state()
    model.predict_action(_images(), ["prompt"], np.zeros(8))
    assert torch.equal(rng_before, torch.random.get_rng_state())
    expected_action = torch.randn((1, 32, 7), generator=torch.Generator(device="cpu").manual_seed(42),
                                  dtype=torch.float32).to(torch.bfloat16)
    expected_video = torch.randn((1, 16, 5, 2, 4), generator=torch.Generator(device="cpu").manual_seed(43),
                                 dtype=torch.float32).to(torch.bfloat16)
    torch.testing.assert_close(noise["action"], expected_action, rtol=0, atol=0)
    torch.testing.assert_close(noise["video"], expected_video, rtol=0, atol=0)
    assert len(timesteps) == 10
    expected_t, _ = core.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=10, device="cpu", dtype=torch.bfloat16, shift_override=5.0,
    )
    torch.testing.assert_close(torch.cat(timesteps), expected_t, rtol=0, atol=0)
    first_video = noise["video"].clone()
    timesteps.clear()
    model.predict_action(_images(), ["prompt"], np.zeros(8))
    torch.testing.assert_close(noise["video"], first_video, rtol=0, atol=0)
    assert len(timesteps) == 10


# ── VPP2 RoboDojo EE16 inference wrapper & factory tests ──────────────────
def _robodojo_stats() -> dict:
    return {
        "action": {"default": {
            "global_mean": [0.1] * 16,
            "global_std": [0.5] * 16,
            "global_min": [-1.0] * 16,
            "global_max": [1.0] * 16,
        }},
        "state": {"default": {
            "global_mean": [-0.2] * 16,
            "global_std": [0.25] * 16,
            "global_min": [-1.0] * 16,
            "global_max": [1.0] * 16,
        }},
    }


def _robodojo_cfg(api):
    return api.infer.VPP2InferConfig(
        protocol="robodojo_ee16",
        skip_dit_load_from_pretrain=False,
        action_dim=16,
        proprio_dim=16,
        action_horizon=32,
        chunk_execute_steps=24,
        sigma_shift=1.0,
        seed=1,
        video_seed=1000004,
        video_dit_config=api.infer._robodojo_video_config(),
        action_dit_config=api.infer._robodojo_action_config(),
    )


def test_robodojo_ee16_config_normalizer_and_seed_schedule(api):
    calls = []

    class _FakeCore:
        device = torch.device("cpu")

        def infer_action(self, **kwargs):
            calls.append(kwargs)
            return {"action": torch.full((1, 32, 16), 2.0, dtype=torch.float32)}

    cfg = _robodojo_cfg(api)
    model = api.infer.VPP2InferModel(_FakeCore(), cfg, _robodojo_stats())
    frames_9 = [np.full((240, 416, 3), i * 10, dtype=np.uint8) for i in range(9)]
    state = np.full(16, 0.3, dtype=np.float32)

    out0 = model.predict_action([frames_9], ["wrapped"], state, None, episode_step=0)
    out24 = model.predict_action([frames_9], ["wrapped"], state, None, episode_step=24)
    out48 = model.predict_action([frames_9], ["wrapped"], state, None, episode_step=48)
    # Warmup path: 3 raw HWC views tiled x9
    raw3 = [np.zeros((224, 224, 3), dtype=np.uint8) for _ in range(3)]
    out_w = model.predict_action([raw3], ["warmup"], np.zeros(16, dtype=np.float32), None, episode_step=0)

    assert out0.shape == (24, 16) and out24.shape == (24, 16) and out48.shape == (24, 16) and out_w.shape == (24, 16)
    # z-score denorm: 2.0 * 0.5 + 0.1 = 1.1 (no binary gripper post-processing!)
    assert np.allclose(out0, 1.1, atol=1e-5)
    assert [(c["seed"], c["video_seed"], c["sigma_shift"], c["num_inference_steps"]) for c in calls[:3]] == [
        (1, 1000004, 1.0, 10),
        (2, 1000005, 1.0, 10),
        (3, 1000006, 1.0, 10),
    ]
    assert tuple(calls[0]["condition_video"].shape) == (1, 3, 9, 240, 416)
    assert tuple(calls[0]["proprio"].shape) == (1, 16)
    assert np.allclose(calls[0]["proprio"].numpy(), (0.3 - (-0.2)) / 0.25, atol=1e-5)
    with pytest.raises(ValueError, match="24-step replan boundaries"):
        model.predict_action([frames_9], ["wrapped"], state, None, episode_step=10)


def test_robodojo_ee16_checkpoint_validation(api):
    _robodojo_action_config = api.infer._robodojo_action_config
    _robodojo_video_config = api.infer._robodojo_video_config
    validate_robodojo_checkpoints = api.infer.validate_robodojo_checkpoints

    good_action = {
        "step": 100000,
        "format": "vpp2_wan21_action_v1",
        "action_expert": {"action_encoder.weight": torch.zeros(1024, 16)},
        "proprio_encoder": {"weight": torch.zeros(4096, 16)},
        "video_checkpoint": {"path": "video.pt"},
        "resolved_config": {
            "data": {"train": {
                "video_size": [240, 416],
                "video_resize_mode": "direct",
                "condition_history_frames": 8,
                "condition_history_stride": 25,
                "action_horizon": 32,
                "condition_include_episode_first": True,
                "condition_history_target_prefix": True,
                "processor": {
                    "action_output_dim": 16,
                    "proprio_output_dim": 16,
                    "norm_default_mode": "z-score",
                    "use_stepwise_action_norm": False,
                },
            }},
            "model": {
                "proprio_dim": 16,
                "action_visible_video_frames": 5,
                "video_dit_config": _robodojo_video_config(),
                "action_dit_config": _robodojo_action_config(),
            },
        },
    }
    good_video = {"step": 100000, "format": "wan21_video_v1", "dit": {"w": torch.zeros(1)}}
    validate_robodojo_checkpoints(good_action, good_video)

    bad_video = {**good_video, "step": 10000}
    with pytest.raises(ValueError, match="100k"):
        validate_robodojo_checkpoints(good_action, bad_video)


def test_robodojo_ee16_tshape_composition_matches_official_policy(api):
    """Bit-exact check of compose_robodojo_tshape_uint8 vs official video-prediction-policy-2."""
    compose_robodojo_tshape_uint8 = api.payload.compose_robodojo_tshape_uint8

    root_env = os.environ.get("VPP2_OFFICIAL_ROOT", "")
    official_src = Path(root_env) / "src" if root_env else None
    if official_src is None or not (official_src / "vpp2" / "policy.py").is_file():
        pytest.skip("set VPP2_OFFICIAL_ROOT to a video-prediction-policy-2 checkout for official parity")
    sys.path.insert(0, str(official_src))
    try:
        from vpp2.policy import _normalized_to_uint8, compose_training_condition
    finally:
        if sys.path and sys.path[0] == str(official_src):
            sys.path.pop(0)

    rng = np.random.default_rng(7)
    head = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    left = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    right = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)

    lf_u8 = compose_robodojo_tshape_uint8(head, left, right)
    off_bf16 = compose_training_condition(head, left, right).to(torch.bfloat16)
    off_u8 = _normalized_to_uint8(off_bf16).permute(1, 2, 0).numpy()
    assert np.array_equal(lf_u8, off_u8)


def test_robodojo_ee16_factory_enables_strict_step_cache(api, monkeypatch):
    """VPP2ModelFactory enables strict_episode_step_cache for robodojo_ee16 and leaves original2000 untouched."""
    Args = sys.modules["loongforge.evaluation.embodied.servers.eval_server_config"].EvalServerArgs
    monkeypatch.setattr(api.factory.VPP2InferModel, "from_pretrained", lambda *a, **kw: FakeCore())

    rd_cfg = _robodojo_cfg(api)
    rd_cfg.model_id = "/offline/wan"
    rd_cfg.video_checkpoint_path = "/offline/video.pt"
    rd_cfg.dataset_statistics_path = "/offline/stats.json"
    rd_args = Args(model_type="vpp2", ckpt_path="/offline/action.pt", device="cpu", chunk_execute_steps=24)
    rd_spec = api.factory.VPP2ModelFactory.build(rd_cfg, rd_args)
    assert rd_spec.metadata["strict_episode_step_cache"] is True

    lib_cfg = api.infer.VPP2InferConfig(
        model_id="/offline/wan", video_checkpoint_path="/offline/video.pt",
        dataset_statistics_path="/offline/stats.json",
    )
    lib_args = Args(model_type="vpp2", ckpt_path="/offline/action.pt", device="cpu", chunk_execute_steps=10)
    lib_spec = api.factory.VPP2ModelFactory.build(lib_cfg, lib_args)
    assert lib_spec.metadata["strict_episode_step_cache"] is False


def test_robodojo_ee16_disables_gradient_checkpointing_and_mixed_attn_ckpt(api, monkeypatch):
    """robodojo_ee16 forces gradient checkpointing and mixed-attn checkpointing off to match official policy.py."""
    assert api.infer._robodojo_video_config()["use_gradient_checkpointing"] is False
    assert api.infer._robodojo_action_config()["use_gradient_checkpointing"] is False

    # Config validation still accepts legacy YAML with use_gradient_checkpointing=True.
    v_true = {**api.infer._robodojo_video_config(), "use_gradient_checkpointing": True}
    a_true = {**api.infer._robodojo_action_config(), "use_gradient_checkpointing": True}
    cfg = api.infer.VPP2InferConfig(
        protocol="robodojo_ee16",
        skip_dit_load_from_pretrain=False,
        model_id="/offline/wan",
        video_checkpoint_path="/offline/video.pt",
        dataset_statistics_path="/offline/stats.json",
        tokenizer_model_id="/offline/wan/google/umt5-xxl",
        action_dim=16,
        proprio_dim=16,
        chunk_execute_steps=24,
        sigma_shift=1.0,
        num_video_frames=17,
        seed=1,
        video_seed=1000004,
        video_dit_config=v_true,
        action_dit_config=a_true,
    )

    constructor_calls = []

    class _FakeRobodojoCore:
        def __init__(self):
            self.action_expert = SimpleNamespace(load_state_dict=lambda *a, **k: None)
            self.proprio_encoder = SimpleNamespace(load_state_dict=lambda *a, **k: None)

        def to(self, *_a, **_k):
            return self

        def eval(self):
            return self

    core = _FakeRobodojoCore()
    vpp2_mod = ModuleType(f"{MODEL}.modules.vpp2")

    class _FakeVPP2:
        @classmethod
        def from_wan21_14b_pretrained(cls, **kwargs):
            constructor_calls.append(kwargs)
            return core

    vpp2_mod.VPP2 = _FakeVPP2
    monkeypatch.setitem(sys.modules, vpp2_mod.__name__, vpp2_mod)
    monkeypatch.setattr(api.infer, "require_local_path", lambda value, *a, **k: Path(value))
    monkeypatch.setattr(api.infer, "validate_robodojo_checkpoints", lambda *a, **k: None)
    monkeypatch.setattr(api.norm, "load_dataset_stats_from_json", lambda _p: _robodojo_stats())
    monkeypatch.setattr(
        torch,
        "load",
        lambda path, **kw: (
            {"action_expert": {}, "proprio_encoder": {}}
            if str(path) == "/offline/action.pt"
            else {"dit": {}}
        ),
    )
    api.infer.VPP2InferModel.from_pretrained(
        cfg, checkpoint_path="/offline/action.pt", stats_path="/offline/stats.json", device="cpu",
    )
    assert len(constructor_calls) == 1
    kwargs = constructor_calls[0]
    assert kwargs["video_dit_config"]["use_gradient_checkpointing"] is False
    assert kwargs["action_dit_config"]["use_gradient_checkpointing"] is False
    assert kwargs["mot_checkpoint_mixed_attn"] is False


def test_loongforge_server_warmup_flag_toggle(monkeypatch, tmp_path):
    """loongforge_server.main respects server.warmup=false and defaults to running warmup when omitted."""
    import sys as _sys
    import yaml as _yaml
    from loongforge.evaluation.embodied.servers import loongforge_server

    for warmup_val, expect_warmup in ((False, False), (None, True), (True, True)):
        cfg_file = tmp_path / f"cfg_{warmup_val}.yaml"
        server_block = {
            "host": "127.0.0.1",
            "port": 62200,
            "health_port": 62201,
            "ckpt_path": "/offline/action.pt",
            "random_init": False,
        }
        if warmup_val is not None:
            server_block["warmup"] = warmup_val
        cfg_file.write_text(_yaml.safe_dump({"server": server_block, "model": {"model_type": "vpp2"}}), encoding="utf-8")

        warmed = []
        served = []

        class _Spec:
            model = object()
            metadata = {"action_dim": 16}

        class _Args:
            loongforge_root = ""
            ckpt_path = "/offline/action.pt"
            random_init = False
            dataset_statistics_path = ""
            model_type = "vpp2"
            health_port = 62201
            port = 62200
            exit_when_idle_sec = 0.0
            idle_exit = {}

        class _FakePolicy:
            def __init__(self, **kw):
                self.metadata = kw["metadata"]

        class _FakeServer:
            def __init__(self, **kw):
                pass

            def serve_forever(self):
                served.append(True)

        monkeypatch.setattr(_sys, "argv", ["loongforge_server.py", "--config", str(cfg_file)])
        monkeypatch.setattr(loongforge_server, "parse_eval_server_config", lambda _p: (_Args(), {}))
        monkeypatch.setattr(loongforge_server, "build_model_spec", lambda _a, _m: _Spec())
        monkeypatch.setattr(loongforge_server, "_release_loader_cached_memory", lambda: None)
        monkeypatch.setattr(loongforge_server, "_warmup_model", lambda _s: warmed.append(True))
        monkeypatch.setattr(loongforge_server, "GenericPredictActionPolicy", _FakePolicy)
        monkeypatch.setattr(loongforge_server, "start_health_server", lambda *_a: None)
        monkeypatch.setattr(loongforge_server, "PolicyServer", _FakeServer)

        loongforge_server.main()
        assert bool(warmed) is expect_warmup
        assert served == [True]


@pytest.mark.parametrize("protocol", ["original2000", "robodojo_ee16"])
def test_from_pretrained_prechecks_mutable_config_default_tokenizer_and_wan_files(
    api, monkeypatch, tmp_path, protocol,
):
    """from_pretrained must re-validate mutated configs, default tokenizer overrides, and Wan files before reading stats."""
    model_dir = tmp_path / "wan"
    default_tok = model_dir / "google" / "umt5-xxl"
    other_tok = tmp_path / "other_tok"
    default_tok.mkdir(parents=True)
    other_tok.mkdir(parents=True)
    action_pt = tmp_path / "action.pt"
    video_pt = tmp_path / "video.pt"
    stats_json = tmp_path / "dataset_stats.json"
    for f in (action_pt, video_pt, stats_json):
        f.write_bytes(b"placeholder")
    wan_files = (
        "Wan2.1_VAE.pth",
        "models_t5_umt5-xxl-enc-bf16.pth",
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    )
    for name in wan_files:
        (model_dir / name).write_bytes(b"placeholder")

    stats_calls = []
    monkeypatch.setattr(api.norm, "load_dataset_stats_from_json", lambda p: stats_calls.append(p))

    def _make_cfg():
        if protocol == "robodojo_ee16":
            cfg = _robodojo_cfg(api)
            cfg.model_id = str(model_dir)
            cfg.video_checkpoint_path = str(video_pt)
            cfg.dataset_statistics_path = str(stats_json)
            cfg.tokenizer_model_id = ""
            return cfg
        return api.infer.VPP2InferConfig(
            model_id=str(model_dir),
            video_checkpoint_path=str(video_pt),
            dataset_statistics_path=str(stats_json),
            tokenizer_model_id="",
        )

    # 1. Post-construction mutation of frozen fields must fail before touching stats/weights.
    mutated = _make_cfg()
    mutated.seed = 9
    with pytest.raises(ValueError):
        api.infer.VPP2InferModel.from_pretrained(
            mutated, checkpoint_path=str(action_pt), stats_path=str(stats_json), device="cpu",
        )
    assert stats_calls == []

    # 2. Unset tokenizer_model_id still resolves model_id/google/umt5-xxl and rejects differing overrides.
    cfg_tok = _make_cfg()
    with pytest.raises(ValueError, match="tokenizer override"):
        api.infer.VPP2InferModel.from_pretrained(
            cfg_tok, checkpoint_path=str(action_pt), stats_path=str(stats_json),
            device="cpu", tokenizer_path=str(other_tok),
        )
    assert stats_calls == []

    Args = sys.modules["loongforge.evaluation.embodied.servers.eval_server_config"].EvalServerArgs
    exec_steps = 24 if protocol == "robodojo_ee16" else 10
    bad_args = Args(
        model_type="vpp2", ckpt_path=str(action_pt), dataset_statistics_path=str(stats_json),
        device="cpu", chunk_execute_steps=exec_steps, tokenizer_path=str(other_tok),
    )
    with pytest.raises(ValueError, match="tokenizer override"):
        api.factory.VPP2ModelFactory.build(cfg_tok, bad_args)
    assert stats_calls == []

    # 3. Missing required Wan2.1 encoder weights (VAE / T5 / CLIP) must fail before reading stats.
    (model_dir / "Wan2.1_VAE.pth").unlink()
    cfg_missing_vae = _make_cfg()
    with pytest.raises(FileNotFoundError, match="Wan2.1_VAE.pth"):
        api.infer.VPP2InferModel.from_pretrained(
            cfg_missing_vae, checkpoint_path=str(action_pt), stats_path=str(stats_json), device="cpu",
        )
    assert stats_calls == []

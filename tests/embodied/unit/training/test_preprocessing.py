# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real preprocessing and cache reads with small CPU tensors and local files."""

from dataclasses import replace
import hashlib
import importlib.util
from itertools import islice
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BatchFeature, PreTrainedTokenizerFast, Qwen2VLImageProcessor

from loongforge.data.embodied import dataloader
from loongforge.engines.torch.distributed import DistributedContext
from tests.embodied.unit.training.recipes import build_recipe


def _write_local_tokenizer(root: Path) -> tuple[Path, PreTrainedTokenizerFast]:
    """Create a minimal offline tokenizer and image/FAST processor config on disk."""
    tok_dir = root / "tok"
    vocab = {
        "<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3,
        "<|propri|>": 4, "<|action|>": 5, "<|image_pad|>": 6,
        "<|video_pad|>": 7, "<|vision_start|>": 8, "<|vision_end|>": 9,
        "Task:": 10, "pick": 11, "Action:": 12, "State:": 13,
    }
    tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        additional_special_tokens=[
            "<|propri|>", "<|action|>", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
        ],
        chat_template="{{ messages[0]['content'] }}",
    )
    fast.save_pretrained(tok_dir)
    (tok_dir / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "CLIPImageProcessor",
        "size": {"shortest_edge": 16},
        "crop_size": {"height": 16, "width": 16},
    }))
    (tok_dir / "processor_config.json").write_text(json.dumps({
        "scale": 10.0, "vocab_size": 16, "min_token": 0,
    }))
    return tok_dir, fast


def test_fastwam_video_and_cached_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = build_recipe("fastwam", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    trainer.model_cfg = replace(
        trainer.model_cfg, action_horizon=2, tokenizer_max_len=3,
        video_dit_config={**trainer.model_cfg.video_dit_config, "text_dim": 4},
    )
    trainer.data_cfg = replace(
        trainer.data_cfg, image_size=8, camera_layout="horizontal2",
        norm_stats_path=None, text_embedding_cache_dir=None,
    )
    prompt = "A video recorded during the test"
    mask = torch.tensor([False, True])

    def dataset(*args) -> list:
        return [{
            "observation.images.a": torch.zeros(3, 3, 8, 8),
            "observation.images.b": torch.ones(3, 3, 8, 8),
            "action": torch.ones(2, 7), "action_is_pad": mask, "prompt": prompt,
        } for _ in range(2)]

    monkeypatch.setattr(dataloader, "_build_dataset", dataset)

    def batch():
        return next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))

    plain = batch()
    assert plain.video.shape == (2, 3, 3, 8, 16)
    assert (plain.video[..., :8] == -1).all() and (plain.video[..., 8:] == 1).all()
    assert torch.equal(plain.action_is_pad, mask.expand(2, -1))
    assert plain.context.count_nonzero() == 0
    trainer.data_cfg = replace(trainer.data_cfg, text_embedding_cache_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Missing FastWAM"):
        batch()
    path = tmp_path / (hashlib.sha1(prompt.encode()).hexdigest() + ".pt")
    # Supply the same text features through the dataset and the file-backed collator.
    context = torch.arange(12).reshape(3, 4).float()
    valid = torch.tensor([True, True, False])
    loader = trainer._build_dataloaders()["vla"]
    examples = [loader.dataset[i] for i in range(2)]
    for example in examples:
        example.update(context=context.masked_fill(~valid[:, None], 0), context_mask=torch.ones_like(valid))
    direct = loader.collate_fn(examples).to(torch.device("cpu"))
    torch.save({"context": context, "mask": valid}, path)
    cached = batch()
    assert torch.equal(cached.video, plain.video)
    assert torch.equal(cached.action, plain.action)
    assert cached.context[0, 1, 3] == 7 and cached.context[:, 2].count_nonzero() == 0
    for field in ("context", "context_mask", "action", "action_is_pad", "video"):
        assert torch.equal(getattr(cached, field), getattr(direct, field))

    def update(inputs):
        weight = torch.nn.Parameter(torch.tensor(0.5))
        opt = torch.optim.SGD([weight], lr=0.01)
        prediction = weight * inputs.context[inputs.context_mask].mean()
        loss = (prediction - inputs.action[~inputs.action_is_pad]).square().mean()
        loss.backward()
        opt.step()
        assert weight.item() != 0.5
        return loss.detach(), weight.detach()

    torch.testing.assert_close(update(direct), update(cached), atol=0, rtol=0)
    torch.save({"context": torch.ones(3, 4)}, path)
    with pytest.raises(KeyError, match="missing context/mask"):
        batch()


def test_dreamzero_latent_and_prompt_cache(tmp_path: Path) -> None:
    pytest.importorskip("lerobot")
    from loongforge.data.embodied.dreamzero.dataset._precomputed_cache_mixin import _DreamZeroPrecomputedCacheMixin
    from loongforge.models.embodied.dreamzero.precomputed_cache.config import (
        DreamZeroPrecomputedCacheConfig, DreamZeroPrecomputedFeatureConfig,
    )

    dataset = _DreamZeroPrecomputedCacheMixin()
    dataset._dreamzero_precomputed_artifact_checked = False
    dataset._dreamzero_precomputed_artifact = None
    keys = ("video_latents", "first_frame_latents", "prompt_embs")
    features = {k: DreamZeroPrecomputedFeatureConfig(enabled=True, batch_key="cached_" + k) for k in keys}
    dataset.precomputed_cache_config = DreamZeroPrecomputedCacheConfig(
        enabled=True, cache_dir=str(tmp_path), cache_template="{index}.pt", **features,
    )

    def attach() -> dict:
        return dataset._maybe_attach_precomputed_features({}, index=7, trajectory_id=1, base_index=2)

    assert attach() == {}
    features["video_latents"] = replace(features["video_latents"], required=True)
    dataset.precomputed_cache_config = replace(dataset.precomputed_cache_config, first_frame_only=True, **features)
    assert dataset._decode_first_video_frame_only()
    with pytest.raises(FileNotFoundError):
        attach()
    payload = {key: torch.full((2, 3), float(i)) for i, key in enumerate(keys)}
    torch.save(payload, tmp_path / "7.pt")
    torch.testing.assert_close(attach(), {"cached_" + k: v for k, v in payload.items()}, rtol=0, atol=0)


@pytest.mark.parametrize("name", ["lingbot_va_robotwin", "lingbot_va_libero"])
def test_lingbot_latent_padding(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = build_recipe(name, tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, pad_to_multiple=4)

    class Latents:
        def __len__(self) -> int:
            return 2

        def estimate_sample_cost(self, index: int) -> int:
            return index + 2

        def __getitem__(self, index: int) -> dict:
            frames = index + 2
            return dict(
                latents=torch.ones(2, frames, 2, 2), actions=torch.ones(3, frames, 1, 1),
                actions_mask=torch.ones(3, frames, 1, 1), frame_ids=list(range(frames)), text_emb=torch.ones(frames, 2),
            )

    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: Latents())
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch.latents.shape == (2, 2, 4, 4, 4)
    assert batch.actions_mask.dtype == torch.bool
    assert torch.equal(batch.actions_mask, batch.actions.bool())
    assert sorted(batch.actions_mask.sum((1, 2, 3, 4)).tolist()) == [6, 9]
    assert sorted(batch.frame_ids.tolist()) == [[0, 1, -1], [0, 1, 2]]
    assert sorted(batch.text_emb.sum((1, 2)).tolist()) == [4, 6]


def test_vpp2_normalization_and_text_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = build_recipe("vpp2", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    stats = {"default": {"global_min": [-2, -2], "global_max": [2, 2]}}
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"action": stats, "state": stats}))
    trainer.data_cfg = replace(
        trainer.data_cfg, image_size=8, context_len=3, norm_stats_path=str(path), delta_action_dim_mask=[True, False],
        text_embedding_cache_dir=str(tmp_path), text_embedding_cache_tag="tiny",
    )
    prompt = "A video recorded in a test"

    def dataset(*args) -> list:
        return [{
            "observation.images.image": torch.ones(3, 3, 8, 8),
            "observation.images.wrist_image": torch.zeros(3, 3, 8, 8),
            "action": torch.ones(2, 2), "observation.state": torch.ones(2),
            "image_is_pad": [False] * 3, "action_is_pad": [False, True], "task": prompt, "index": i,
        } for i in range(2)]

    monkeypatch.setattr(dataloader, "_build_dataset", dataset)
    cache = tmp_path / (hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len3.tiny.pt")
    with pytest.raises(FileNotFoundError, match="Missing VPP2"):
        next(iter(trainer._build_dataloaders()["vla"]))
    torch.save({"context": torch.ones(3, 4, dtype=torch.bfloat16), "mask": torch.tensor([1, 1, 0])}, cache)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch.context.dtype == torch.bfloat16
    assert batch.context[:, -1].count_nonzero() == 0 and (batch.context[:, :2] == 1).all()
    assert batch.action.tolist() == [[[0.5, 0.5], [0.0, 0.5]]] * 2
    assert batch.video.shape == (2, 3, 3, 8, 16)


def test_explicit_robodojo_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.models.catalog import get_config_path

    config = Path(get_config_path("vpp2")).with_name("vpp2_robodojo.yaml")
    trainer = build_recipe(
        "vpp2", tmp_path, monkeypatch, "--config-file", str(config), "--dataset-strategy", "vpp2_robodojo",
        "--distributed-strategy", "deepspeed", "--no-check-for-nan-in-loss-and-grad", "--no-async-save",
        "--deepspeed-config", str(config.parents[3] / "examples/vpp2/deepspeed_robodojo_zero2.json"),
    )
    trainer.ctx = DistributedContext()
    assert trainer.data_cfg.pipeline
    samples = [{"action": torch.full((2, 3), i), "nested": {"index": i}} for i in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: samples)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch.action.shape == (2, 2, 3)
    assert torch.equal(batch.action[:, 0, 0], batch.to_sample()["nested"]["index"])


def test_dreamzero_transform_and_collator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_dir, _ = _write_local_tokenizer(tmp_path)
    trainer = build_recipe("dreamzero_libero_wan22_5b", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir),
                           "--dataset-path", str(tmp_path))
    trainer.ctx = DistributedContext()
    from loongforge.data.embodied.dreamzero import builder
    from loongforge.data.embodied.dreamzero.dataset.modality_configs import EMBODIMENT_TAG_TO_ID
    from loongforge.data.embodied.dreamzero.transforms import dreamzero_collator as dzc

    transform = dzc.DreamTransform(
        embodiment_tag=dzc.EmbodimentTag.LIBERO_SIM, embodiment_tag_mapping=EMBODIMENT_TAG_TO_ID,
        tokenizer_path=str(tok_dir), default_instruction="pick", max_length=24,
        state_horizon=1, action_horizon=4, max_state_dim=16, max_action_dim=16, precomputed_video_latents=True,
    )
    raw = {
        "video": np.ones((2, 2, 8, 8, 3), dtype=np.uint8) * 127,
        "state": np.ones((1, 8), dtype=np.float32),
        "action": np.ones((4, 7), dtype=np.float32) * 0.5,
        "annotation.task": "pick",
        "video_latents": np.full((2, 4, 2, 2), 3.0, dtype=np.float32),
    }

    class _DreamBase(list):
        modality_configs = {"video": SimpleNamespace(modality_keys=["ext", "wrist"])}

    base = _DreamBase([transform.apply_single(dict(raw)) for _ in range(2)])
    monkeypatch.setattr(builder, "DreamZeroLeRobotDataset", lambda **kw: base)
    monkeypatch.setattr(builder, "_build_dreamzero_transforms", lambda **kw: None)
    monkeypatch.setattr(builder, "DreamZeroLeRobotMixtureDataset", lambda data_mixture, **kw: data_mixture[0][0])
    trainer.data_cfg = replace(trainer.data_cfg, sampler_type="distributed", max_text_length=24)
    wrapped = builder.build_dreamzero_dataset(trainer.model_cfg, trainer.data_cfg, trainer.training_args)
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: wrapped)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch["images"].shape == (2, 2, 8, 16, 3)
    assert batch["video_latents"].shape == (2, 2, 4, 2, 2) and (batch["video_latents"] == 3.0).all()
    assert batch["state_mask"][:, :, :8].all() and not batch["state_mask"][:, :, 8:].any()
    assert batch["action_mask"][:, :, :7].all() and not batch["action_mask"][:, :, 7:].any()
    assert batch["text"].shape == (2, 24)


def test_pi05_multiview_discretization_and_collation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_dir, _ = _write_local_tokenizer(tmp_path)
    trainer = build_recipe("pi05", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir))
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, image_size=8, num_images=2, max_token_len=12)

    class _PiDataset(list):
        meta = SimpleNamespace(stats={
            "action": {"mean": [0.0] * 7, "std": [1.0] * 7, "q01": [-1.0] * 7, "q99": [1.0] * 7},
            "observation.state": {"mean": [0.0] * 7, "std": [1.0] * 7, "q01": [-1.0] * 7, "q99": [1.0] * 7},
        })

    ds = _PiDataset([{
        "observation.images.cam0": torch.ones(3, 8, 8) * 0.5,
        "observation.state": torch.zeros(7),
        "action": torch.ones(trainer.model_cfg.action_horizon, 7) * 0.25,
        "task": "pick",
    } for _ in range(2)])
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: ds)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert len(batch.images_list) == 2 and batch.images_list[0].shape == (2, 3, 8, 8)
    assert [m.tolist() for m in batch.img_masks] == [[True, True], [False, False]]
    assert (batch.images_list[1] == -1.0).all()
    assert batch.input_ids.shape == (2, 12) and batch.attention_mask.dtype == torch.bool
    assert batch.actions.shape == (2, trainer.model_cfg.action_horizon, trainer.model_cfg.max_action_dim)


def test_xvla_image_language_and_domain_collation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_dir, _ = _write_local_tokenizer(tmp_path)
    trainer = build_recipe("xvla", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir))
    trainer.ctx = DistributedContext()
    samples = [{
        "observation.images.cam0": torch.ones(3, 16, 16) * 0.5,
        "observation.state": torch.ones(7),
        "action": torch.ones(trainer.model_cfg.action_horizon, 7),
        "task": "pick",
        "robot_type": "widowx",
    } for _ in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: samples)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch["image_input"].shape == (2, 3, 3, 16, 16)
    assert batch["image_mask"].tolist() == [[True, False, False], [True, False, False]]
    assert batch["domain_id"].dtype == torch.long and batch["domain_id"].shape == (2,)
    assert "robot_type" not in batch
    # Verify precomputed image_input path is idempotent against online image encoding.
    precomputed = [{
        "image_input": batch["image_input"][i].clone(),
        "image_mask": batch["image_mask"][i].clone(),
        "observation.state": torch.ones(7),
        "action": torch.ones(trainer.model_cfg.action_horizon, 7),
        "task": "pick",
        "robot_type": "widowx",
    } for i in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: precomputed)
    cached = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    torch.testing.assert_close(cached["image_input"], batch["image_input"], rtol=0, atol=0)
    assert torch.equal(cached["image_mask"], batch["image_mask"])


def test_cosmos3_deferred_gpu_tail_matches_eager_augmentation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import loongforge.data.embodied.cosmos3.transforms.cosmos3_action_transform  # noqa: F401
    import loongforge.data.embodied.cosmos3.transforms.cosmos3_preprocessor  # noqa: F401
    from loongforge.data.embodied.cosmos3.droid_lerobot_dataset import (
        build_image_augmentor, compose_concat_view, format_video_uint8,
    )

    tok_dir, _ = _write_local_tokenizer(tmp_path)
    trainer = build_recipe("cosmos3_nano", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir),
                           "--deterministic-mode")
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, max_text_tokens=16, action_chunk_length=4, target_h=64, target_w=64)
    stack_u8 = torch.randint(0, 256, (15, 3, 16, 16), dtype=torch.uint8)
    rng_state = torch.Generator().manual_seed(7).get_state()
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng_state)
        augmented = build_image_augmentor(16, 16)(stack_u8.float() / 255.0)
    eager_video = format_video_uint8(compose_concat_view(augmented, 5, 10))
    eager_ds = [{"video": eager_video.clone(), "action": torch.ones(5, 8), "ai_caption": "pick"} for _ in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: eager_ds)
    eager_batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))

    trainer.data_cfg = replace(trainer.data_cfg, use_image_augmentation=True, colorjitter_on_gpu=True)
    deferred_ds = [{
        "video_stack": stack_u8.clone(), "video_shape": eager_video.shape, "view_split": (5, 10),
        "video_rng_state": rng_state.clone(), "action": torch.ones(5, 8), "ai_caption": "pick",
    } for _ in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: deferred_ds)
    deferred_batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert deferred_batch.video_pipeline is not None
    tail_video = deferred_batch.video_pipeline(
        deferred_batch.video_stacks[0], *deferred_batch.view_splits[0],
        deferred_batch.video_ops[0], deferred_batch.video_rng_states[0],
    )
    assert torch.equal(eager_batch.videos[0], tail_video)
    assert eager_batch.actions[0].shape == (5, trainer.model_cfg.max_action_dim)
    assert deferred_batch.sequence_plans[0].has_action


def test_vlda_quantile_norm_and_missing_camera_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.vlda.transforms import vlda_transform as vt

    tok_dir = tmp_path / "sp"
    tok_dir.mkdir()
    if importlib.util.find_spec("sentencepiece") is not None:
        import sentencepiece as spm

        spm.SentencePieceTrainer.Train(
            sentence_iterator=iter(["Task: pick, State: 0 1 2 3 4 5 6 7 8 9;\nAction: "]),
            model_prefix=str(tok_dir / "tokenizer"), vocab_size=32, model_type="char",
            bos_id=1, eos_id=2, unk_id=0, pad_id=3,
        )
    else:
        monkeypatch.setattr(
            vt, "VLDATokenizer",
            lambda path, max_len: (lambda prompt, state=None: (
                torch.ones(max_len, dtype=torch.long), torch.ones(max_len, dtype=torch.bool),
            )),
        )
    trainer = build_recipe("vlda", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir))
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, image_size=8, max_token_len=16)

    class _VldaDataset(list):
        fingerprint = "fixture"
        meta = SimpleNamespace(stats={
            trainer.data_cfg.state_key: {"q01": [-1.0] * 14, "q99": [1.0] * 14, "mean": [0.0] * 14, "std": [1.0] * 14},
            trainer.data_cfg.action_key: {"q01": [-1.0] * 14, "q99": [1.0] * 14, "mean": [0.0] * 14, "std": [1.0] * 14},
        })

        def __getitem__(self, key):
            return super().__getitem__(key[0] if isinstance(key, tuple) else key)

    ds = _VldaDataset([{
        "images": [np.ones((8, 8, 3), dtype=np.uint8) * 64, None, np.zeros((8, 8, 3), dtype=np.uint8)],
        "state": np.zeros(14, dtype=np.float32),
        "actions": np.ones((4, 14), dtype=np.float32) * 0.5,
        "prompt": "pick",
    } for _ in range(2)])
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: ds)
    batch = next(iter(dataloader.build_dataloader(
        trainer.model_cfg, trainer.data_cfg, trainer.training_args, trainer.ctx,
    ))).to(torch.device("cpu"))
    assert batch.state.shape == (2, trainer.model_cfg.max_state_dim)
    assert batch.actions.shape == (2, 4, trainer.model_cfg.max_action_dim)
    assert batch.image_masks["base_0_rgb"].tolist() == [True, True]
    assert batch.image_masks["left_wrist_0_rgb"].tolist() == [False, False]
    assert batch.image_masks["right_wrist_0_rgb"].tolist() == [True, True]


def test_wall_oss_grounding_nan_mask_and_moe_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.wall_oss_0_5.transforms.wall_oss_0_5_collator import WallOss05Preprocessor

    tok_dir, fast = _write_local_tokenizer(tmp_path)
    trainer = build_recipe("wall_oss_0_5", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir))
    km = trainer.data_cfg.key_mappings
    stats_path = tmp_path / "wall_stats.json"
    stats_path.write_text(json.dumps({"norm_stats": {
        km["action"]: {"q01": [-1.0] * 7, "q99": [1.0] * 7},
        km["state"]: {"q01": [-1.0] * 7, "q99": [1.0] * 7},
    }}))
    trainer.data_cfg = replace(trainer.data_cfg, norm_stats_path=str(stats_path), max_length=256)
    processor = SimpleNamespace(
        image_processor=Qwen2VLImageProcessor(min_pixels=28 * 28, max_pixels=56 * 56), tokenizer=fast,
    )
    monkeypatch.setitem(WallOss05Preprocessor._processor_cache, str(tok_dir), processor)
    trainer.ctx = DistributedContext()
    samples = [{
        **{raw_k: torch.rand(3, 28, 28) for raw_k in km["camera"]},
        km["state"]: torch.tensor([0.0, float("nan"), 0.5, 0.0, 0.0, 0.0, 0.0]),
        km["action"]: torch.ones(trainer.model_cfg.action_horizon, 7),
        "task": "pick <point>14, 14</point>",
    } for _ in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: samples)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch["action_chunk"].shape == (2, trainer.model_cfg.action_horizon, trainer.model_cfg.action_dim)
    assert batch["agent_pos_mask"][0, 0, :3].tolist() == [1.0, 0.0, 1.0]
    assert torch.isfinite(batch["proprioception"]).all()
    assert batch["moe_token_types"].any().item()


def test_giga_brain07_transform_and_collator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_dir, _ = _write_local_tokenizer(tmp_path)
    trainer = build_recipe("giga_brain07", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    stats_path = tmp_path / "giga_stats.json"
    stats_path.write_text(json.dumps({"norm_stats": {
        "observation.state": {"q01": [-1.0] * 14, "q99": [1.0] * 14, "mean": [0.0] * 14, "std": [1.0] * 14},
        "action": {"q01": [-1.0] * 14, "q99": [1.0] * 14, "mean": [0.0] * 14, "std": [1.0] * 14},
    }}))
    trainer.data_cfg = replace(
        trainer.data_cfg, norm_stats_path=str(stats_path), tokenizer_model_path=str(tok_dir),
        fast_tokenizer_path=str(tok_dir), resize_hw=[8, 8], max_length=24, enable_image_aug=False,
    )
    cams = list(trainer.data_cfg.camera_keys)
    samples = [{
        **{cam: torch.ones(3, 8, 8) * 0.5 for cam in cams},
        "observation.state": torch.zeros(14),
        "action": torch.ones(50, 14) * 0.25,
        "action_is_pad": torch.zeros(50, dtype=torch.bool),
        "task": "pick",
        "meta": SimpleNamespace(info={"robot_type": trainer.data_cfg.robot_type, "fps": 30}),
    } for _ in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: samples)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch["action"].shape == (2, 50, 32)
    assert batch["observation.state"].shape == (2, 32)
    assert batch["lang_tokens"].shape == (2, 24)
    assert batch["action_loss_mask"].any().item()


def test_lingbot_vla_v2_preprocessor_wraps_packed_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.models.embodied.lingbot_vla_v2 import upstream_adapter

    trainer = build_recipe("lingbot_vla_v2", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    if importlib.util.find_spec("lingbotvla") is None:
        monkeypatch.setattr(
            upstream_adapter, "resolve_vla_data_collator",
            lambda: lambda: (lambda exs: {k: torch.stack([e[k] for e in exs]) for k in exs[0]}),
        )
    samples = [{"input_ids": torch.tensor([1, 2]), "actions": torch.ones(4, 7)} for _ in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: samples)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert set(batch.data) == {"input_ids", "actions"}
    assert batch.data["actions"].shape == (2, 4, 7)


def test_groot_n1d6_feature_transform_and_preprocessor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.gr00t_n1_6.transforms import gr00t_collator as g6c

    trainer = build_recipe("gr00t_n1_6", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    monkeypatch.setattr(g6c, "Gr00tN1d6DataCollator", lambda **kw: (lambda exs: BatchFeature(data={"inputs": {
        "action": torch.from_numpy(np.stack([e["action"] for e in exs])),
        "action_mask": torch.from_numpy(np.stack([e["action_mask"] for e in exs])),
        "action_is_pad": torch.from_numpy(np.stack([e["action_is_pad"] for e in exs])),
        "state": torch.from_numpy(np.stack([e["state"] for e in exs])),
        "embodiment_id": torch.from_numpy(np.stack([e["embodiment_id"] for e in exs])),
        "input_ids": torch.ones(len(exs), 4, dtype=torch.long),
    }})))
    trainer.data_cfg = replace(trainer.data_cfg, embodiment_tag="libero_panda", use_processor_image_size=True)
    s8 = {"mean": [0.0] * 8, "std": [1.0] * 8, "min": [-1.0] * 8, "max": [1.0] * 8, "q01": [-1.0] * 8, "q99": [1.0] * 8}
    s7 = {"mean": [0.0] * 7, "std": [1.0] * 7, "min": [-1.0] * 7, "max": [1.0] * 7, "q01": [-1.0] * 7, "q99": [1.0] * 7}

    class _G6Dataset(list):
        already_transformed = False
        meta = SimpleNamespace(stats={"observation.state": s8, "action": s7})

    ds = _G6Dataset([{
        "observation.images.image": np.ones((1, 8, 8, 3), dtype=np.uint8) * 64,
        "observation.state": np.ones((1, 8), dtype=np.float32),
        "action": np.ones((4, 7), dtype=np.float32),
        "task": "pick",
    } for _ in range(2)])
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: ds)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch.actions.shape == batch.action_mask.shape == (2, 16, 29)
    assert batch.state.shape == (2, 1, 29)
    assert batch.action_mask[:, :4, :7].eq(1).all() and batch.action_mask[:, 4:].eq(0).all()


def test_groot_n1d7_sample_and_sharded_prefetch_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import loongforge.models.embodied.gr00t_n1_7  # noqa: F401
    from loongforge.data.embodied.gr00t_n1_7 import gr00t_n1_7_dataset as groot
    from loongforge.data.embodied.gr00t_n1_7.transforms import gr00t_collator as g7c
    from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_transform import EMBODIMENT_STAT_CONFIGS

    trainer = build_recipe("gr00t_n1_7", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    monkeypatch.setattr(g7c, "Gr00tN1d7DataCollator", lambda **kw: (lambda exs: BatchFeature(data={"inputs": {
        "action": torch.from_numpy(np.stack([e["action"] for e in exs])),
        "action_mask": torch.from_numpy(np.stack([e["action_mask"] for e in exs])),
        "action_is_pad": torch.from_numpy(np.stack([e["action_is_pad"] for e in exs])),
        "state": torch.from_numpy(np.stack([e["state"] for e in exs])),
        "embodiment_id": torch.from_numpy(np.stack([e["embodiment_id"] for e in exs])),
        "pixel_values": torch.stack([
            torch.from_numpy(np.asarray(img).copy()) for e in exs for img in e["vlm_content"]["images"]
        ]),
    }})))
    trainer.data_cfg = replace(
        trainer.data_cfg, embodiment_tag="libero_sim", groot_preprocess_mode="sample",
        state_dropout_prob=0.5, image_target_size=[16, 16], image_crop_size=[16, 16],
    )
    s8 = {"mean": [0.0] * 8, "std": [1.0] * 8, "min": [-1.0] * 8, "max": [1.0] * 8, "q01": [-1.0] * 8, "q99": [1.0] * 8}
    s7 = {"mean": [0.0] * 7, "std": [1.0] * 7, "min": [-1.0] * 7, "max": [1.0] * 7, "q01": [-1.0] * 7, "q99": [1.0] * 7}

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(exist_ok=True)
    (meta_dir / "modality.json").write_text(json.dumps(EMBODIMENT_STAT_CONFIGS["libero_sim"]["modality_meta"]))

    class _G7Dataset(list):
        root = tmp_path
        dataset_path = tmp_path
        already_transformed = False
        modality = EMBODIMENT_STAT_CONFIGS["libero_sim"]["modality_meta"]
        video_key_mapping = {}
        _step_index = []
        _episodes = [{"episode_index": i, "length": 3} for i in range(2)]
        info = {"features": {
            "observation.images.image": {"shape": [16, 16, 3]},
            "observation.images.wrist_image": {"shape": [16, 16, 3]},
        }}
        meta = SimpleNamespace(stats={"observation.state": s8, "action": s7}, info=info)

    raw_samples = [{
        "observation.images.image": np.full((1, 16, 16, 3), 80 + i, dtype=np.uint8),
        "observation.images.wrist_image": np.full((1, 16, 16, 3), 40 + i, dtype=np.uint8),
        "observation.state": np.ones((1, 8), dtype=np.float32) * 0.5,
        "action": np.ones((4, 7), dtype=np.float32) * 0.25,
        "task": "pick",
    } for i in range(6)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: _G7Dataset(raw_samples))
    sample_batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert sample_batch.actions.shape[0] == 2 and sample_batch.state.shape[0] == 2

    # Verify multi-thread shard prefetch produces bit-identical stochastic replay across runs.
    monkeypatch.setattr(groot, "_resolve_dist_rank_world", lambda: (0, 1))
    sharded_cfg = replace(
        trainer.data_cfg, groot_preprocess_mode="sharded", preprocess_action_horizon=1,
        num_shards_per_epoch=2, shard_size=3,
    )

    def run_sharded() -> list:
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        raw = _G7Dataset(raw_samples)
        raw._transform = None
        src = groot.prepare_groot_n1d7_lerobot_dataset(raw, trainer.model_cfg, sharded_cfg, trainer.training_args)
        monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: src)
        sharded_trainer = type(trainer)(trainer.training_args, trainer.model_cfg, sharded_cfg)
        sharded_trainer.ctx = DistributedContext()
        return [b.to(torch.device("cpu")) for b in islice(sharded_trainer._build_dataloaders()["vla"], 3)]

    first, second = run_sharded(), run_sharded()
    assert len(first) == 3
    for left, right in zip(first, second):
        assert torch.equal(left.state, right.state)
        assert torch.equal(left.actions, right.actions)
        assert torch.equal(left.pixel_values, right.pixel_values)

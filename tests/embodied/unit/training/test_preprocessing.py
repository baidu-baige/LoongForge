# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real preprocessing and cache reads with small CPU tensors and local files."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
import torch

from loongforge.data.embodied import dataloader
from loongforge.engines.torch.distributed import DistributedContext
from tests.embodied.unit.training.recipes import build_recipe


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
    torch.save({"context": torch.ones(3, 4), "mask": torch.tensor([1, 1, 0])}, path)
    cached = batch()
    assert torch.equal(cached.video, plain.video)
    assert torch.equal(cached.action, plain.action)
    assert (cached.context[:, :2] == 1).all() and (cached.context[:, 2] == 0).all()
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


@pytest.mark.parametrize("side", ["left", "right"])
def test_sft_chunk_padding_and_bridge(side: str) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from loongforge.data.llm.sft_data_collator import DataCollatorForSupervisedDataset

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<pad>": 0})), pad_token="<pad>", padding_side=side,
    )
    collate = DataCollatorForSupervisedDataset(
        tokenizer=tokenizer, padding=True, pad_to_multiple_of=4, chunkpipe_base_length=3, chunkpipe_mtp_num_layers=1,
    )
    samples = [
        dict(input_ids=[1, 2, 3, 4], labels=[2, 3, 4, 5], attention_mask=[1] * 4,
             loss_mask=[0, 1, 1, 1], chunk_group_size=2, group_total_tokens=6),
        dict(input_ids=[5, 6, 7, 8], labels=[6, 7, 8, 9], attention_mask=[1] * 4,
             loss_mask=[1, 1, 1, 0], chunk_group_size=1, group_total_tokens=3),
    ]
    batch = collate(samples)
    assert batch["chunk_group_size"].tolist() == [2, 1]
    assert batch["group_total_tokens"].tolist() == [6, 3]
    assert batch["input_ids"][:, -1].tolist() == [4, 8]
    assert batch["labels"][:, -1].tolist() == [5, 9]
    assert batch["loss_mask"][:, -1].tolist() == [1, 0]
    pad = 0 if side == "left" else 3
    for key in ("input_ids", "attention_mask", "loss_mask"):
        assert batch[key][:, pad].count_nonzero() == 0
    assert (batch["labels"][:, pad] == -100).all()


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

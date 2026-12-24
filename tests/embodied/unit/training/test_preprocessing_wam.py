# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real video/world-action preprocessing, cache lookup and deferred-tail checks."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loongforge.data.embodied import dataloader
from loongforge.engines.torch.distributed import DistributedContext
from tests.embodied.unit.training.media_fixtures import write_local_tokenizer
from tests.embodied.unit.training.recipes import build_recipe


def test_fastwam_video_and_cached_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.fastwam.transforms.fastwam_collator import _model_id_to_enc_id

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
    prompts = ("A video recorded picking the red cube", "A video recorded placing the blue cup")
    masks = (torch.tensor([False, True]), torch.tensor([False, False]))
    actions = (torch.full((2, 7), 0.75), torch.full((2, 7), -0.5))

    def dataset(*args) -> list:
        return [{
            "observation.images.a": torch.full((3, 3, 8, 8), 0.0 if i == 0 else 0.25),
            "observation.images.b": torch.full((3, 3, 8, 8), 1.0 if i == 0 else 0.75),
            "action": actions[i].clone(), "action_is_pad": masks[i].clone(),
            "image_is_pad": torch.tensor([False, False, i == 0]), "prompt": prompts[i],
        } for i in range(2)]

    monkeypatch.setattr(dataloader, "_build_dataset", dataset)

    def batch():
        return next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))

    plain = batch()
    assert plain.video.shape == (2, 3, 3, 8, 16)
    assert (plain.video[0, ..., :8] == -1).all() and (plain.video[0, ..., 8:] == 1).all()
    assert torch.equal(plain.action_is_pad, torch.stack(masks))
    assert plain.context.count_nonzero() == 0

    trainer.data_cfg = replace(trainer.data_cfg, text_embedding_cache_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Missing FastWAM"):
        batch()

    # Exercise both primary SHA-256 (.t5_len3.<enc_id>.pt) and legacy SHA-1 (.pt) cache lookup.
    enc_id = _model_id_to_enc_id(trainer.model_cfg.model_id)
    path0 = tmp_path / f"{hashlib.sha256(prompts[0].encode()).hexdigest()}.t5_len3.{enc_id}.pt"
    path1 = tmp_path / f"{hashlib.sha1(prompts[1].encode()).hexdigest()}.pt"
    ctx0 = torch.arange(12).reshape(3, 4).float()
    ctx1 = torch.arange(12, 24).reshape(3, 4).float()
    valid0 = torch.tensor([True, True, False])
    valid1 = torch.tensor([True, False, False])
    torch.save({"context": ctx0, "mask": valid0}, path0)
    torch.save({"context": ctx1, "mask": valid1}, path1)
    cached = batch()

    # Independent reference passing pre-encoded context directly through the collator.
    loader = trainer._build_dataloaders()["vla"]
    examples = [loader.dataset[i] for i in range(2)]
    examples[0].update(context=ctx0.masked_fill(~valid0[:, None], 0), context_mask=torch.ones_like(valid0))
    examples[1].update(context=ctx1.masked_fill(~valid1[:, None], 0), context_mask=torch.ones_like(valid1))
    direct = loader.collate_fn(examples).to(torch.device("cpu"))

    assert not torch.equal(cached.context[0], cached.context[1])
    assert cached.context[0, 1, 3] == 7 and cached.context[0, 2].count_nonzero() == 0
    assert cached.context[1, 0, 3] == 15 and cached.context[1, 1:].count_nonzero() == 0
    for field in ("context", "context_mask", "action", "action_is_pad", "image_is_pad", "video"):
        assert torch.equal(getattr(cached, field), getattr(direct, field))

    def step_update(inputs):
        weight = torch.nn.Parameter(torch.tensor(0.5))
        opt = torch.optim.SGD([weight], lr=0.01)
        prediction = weight * inputs.context[inputs.context_mask].mean()
        loss = (prediction - inputs.action[~inputs.action_is_pad]).square().mean()
        loss.backward()
        opt.step()
        return loss.detach(), (weight.detach() - 0.5)

    loss_ref, delta_ref = step_update(direct)
    loss_hit, delta_hit = step_update(cached)
    assert delta_hit.item() != 0.0
    torch.testing.assert_close((loss_hit, delta_hit), (loss_ref, delta_ref), atol=0, rtol=0)

    torch.save({"context": torch.ones(3, 4)}, path0)
    with pytest.raises(KeyError, match="missing context/mask"):
        batch()


def test_fastwam_video_loss_mask_and_all_pad_guard() -> None:
    """Analytic check for FastWAM temporal downsampling mask and all-padding microbatch safety."""
    pytest.importorskip("transformer_engine")
    from loongforge.models.embodied.fastwam.mot.fastwam import FastWAM

    stub = SimpleNamespace(vae=SimpleNamespace(temporal_downsample_factor=4))
    # 9 pixel frames -> 1 initial + 2 tail latent steps (= 3 steps); sample 1 is 100% padded.
    pred = torch.tensor([
        [[[[1.0]], [[3.0]], [[5.0]]]],
        [[[[2.0]], [[4.0]], [[6.0]]]],
    ])  # [B=2, C=1, T=3, H=1, W=1]
    target = torch.zeros_like(pred)
    image_is_pad = torch.tensor([
        [False, False, False, False, False, True, True, True, True],
        [True] * 9,
    ])
    with_init = FastWAM._compute_video_loss_per_sample(
        stub, pred, target, image_is_pad, include_initial_video_step=True,
    )
    # Sample 0 valid latent steps: t=0 (1^2=1) and t=1 (3^2=9) -> mean 5.0; sample 1 all-pad -> exact 0.0 (non-NaN).
    torch.testing.assert_close(with_init, torch.tensor([5.0, 0.0]), atol=0, rtol=0)

    without_init = FastWAM._compute_video_loss_per_sample(
        stub, pred[:, :, 1:], target[:, :, 1:], image_is_pad, include_initial_video_step=False,
    )
    torch.testing.assert_close(without_init, torch.tensor([9.0, 0.0]), atol=0, rtol=0)

    with pytest.raises(ValueError, match="Cannot align"):
        FastWAM._compute_video_loss_per_sample(
            stub, pred, target, torch.zeros((2, 6), dtype=torch.bool), include_initial_video_step=True,
        )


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


def test_dreamzero_real_transform_builder_and_collator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise DreamZero's real _build_dreamzero_transforms pipeline + precomputed cache mixin."""
    from loongforge.data.embodied.dreamzero import builder
    from loongforge.data.embodied.dreamzero.dataset._precomputed_cache_mixin import _DreamZeroPrecomputedCacheMixin
    from loongforge.data.embodied.dreamzero.schema.lerobot import (
        DatasetMetadata, DatasetModalities, DatasetStatisticalValues, DatasetStatistics,
        EmbodimentTag, StateActionMetadata, VideoMetadata,
    )
    from loongforge.models.embodied.dreamzero.precomputed_cache.config import (
        DreamZeroPrecomputedCacheConfig, DreamZeroPrecomputedFeatureConfig,
    )

    tok_dir, _ = write_local_tokenizer(tmp_path)
    trainer = build_recipe("dreamzero_libero_wan22_5b", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir),
                           "--dataset-path", str(tmp_path))
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(
        trainer.data_cfg, sampler_type="distributed", max_text_length=24,
        image_height=8, image_width=8, enable_color_jitter=False,
    )
    cache_cfg = DreamZeroPrecomputedCacheConfig(
        enabled=True, cache_dir=str(tmp_path), cache_template="{index}.pt",
        video_latents=DreamZeroPrecomputedFeatureConfig(enabled=True, required=True, batch_key="video_latents"),
    )
    for idx in range(2):
        torch.save({"video_latents": torch.full((2, 4, 2, 2), 3.0 + idx)}, tmp_path / f"{idx}.pt")
    monkeypatch.setattr(builder, "build_precomputed_cache_config", lambda _cfg: cache_cfg)

    class _RawDreamDataset(_DreamZeroPrecomputedCacheMixin):
        def __init__(self, transforms=None, precomputed_cache_config=None, **kw):
            self.transforms = transforms
            self.precomputed_cache_config = precomputed_cache_config
            self._dreamzero_precomputed_artifact_checked = False
            self._dreamzero_precomputed_artifact = None
            self.modality_configs = kw["modality_configs"]
            v_keys = self.modality_configs["video"].modality_keys
            s_keys = self.modality_configs["state"].modality_keys
            a_keys = self.modality_configs["action"].modality_keys

            def stat(dim):
                return DatasetStatisticalValues(
                    mean=np.zeros(dim), std=np.ones(dim), min=np.full(dim, -1.0), max=np.full(dim, 1.0),
                    q01=np.full(dim, -1.0), q99=np.full(dim, 1.0),
                )

            meta = DatasetMetadata(
                statistics=DatasetStatistics(
                    state={k.split(".", 1)[1]: stat(8) for k in s_keys},
                    action={k.split(".", 1)[1]: stat(7) for k in a_keys},
                ),
                modalities=DatasetModalities(
                    video={k.split(".", 1)[1]: VideoMetadata(resolution=(8, 8), channels=3, fps=10.0) for k in v_keys},
                    state={k.split(".", 1)[1]: StateActionMetadata(absolute=True, shape=(8,), continuous=True) for k in s_keys},
                    action={k.split(".", 1)[1]: StateActionMetadata(absolute=False, shape=(7,), continuous=True) for k in a_keys},
                ),
                embodiment_tag=EmbodimentTag.LIBERO_SIM,
            )
            self.transforms.set_metadata(meta)
            self.transforms.train()
            self._items = [{
                **{k: np.full((2, 8, 8, 3), 100 + 20 * i, dtype=np.uint8) for k in v_keys},
                **{k: np.full((1, 8), 0.25 + 0.25 * i, dtype=np.float32) for k in s_keys},
                **{k: np.full((trainer.model_cfg.action_horizon, 7), 0.2 + 0.1 * i, dtype=np.float32) for k in a_keys},
                "annotation.human.action.task_description": ["pick" if i == 0 else "place"],
            } for i in range(2)]

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> dict:
            item = dict(self._items[idx])
            item = self._maybe_attach_precomputed_features(item, index=idx, trajectory_id=0, base_index=idx)
            return self.transforms(item)

    monkeypatch.setattr(builder, "DreamZeroLeRobotDataset", _RawDreamDataset)
    monkeypatch.setattr(builder, "DreamZeroLeRobotMixtureDataset", lambda data_mixture, **kw: data_mixture[0][0])
    wrapped = builder.build_dreamzero_dataset(trainer.model_cfg, trainer.data_cfg, trainer.training_args)
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: wrapped)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch["images"].shape == (2, 2, 8, 16, 3)
    assert batch["video_latents"].shape == (2, 2, 4, 2, 2)
    paired = sorted(
        (
            int(batch["images"][r, 0, 0, 0, 0].item()),
            float(batch["video_latents"][r, 0, 0, 0, 0].item()),
            round(float(batch["state"][r, 0, 0].item()), 4),
            round(float(batch["action"][r, 0, 0].item()), 4),
            11 in batch["text"][r].tolist(),
            14 in batch["text"][r].tolist(),
        )
        for r in range(2)
    )
    assert paired == [
        (100, 3.0, 0.25, 0.2, True, False),
        (120, 4.0, 0.5, 0.3, False, True),
    ]
    assert batch["state_mask"][:, :, :8].all() and not batch["state_mask"][:, :, 8:].any()
    assert batch["action_mask"][:, :, :7].all() and not batch["action_mask"][:, :, 7:].any()
    assert batch["text"].shape == (2, 24)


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
    paired = sorted(
        (
            float(batch.latents[r].sum().item()),
            int(batch.actions_mask[r].sum().item()),
            batch.frame_ids[r].tolist(),
            float(batch.text_emb[r].sum().item()),
        )
        for r in range(2)
    )
    assert paired == [
        (16.0, 6, [0, 1, -1], 4.0),
        (24.0, 9, [0, 1, 2], 6.0),
    ]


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
    prompts = ("A video recorded picking the block", "A video recorded placing the block")

    def dataset(*args) -> list:
        return [{
            "observation.images.image": torch.full((3, 3, 8, 8), 1.0 if i == 0 else 0.0),
            "observation.images.wrist_image": torch.zeros(3, 3, 8, 8),
            "action": torch.full((2, 2), 1.0 if i == 0 else -1.0),
            "observation.state": torch.ones(2),
            "image_is_pad": [False] * 3, "action_is_pad": [False, True], "task": prompts[i], "index": i,
        } for i in range(2)]

    monkeypatch.setattr(dataloader, "_build_dataset", dataset)
    with pytest.raises(FileNotFoundError, match="Missing VPP2"):
        next(iter(trainer._build_dataloaders()["vla"]))
    for i, prompt in enumerate(prompts):
        cache = tmp_path / (hashlib.sha256(prompt.encode()).hexdigest() + ".t5_len3.tiny.pt")
        torch.save({"context": torch.full((3, 4), 1.0 + i, dtype=torch.bfloat16), "mask": torch.tensor([1, 1, 0])}, cache)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert batch.context.dtype == torch.bfloat16
    assert batch.context[:, -1].count_nonzero() == 0
    paired = sorted(
        (
            batch.action[r].tolist(),
            float(batch.context[r, 0, 0].float().item()),
            float(batch.video[r, 0, 0, 0, 0].item()),
        )
        for r in range(2)
    )
    assert paired == [
        ([[-0.5, -0.5], [0.0, -0.5]], 2.0, -1.0),
        ([[0.5, 0.5], [0.0, 0.5]], 1.0, 1.0),
    ]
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


def test_cosmos3_deferred_gpu_tail_matches_eager_augmentation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import loongforge.data.embodied.cosmos3.transforms.cosmos3_action_transform  # noqa: F401
    import loongforge.data.embodied.cosmos3.transforms.cosmos3_preprocessor  # noqa: F401
    from loongforge.data.embodied.cosmos3.droid_lerobot_dataset import (
        build_image_augmentor, compose_concat_view, format_video_uint8,
    )

    tok_dir, _ = write_local_tokenizer(tmp_path)
    trainer = build_recipe("cosmos3_nano", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir),
                           "--deterministic-mode", "--no-sampler-shuffle")
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, max_text_tokens=16, action_chunk_length=4, target_h=64, target_w=64)

    # Use two distinct samples and distinct RNG states so swaps or empty materialization cannot pass.
    stacks = [
        torch.randint(0, 128, (15, 3, 16, 16), dtype=torch.uint8, generator=torch.Generator().manual_seed(11)),
        torch.randint(128, 256, (15, 3, 16, 16), dtype=torch.uint8, generator=torch.Generator().manual_seed(29)),
    ]
    rng_states = [
        torch.Generator().manual_seed(7).get_state(),
        torch.Generator().manual_seed(19).get_state(),
    ]
    splits = [(5, 10), (5, 10)]
    eager_videos = []
    for stack_u8, rng_state, split in zip(stacks, rng_states, splits):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(rng_state)
            augmented = build_image_augmentor(16, 16)(stack_u8.float() / 255.0)
        eager_videos.append(format_video_uint8(compose_concat_view(augmented, *split)))

    eager_ds = [{
        "video": eager_videos[i].clone(), "action": torch.full((5, 8), 0.5 + i), "ai_caption": "pick" if i == 0 else "place",
    } for i in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: eager_ds)
    eager_batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))

    trainer.data_cfg = replace(trainer.data_cfg, use_image_augmentation=True, colorjitter_on_gpu=True)
    deferred_ds = [{
        "video_stack": stacks[i].clone(), "video_shape": eager_videos[i].shape, "view_split": splits[i],
        "video_rng_state": rng_states[i].clone(), "action": torch.full((5, 8), 0.5 + i),
        "ai_caption": "pick" if i == 0 else "place",
    } for i in range(2)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: deferred_ds)
    raw_deferred = next(iter(trainer._build_dataloaders()["vla"]))
    assert raw_deferred.videos is None and raw_deferred.video_pipeline is not None
    assert len(raw_deferred.video_stacks) == 2

    rng_before = torch.get_rng_state()
    deferred_batch = raw_deferred.to(torch.device("cpu"))
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Assert directly on the materialized .videos delivered to the model across all samples.
    assert isinstance(deferred_batch.videos, list)
    assert len(deferred_batch.videos) == len(eager_batch.videos) == 2
    assert not torch.equal(eager_batch.videos[0], eager_batch.videos[1])
    for actual_video, expected_video in zip(deferred_batch.videos, eager_batch.videos):
        assert actual_video.dtype == expected_video.dtype == torch.uint8
        assert torch.equal(actual_video, expected_video)
    assert eager_batch.actions[0].shape == (5, trainer.model_cfg.max_action_dim)
    assert all(plan.has_action for plan in deferred_batch.sequence_plans)

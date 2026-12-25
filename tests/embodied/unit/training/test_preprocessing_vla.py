# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Real VLA preprocessing, collation and sharded replay checks with local offline fixtures."""

from dataclasses import replace
import importlib.util
import io
import json
from pathlib import Path
import random
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from transformers import Qwen2VLImageProcessor

from loongforge.data.embodied import dataloader
from loongforge.engines.torch.distributed import DistributedContext
from tests.embodied.unit.training.media_fixtures import OfflineVLMProcessor, uniform_stats, write_local_tokenizer
from tests.embodied.unit.training.recipes import build_recipe


def test_pi05_multiview_discretization_and_collation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_dir, _ = write_local_tokenizer(tmp_path)
    trainer = build_recipe("pi05", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir))
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, image_size=8, num_images=2, max_token_len=12)

    class _PiDataset(list):
        meta = SimpleNamespace(stats={"action": uniform_stats(7), "observation.state": uniform_stats(7)})

    ds = _PiDataset([{
        "observation.images.cam0": torch.ones(3, 8, 8) * (0.25 + 0.25 * i),
        "observation.state": torch.full((7,), 0.1 * i),
        "action": torch.ones(trainer.model_cfg.action_horizon, 7) * (0.25 + 0.1 * i),
        "task": "pick" if i == 0 else "Task: place",
    } for i in range(2)])
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: ds)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert len(batch.images_list) == 2 and batch.images_list[0].shape == (2, 3, 8, 8)
    assert [m.tolist() for m in batch.img_masks] == [[True, True], [False, False]]
    assert (batch.images_list[1] == -1.0).all()
    assert batch.input_ids.shape == (2, 12) and batch.attention_mask.dtype == torch.bool
    assert batch.actions.shape == (2, trainer.model_cfg.action_horizon, trainer.model_cfg.max_action_dim)
    paired = sorted(
        (
            round(float(batch.images_list[0][r, 0, 0, 0].item()), 4),
            round(float(batch.actions[r, 0, 0].item()), 4),
            11 in batch.input_ids[r].tolist(),
            14 in batch.input_ids[r].tolist(),
        )
        for r in range(2)
    )
    assert paired[0][0] < paired[1][0]
    assert paired[0][1] < paired[1][1]
    assert (paired[0][2], paired[0][3]) == (True, False)
    assert (paired[1][2], paired[1][3]) == (False, True)


def test_xvla_online_and_precomputed_image_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.models.embodied.xvla.xvla_processor import XVLAImageProcessorCore

    tok_dir, _ = write_local_tokenizer(tmp_path)
    trainer = build_recipe("xvla", tmp_path, monkeypatch, "--tokenizer-path", str(tok_dir))
    trainer.ctx = DistributedContext()
    img_a = torch.full((3, 16, 16), 0.25)
    img_b0 = torch.full((3, 16, 16), 0.6)
    img_b1 = torch.full((3, 16, 16), 0.8)
    online_samples = [
        {
            "observation.images.cam0": img_a.clone(),
            "observation.state": torch.full((7,), 0.2),
            "action": torch.full((trainer.model_cfg.action_horizon, 7), 0.3),
            "task": "pick", "robot_type": "widowx",
        },
        {
            "observation.images.cam0": img_b0.clone(),
            "observation.images.cam1": img_b1.clone(),
            "observation.state": torch.full((7,), 0.7),
            "action": torch.full((trainer.model_cfg.action_horizon, 7), 0.9),
            "task": "Task: place", "robot_type": "widowx",
        },
    ]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: online_samples)
    online_batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert online_batch["image_input"].shape == (2, 3, 3, 16, 16)
    assert online_batch["image_mask"].tolist() == [[True, False, False], [True, True, False]]
    assert not torch.equal(online_batch["image_input"][0], online_batch["image_input"][1])
    assert online_batch["domain_id"].dtype == torch.long and online_batch["domain_id"].shape == (2,)
    assert "robot_type" not in online_batch

    # Encode independently via XVLAImageProcessorCore and attach a poison raw image to prove short-circuiting.
    core = XVLAImageProcessorCore(tokenizer_path=str(tok_dir), num_views=3)
    enc0 = core._encode_single([core._to_pil(img_a)])
    enc1 = core._encode_single([core._to_pil(img_b0), core._to_pil(img_b1)])
    precomputed_samples = [
        {
            "image_input": enc0["image_input"], "image_mask": enc0["image_mask"],
            "observation.images.cam0": "must_not_be_decoded",
            "observation.state": torch.full((7,), 0.2),
            "action": torch.full((trainer.model_cfg.action_horizon, 7), 0.3),
            "task": "pick", "robot_type": "widowx",
        },
        {
            "image_input": enc1["image_input"], "image_mask": enc1["image_mask"],
            "observation.images.cam0": "must_not_be_decoded",
            "observation.state": torch.full((7,), 0.7),
            "action": torch.full((trainer.model_cfg.action_horizon, 7), 0.9),
            "task": "Task: place", "robot_type": "widowx",
        },
    ]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: precomputed_samples)
    cached_batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    for key in ("image_input", "image_mask", "input_ids", "proprio", "action", "domain_id"):
        torch.testing.assert_close(cached_batch[key], online_batch[key], rtol=0, atol=0)


def _write_vlda_dataset(root: Path, state_key: str, action_key: str, cams: tuple[str, str, str]) -> Path:
    ds_root = root / "vlda_ds"
    meta_dir = ds_root / "meta"
    chunk_dir = ds_root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True)
    chunk_dir.mkdir(parents=True)

    features = {cam: {"dtype": "image"} for cam in cams if cam}
    (meta_dir / "info.json").write_text(json.dumps({
        "codebase_version": "v2.1",
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": features,
    }))
    (meta_dir / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 20}) + "\n")
    (meta_dir / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick"}) + "\n")
    (meta_dir / "stats.json").write_text(json.dumps({state_key: uniform_stats(14), action_key: uniform_stats(14)}))

    rows = []
    for frame_idx in range(20):
        buf_base = io.BytesIO()
        Image.fromarray(np.full((8, 8, 3), 20 + frame_idx, dtype=np.uint8)).save(buf_base, format="PNG")
        buf_right = io.BytesIO()
        Image.fromarray(np.full((8, 8, 3), 100 + frame_idx, dtype=np.uint8)).save(buf_right, format="PNG")
        rows.append({
            cams[0]: {"bytes": buf_base.getvalue()},
            cams[2]: {"bytes": buf_right.getvalue()},
            state_key: np.full(14, frame_idx / 20.0, dtype=np.float32).tolist(),
            action_key: np.full(14, (frame_idx + 1) / 20.0, dtype=np.float32).tolist(),
            "task_index": 0,
            "episode_index": 0,
        })
    pd.DataFrame(rows).to_parquet(chunk_dir / "episode_000000.parquet")
    return ds_root


def test_vlda_epoch_negatives_resume_and_camera_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.vlda import VLDASampler
    from loongforge.data.embodied.vlda.transforms import vlda_transform as vt
    from loongforge.data.embodied.vlda.vlda_dataset import VLDADataset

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
    cams = ("base_rgb", "", "right_wrist_rgb")
    ds_root = _write_vlda_dataset(tmp_path, trainer.data_cfg.state_key, trainer.data_cfg.action_key, cams)
    trainer.model_cfg = replace(trainer.model_cfg, stage=2, action_horizon=2, crop_action_sequences=2)
    trainer.data_cfg = replace(
        trainer.data_cfg, image_size=8, max_token_len=16, camera_keys=cams, norm_stats_path=None,
    )
    trainer.training_args = replace(trainer.training_args, dataset_path=str(ds_root))

    # Exercise real VLDADataset + VLDASampler across epochs and mid-epoch resume.
    raw_ds = VLDADataset(ds_root, trainer.model_cfg, trainer.data_cfg, seed=trainer.training_args.seed)
    sampler = VLDASampler(raw_ds, num_replicas=2, rank=0, shuffle=True, seed=trainer.training_args.seed, drop_last=True)
    sampler.set_epoch(0)
    epoch0_keys = list(sampler)
    assert all(isinstance(k, tuple) and len(k) == 2 and k[1] == 0 for k in epoch0_keys)

    sampler.set_epoch(1)
    live_iter = iter(sampler)
    prefix = [next(live_iter) for _ in range(4)]
    assert all(isinstance(k, tuple) and len(k) == 2 and k[1] == 1 for k in prefix)
    saved_state = sampler.state_dict()
    live_tail = list(live_iter)

    restored = VLDASampler(raw_ds, num_replicas=2, rank=0, shuffle=True, seed=trainer.training_args.seed, drop_last=True)
    restored.load_state_dict(saved_state)
    restored_tail = list(restored)
    assert restored_tail == live_tail and len(restored_tail) > 0
    # Verify same frame index draws distinct stage-2 negative actions across epochs, and exact match on resume.
    sample_idx = restored_tail[0][0]
    neg_epoch0 = raw_ds[(sample_idx, 0)]["negative_indices"]
    neg_epoch1 = raw_ds[(sample_idx, 1)]["negative_indices"]
    assert not np.array_equal(neg_epoch0, neg_epoch1)
    for key_live, key_res in zip(live_tail, restored_tail):
        np.testing.assert_array_equal(raw_ds[key_live]["neg_actions"], raw_ds[key_res]["neg_actions"])

    # Exercise full dataloader with real VLDADataset + VLDATransform + VLDAPreprocessor.
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: VLDADataset(
        ds_root, trainer.model_cfg, trainer.data_cfg, seed=trainer.training_args.seed,
    ))
    loader = dataloader.build_dataloader(trainer.model_cfg, trainer.data_cfg, trainer.training_args, trainer.ctx)
    batch = next(iter(loader)).to(torch.device("cpu"))
    assert batch.state.shape == (2, trainer.model_cfg.max_state_dim)
    assert batch.actions.shape == (2, 2, trainer.model_cfg.max_action_dim)
    assert batch.neg_actions is not None and batch.neg_actions.shape[0] == 2
    assert batch.image_masks["base_0_rgb"].tolist() == [True, True]
    assert batch.image_masks["left_wrist_0_rgb"].tolist() == [False, False]
    assert batch.image_masks["right_wrist_0_rgb"].tolist() == [True, True]


def test_wall_oss_grounding_nan_mask_and_moe_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.wall_oss_0_5.transforms.wall_oss_0_5_collator import WallOss05Preprocessor

    tok_dir, fast = write_local_tokenizer(tmp_path)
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
    tok_dir, _ = write_local_tokenizer(tmp_path)
    trainer = build_recipe("giga_brain07", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    stats_path = tmp_path / "giga_stats.json"
    stats_path.write_text(json.dumps({"norm_stats": {
        "observation.state": uniform_stats(14), "action": uniform_stats(14),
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


def test_lingbot_vla_v2_preprocessor_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test LoongForge's LingbotVLAV2Preprocessor wrapper independently of the optional lingbotvla package."""
    from loongforge.models.embodied.lingbot_vla_v2 import upstream_adapter

    trainer = build_recipe("lingbot_vla_v2", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()

    class _PackedCollatorStub:
        def __call__(self, examples):
            lengths = [int(ex["input_ids"].numel()) for ex in examples]
            return {
                "input_ids": torch.cat([ex["input_ids"] for ex in examples]).unsqueeze(0),
                "attention_mask": torch.ones(1, sum(lengths), dtype=torch.bool),
                "cu_seqlens": torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32),
                "actions": torch.stack([ex["actions"] for ex in examples]),
                "pil_images": [ex["pil_images"] for ex in examples],
            }

    monkeypatch.setattr(upstream_adapter, "resolve_vla_data_collator", lambda: _PackedCollatorStub)
    samples = [
        {"input_ids": torch.tensor([1, 2]), "actions": torch.ones(4, 7), "pil_images": torch.zeros(3, 8, 8)},
        {"input_ids": torch.tensor([3, 4, 5]), "actions": torch.full((4, 7), 2.0), "pil_images": torch.ones(3, 8, 8)},
    ]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: samples)
    batch = next(iter(trainer._build_dataloaders()["vla"])).to(torch.device("cpu"))
    assert set(batch.data) == {"input_ids", "attention_mask", "cu_seqlens", "actions", "pil_images"}
    assert batch.data["input_ids"].shape == (1, 5)
    assert batch.data["cu_seqlens"].tolist() == [0, 2, 5]
    assert batch.data["actions"].shape == (2, 4, 7)


def test_lingbot_vla_v2_upstream_collator_resolution() -> None:
    """Optional upstream symbol-resolution check for lingbotvla; explicitly skipped when absent."""
    pytest.importorskip("lingbotvla")
    from loongforge.models.embodied.lingbot_vla_v2.upstream_adapter import resolve_vla_data_collator

    collator_cls = resolve_vla_data_collator()
    assert callable(collator_cls)


def _assert_groot_batch_alignment(loader, pad_token_id: int):
    """Compare a two-sample GR00T batch against per-sample collation references without row-order assumptions."""
    preprocessor = loader.collate_fn
    captured: list[dict] = []

    def capture_collate(examples):
        captured.extend(examples)
        return preprocessor(examples)

    loader.collate_fn = capture_collate
    try:
        batch = next(iter(loader)).to(torch.device("cpu"))
    finally:
        loader.collate_fn = preprocessor

    assert len(captured) == 2
    singles = [preprocessor([ex]).to(torch.device("cpu")) for ex in captured]

    def action_key(prepared, row: int = 0) -> float:
        return round(float(prepared.actions[row, 0, 0].item()), 6)

    refs = {action_key(single): single for single in singles}
    assert len(refs) == 2
    assert not torch.equal(singles[0].state, singles[1].state)

    def check_batch(actual) -> None:
        assert actual.actions.shape[0] == 2 and actual.state.shape[0] == 2
        views_per_sample = actual.pixel_values.shape[0] // 2
        assert actual.pixel_values.shape[0] == 2 * views_per_sample and views_per_sample >= 1
        pad_lengths = []
        seen_keys = set()
        for row in range(2):
            key = action_key(actual, row)
            assert key in refs and key not in seen_keys
            seen_keys.add(key)
            ref = refs[key]
            assert torch.equal(actual.actions[row], ref.actions[0])
            assert torch.equal(actual.action_mask[row], ref.action_mask[0])
            assert torch.equal(actual.state[row], ref.state[0])
            assert torch.equal(actual.embodiment_id[row], ref.embodiment_id[0])
            start = row * views_per_sample
            assert torch.equal(actual.pixel_values[start : start + views_per_sample], ref.pixel_values)
            ref_tokens = ref.input_ids[0][ref.attention_mask[0].bool()]
            valid_len = int(ref_tokens.numel())
            pad_len = int(actual.input_ids.shape[1]) - valid_len
            assert pad_len >= 0
            pad_lengths.append(pad_len)
            expected_mask = torch.cat([
                torch.zeros(pad_len, dtype=actual.attention_mask.dtype),
                torch.ones(valid_len, dtype=actual.attention_mask.dtype),
            ])
            assert torch.equal(actual.attention_mask[row], expected_mask)
            if pad_len:
                assert (actual.input_ids[row, :pad_len] == pad_token_id).all()
            assert torch.equal(actual.input_ids[row, pad_len:], ref_tokens)
        assert min(pad_lengths) == 0 and max(pad_lengths) > 0

    check_batch(batch)
    check_batch(preprocessor(list(reversed(captured))).to(torch.device("cpu")))
    return batch, captured


def test_groot_n1d6_real_collator_and_truncation_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from loongforge.data.embodied.gr00t_n1_6.transforms import processor_gr00t_n1_6 as p6

    _, fast = write_local_tokenizer(tmp_path)
    monkeypatch.setattr(p6, "build_processor", lambda *args, **kwargs: OfflineVLMProcessor(fast))
    trainer = build_recipe("gr00t_n1_6", tmp_path, monkeypatch)
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(trainer.data_cfg, embodiment_tag="libero_panda", use_processor_image_size=True)

    class _G6Dataset(list):
        already_transformed = False
        meta = SimpleNamespace(stats={"observation.state": uniform_stats(8), "action": uniform_stats(7)})

    ds = _G6Dataset([
        {
            "observation.images.image": np.full((1, 8, 8, 3), 64, dtype=np.uint8),
            "observation.state": np.ones((1, 8), dtype=np.float32),
            "action": np.ones((4, 7), dtype=np.float32),
            "task": "pick",
        },
        {
            "observation.images.image": np.full((1, 8, 8, 3), 128, dtype=np.uint8),
            "observation.state": np.full((1, 8), 0.5, dtype=np.float32),
            "action": np.full((4, 7), 0.25, dtype=np.float32),
            "task": "Task: pick Action: State: place",
        },
    ])
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: ds)
    loader = trainer._build_dataloaders()["vla"]
    assert isinstance(loader.collate_fn.collator, p6.Gr00tN1d6DataCollator)
    batch, captured = _assert_groot_batch_alignment(loader, fast.pad_token_id)
    assert batch.actions.shape == batch.action_mask.shape == (2, 16, 29)
    assert batch.state.shape == (2, 1, 29)
    assert batch.action_mask[:, :4, :7].eq(1).all() and batch.action_mask[:, 4:].eq(0).all()
    assert batch.pixel_values.shape[0] == 2

    tight = p6.Gr00tN1d6DataCollator(model_name="local", max_length=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tight(captured)
    assert any("truncated" in str(item.message) for item in caught)


def test_groot_n1d7_real_collator_and_sharded_mid_stream_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers
    import loongforge.models.embodied.gr00t_n1_7  # noqa: F401
    from loongforge.data.embodied.gr00t_n1_7 import gr00t_n1_7_dataset as groot
    from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import Gr00tN1d7DataCollator
    from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_transform import EMBODIMENT_STAT_CONFIGS

    _, fast = write_local_tokenizer(tmp_path)
    monkeypatch.setattr(
        transformers.Qwen3VLProcessor, "from_pretrained", staticmethod(lambda *args, **kwargs: OfflineVLMProcessor(fast)),
    )
    trainer = build_recipe("gr00t_n1_7", tmp_path, monkeypatch, "--no-sampler-shuffle")
    trainer.ctx = DistributedContext()
    trainer.data_cfg = replace(
        trainer.data_cfg, embodiment_tag="libero_sim", groot_preprocess_mode="sample",
        state_dropout_prob=0.0, image_target_size=[16, 16], image_crop_size=[16, 16],
    )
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
        _episodes = [{"episode_index": i, "length": 4} for i in range(2)]
        info = {"features": {
            "observation.images.image": {"shape": [16, 16, 3]},
            "observation.images.wrist_image": {"shape": [16, 16, 3]},
        }}
        meta = SimpleNamespace(stats={"observation.state": uniform_stats(8), "action": uniform_stats(7)}, info=info)

    raw_samples = [{
        "observation.images.image": np.full((1, 16, 16, 3), 50 + 10 * i, dtype=np.uint8),
        "observation.images.wrist_image": np.full((1, 16, 16, 3), 20 + 10 * i, dtype=np.uint8),
        "observation.state": np.full((1, 8), 0.1 * (i + 1), dtype=np.float32),
        "action": np.full((4, 7), 0.05 * (i + 1), dtype=np.float32),
        "task": "pick" if i % 2 == 0 else "Task: pick Action: State: place",
    } for i in range(8)]
    monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: _G7Dataset(raw_samples[:2]))
    sample_loader = trainer._build_dataloaders()["vla"]
    assert isinstance(sample_loader.collate_fn.collator, Gr00tN1d7DataCollator)
    sample_batch, _ = _assert_groot_batch_alignment(sample_loader, fast.pad_token_id)
    assert sample_batch.pixel_values.shape[0] == 4

    # Mid-stream StatefulDataLoader resume over multi-thread sharded prefetch with stochastic augmentation.
    monkeypatch.setattr(groot, "_resolve_dist_rank_world", lambda: (0, 1))
    sharded_cfg = replace(
        trainer.data_cfg, groot_preprocess_mode="sharded", state_dropout_prob=0.5,
        preprocess_action_horizon=1, num_shards_per_epoch=4, shard_size=2,
    )

    def build_sharded_loader():
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        raw = _G7Dataset(raw_samples)
        raw._transform = None
        src = groot.prepare_groot_n1d7_lerobot_dataset(raw, trainer.model_cfg, sharded_cfg, trainer.training_args)
        monkeypatch.setattr(dataloader, "_build_dataset", lambda *args: src)
        sharded_trainer = type(trainer)(trainer.training_args, trainer.model_cfg, sharded_cfg)
        sharded_trainer.ctx = DistributedContext()
        return sharded_trainer._build_dataloaders()["vla"]

    live_loader = build_sharded_loader()
    live_iter = iter(live_loader)
    _ = next(live_iter).to(torch.device("cpu"))
    saved_state = live_loader.state_dict()
    live_tail = [next(live_iter).to(torch.device("cpu")), next(live_iter).to(torch.device("cpu"))]

    resumed_loader = build_sharded_loader()
    resumed_loader.load_state_dict(saved_state)
    resumed_iter = iter(resumed_loader)
    resumed_tail = [next(resumed_iter).to(torch.device("cpu")), next(resumed_iter).to(torch.device("cpu"))]

    for left, right in zip(live_tail, resumed_tail):
        assert torch.equal(left.state, right.state)
        assert torch.equal(left.actions, right.actions)
        assert torch.equal(left.pixel_values, right.pixel_values)
        assert torch.equal(left.attention_mask, right.attention_mask)

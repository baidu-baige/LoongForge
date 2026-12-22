# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the pi05 eval factory wrapper + ``image_mask`` plumbing.

The factory wraps ``predict_action`` to truncate the action chunk. That wrapper
must not drop the ``image_mask`` the pi05 PayloadBuilder emits for
``empty_cameras`` (DROID needs 2 real views + 1 masked pad slot); the server's
``_filter_supported_kwargs`` only keeps kwargs present in the wrapper signature.
"""

from __future__ import annotations

import numpy as np
import pytest


def _fake_pi05_model():
    """Fake pi05 model that records the kwargs its predict_action receives."""
    captured: dict = {}

    class _FakeModel:
        _tokenizer_path = ""

        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

        def predict_action(
            self, images, instructions, state=None, dataset_stats=None, *,
            image_normalize_mode="identity", normalization_mode="q99",
            image_mask=None, seeds=None,
        ):
            captured["image_mask"] = image_mask
            captured["seeds"] = seeds
            return np.zeros((1, 7, 32), dtype=np.float32)

    return _FakeModel(), captured


def test_pi05_factory_wrapper_forwards_image_mask(monkeypatch):
    """``call_predict_action`` must not drop ``image_mask`` at the factory wrapper."""
    pytest.importorskip("torch")
    from loongforge.evaluation.embodied.factories import pi05_factory
    from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs
    from loongforge.evaluation.embodied.servers.predict_action_interface import call_predict_action
    from loongforge.models.embodied.pi05.model_configuration_pi05 import Pi05ModelConfig

    fake, captured = _fake_pi05_model()
    monkeypatch.setattr(pi05_factory, "build_model", lambda _cfg: fake)

    spec = pi05_factory.PI05ModelFactory.build(
        Pi05ModelConfig(action_dim=8, state_dim=8, max_action_dim=32),
        EvalServerArgs(model_type="pi05", random_init=True, chunk_execute_steps=5),
    )

    actions = call_predict_action(
        spec.model,
        images=[[np.zeros((224, 224, 3), dtype=np.uint8)]],
        instructions=["pick the banana"],
        state=np.zeros(8, dtype=np.float32),
        dataset_stats=None,
        action_dim=8,
        image_mask=[True, True, False],
        seeds=[7],
    )

    assert captured["image_mask"] == [True, True, False]
    assert captured["seeds"] == [7]
    # chunk_execute_steps=5 truncation is still applied.
    assert actions.shape == (5, 8)


class _BatchModel:
    """Fake batch-capable model that records the ``image_mask`` it receives."""

    def __init__(self):
        self.image_masks: list = []

    def predict_action(
        self, images, instructions, state=None, dataset_stats=None, image_mask=None, seeds=None
    ):
        self.image_masks.append(image_mask)
        return np.zeros((len(images), 4, 32), dtype=np.float32)


def _batch_payload(index):
    return {
        "images": [np.zeros((224, 224, 3), dtype=np.uint8)],
        "instructions": ["pick"],
        "state": np.zeros(8, dtype=np.float32),
        "episode_id": f"ep{index}",
        "episode_step": 0,
        "image_mask": [True, True, False],
    }


def test_batched_predict_action_forwards_image_mask():
    """Batch mode must forward the per-view ``image_mask`` instead of dropping it."""
    from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy

    model = _BatchModel()
    policy = GenericPredictActionPolicy(
        model=model,
        metadata={"supports_batching": True, "noise_seed": None},
        action_dim=8,
    )

    policy.predict_action_batch([_batch_payload(0), _batch_payload(1)])

    assert model.image_masks[-1] == [True, True, False]


def test_robotwin_pi05_parallel_yaml_sets_use_bf16_false():
    """robotwin_pi05_parallel.yaml must match robotwin_pi05.yaml with server.use_bf16=false."""
    from pathlib import Path

    from loongforge.evaluation.embodied.servers.eval_server_config import parse_eval_server_config

    repo_root = Path(__file__).resolve().parents[4]
    parallel_yaml = repo_root / "examples/pi05/eval/configs/robotwin/robotwin_pi05_parallel.yaml"
    server_args, _ = parse_eval_server_config(str(parallel_yaml))
    assert server_args.use_bf16 is False

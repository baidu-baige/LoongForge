# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The FastWAM collator must hand back tensors a DataLoader worker can send.

``text_embeds/*.pt`` stores the text encoder's output with ``requires_grad``
still set, so stacking those leaves used to produce a non-leaf tensor carrying
a graph. ``reduce_tensor`` refuses to serialise such a tensor, which stopped
every run with ``num_workers > 0`` before the first step, and with no workers
it only cost a backward pass nobody reads.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from loongforge.embodied.data.datasets.fastwam.transforms.fastwam_collator import (
    FastWAMPreprocessor)

CONTEXT_LEN = 4
TEXT_DIM = 8
PROMPT = "turn on the stove"


def _write_cache(cache_dir: Path, model_id: str) -> torch.Tensor:
    """Write one cache entry whose context still requires grad, as the real ones do."""
    enc_id = "".join(c for c in model_id.split("/")[-1].lower() if c.isalnum())
    digest = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
    context = torch.randn(CONTEXT_LEN, TEXT_DIM, requires_grad=True)
    mask = torch.tensor([True, True, False, False])
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"context": context, "mask": mask},
               cache_dir / f"{digest}.t5_len{CONTEXT_LEN}.{enc_id}.pt")
    return context


def _preprocessor(cache_dir: Path, model_id: str) -> FastWAMPreprocessor:
    model_cfg = SimpleNamespace(
        tokenizer_max_len=CONTEXT_LEN,
        video_dit_config={"text_dim": TEXT_DIM},
        model_id=model_id,
        action_horizon=3,
    )
    data_cfg = SimpleNamespace(
        num_video_frames=2,
        text_embedding_cache_dir=str(cache_dir),
    )
    return FastWAMPreprocessor(model_cfg, data_cfg)


def _example() -> dict:
    return {
        "video": torch.zeros(3, 2, 8, 8),
        "action": torch.zeros(3, 7),
        "prompt": PROMPT,
    }


def test_a_cached_context_leaves_the_collator_without_a_graph(tmp_path):
    """No field of the collated batch may carry autograd state."""
    model_id = "Wan-AI/Wan2.2-TI2V-5B"
    _write_cache(tmp_path, model_id)
    batch = _preprocessor(tmp_path, model_id)([_example(), _example()])

    for field in batch.__dataclass_fields__:
        value = getattr(batch, field)
        if isinstance(value, torch.Tensor):
            assert not value.requires_grad, field
            assert value.grad_fn is None, field


def test_detaching_the_context_keeps_the_masked_positions_zero(tmp_path):
    """``detach()`` changes ownership of the graph, never the values."""
    model_id = "Wan-AI/Wan2.2-TI2V-5B"
    context = _write_cache(tmp_path, model_id)
    batch = _preprocessor(tmp_path, model_id)([_example()])

    assert batch.context.shape == (1, CONTEXT_LEN, TEXT_DIM)
    assert torch.equal(batch.context[0, :2], context[:2].float())
    assert torch.count_nonzero(batch.context[0, 2:]) == 0


def test_wan_cache_preserves_vpp2_and_fastwam_mask_precedence(tmp_path):
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import cache_path, format_robot_prompt
    from loongforge.embodied.data.datasets.vpp2.transforms.vpp2_transform import VPP2KeyMappingTransform

    prompt = format_robot_prompt(PROMPT)
    context = torch.ones(CONTEXT_LEN, TEXT_DIM)
    valid = torch.tensor([True, True, False, False])
    torch.save({"context": context, "mask": valid, "context_mask": ~valid},
               cache_path(tmp_path, prompt, CONTEXT_LEN, "tag"))

    fastwam = _preprocessor(tmp_path, "tag")([{**_example(), "prompt": prompt}])
    vpp2 = VPP2KeyMappingTransform(
        image_size=8, context_len=CONTEXT_LEN, text_embedding_cache_dir=str(tmp_path), text_embedding_cache_tag="tag",
    )({
        "task": PROMPT, "index": 0, "action": torch.zeros(3, 7), "observation.state": torch.zeros(7),
        "observation.images.image": torch.zeros(2, 3, 8, 8), "observation.images.wrist_image": torch.zeros(2, 3, 8, 8),
        "image_is_pad": torch.zeros(2, dtype=torch.bool), "action_is_pad": torch.zeros(3, dtype=torch.bool),
    })
    assert torch.equal(fastwam.context[0], context.masked_fill(valid[:, None], 0))
    assert torch.equal(vpp2["context"], context.masked_fill(~valid[:, None], 0))


def test_prepared_batch_cpu_only_fields_skipped_in_to_and_pin_memory(monkeypatch):
    from loongforge.embodied.data.datasets.internw0_delta.transforms.internw0_delta_collator import (
        VLM_MISS_FIELDS,
        InternW0PreparedBatch,
    )
    from loongforge.embodied.data.datasets.transforms.collator import PreparedBatch

    assert InternW0PreparedBatch.cpu_only_fields == VLM_MISS_FIELDS
    assert "cpu_only_fields" not in {f.name for f in fields(PreparedBatch)}
    assert "cpu_only_fields" not in {f.name for f in fields(InternW0PreparedBatch)}

    @dataclass
    class _DemoBatch(PreparedBatch):
        cpu_only_fields: ClassVar[frozenset[str]] = frozenset({"staged"})
        tensor: torch.Tensor
        staged: list[torch.Tensor]

    moved: list[int] = []
    pinned: list[int] = []

    def fake_move(value, _device):
        moved.append(id(value))
        return value

    def fake_pin(value):
        pinned.append(id(value))
        return value

    monkeypatch.setattr("loongforge.embodied.data.datasets.transforms.collator._move_to_device", fake_move)
    monkeypatch.setattr("loongforge.embodied.data.datasets.transforms.collator._pin_memory", fake_pin)

    tensor = torch.zeros(2)
    staged = [torch.ones(2)]
    batch = _DemoBatch(tensor=tensor, staged=staged)
    batch.to(torch.device("cpu"))
    batch.pin_memory()
    assert moved == [id(tensor)]
    assert pinned == [id(tensor)]


def test_wan_text_cache_formats_prompt_and_extracts_payload():
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import (
        DEFAULT_ROBOT_PROMPT,
        extract_cached_text_payload,
        format_robot_prompt,
    )

    assert format_robot_prompt("pick cup") == DEFAULT_ROBOT_PROMPT.format(task="pick cup")
    already = "A video recorded from a robot's point of view executing the following instruction: pick cup"
    assert format_robot_prompt(already) == already

    raw_ctx = torch.ones(2, 4, requires_grad=True)
    ctx_out, mask_out = extract_cached_text_payload(
        {"prompt_emb": raw_ctx, "attention_mask": [1, 0]},
        expected_width=4,
        dtype=torch.float32,
    )
    assert not ctx_out.requires_grad and ctx_out.dtype == torch.float32
    assert mask_out.tolist() == [True, False]


def test_wan_text_precompute_returns_regular_cpu_tensors():
    from loongforge.embodied.model.fastwam.wan.text_encoder import encode_batch

    weight = torch.nn.Parameter(torch.ones(3, 4))

    def fake_encoder(ids, _mask):
        assert torch.is_inference_mode_enabled()
        return ids.float().unsqueeze(-1) @ weight[:1]

    def fake_tokenizer(prompts, *, return_mask, add_special_tokens):
        assert return_mask and add_special_tokens
        ids = torch.ones((len(prompts), 3), dtype=torch.long)
        mask = torch.tensor([[1, 1, 0]] * len(prompts), dtype=torch.long)
        return ids, mask

    context, mask = encode_batch(fake_encoder, fake_tokenizer, ["pick cup"], "cpu")
    assert not context.requires_grad and context.grad_fn is None
    assert not context.is_inference() and not mask.is_inference()
    # Returned tensors must be normal tensors usable in autograd / in-place ops.
    proj = torch.nn.Linear(4, 1)
    proj(context).sum().backward()
    assert proj.weight.grad is not None
    assert torch.count_nonzero(context[0, 2:]) == 0
    assert mask.tolist() == [[True, True, False]]


def test_compute_linear_norm_params_shared_primitives():
    from loongforge.embodied.data.datasets.transforms.utils.normalizer import compute_linear_norm_params

    stat = {"global_min": [0.0, 1.0, 2.0], "global_max": [4.0, 1.0, 6.0]}
    scale, offset = compute_linear_norm_params(stat, mode="min/max", passthrough=(2,))
    torch.testing.assert_close(scale, torch.tensor([0.5, 1.0, 1.0]))
    torch.testing.assert_close(offset, torch.tensor([-1.0, -1.0, 0.0]))

    z_scale, z_offset = compute_linear_norm_params({"mean": [2.0], "std": [4.0]}, mode="mean_std")
    torch.testing.assert_close(z_scale, torch.tensor([1.0 / (4.0 + 1e-8)]))
    torch.testing.assert_close(z_offset, torch.tensor([-2.0 / (4.0 + 1e-8)]))


@pytest.mark.parametrize(("template", "text", "expected"), [
    ("Task: {task}", "Task: pick", "Task: pick"),
    ("ab{task}bc", "abc", "ababcbc"),
    ("ab{task}bc", "abpickbc", "abpickbc"),
    ("{{task}} {task} {{ok}}", "pick", "{task} pick {ok}"),
    ("{task}", "  pick  ", "  pick  "),
])
def test_wan_prompt_uses_the_selected_template(template, text, expected):
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import format_robot_prompt

    assert format_robot_prompt(text, template) == expected
    assert format_robot_prompt(expected, template) == expected


def test_video_description_is_not_necessarily_a_rendered_task():
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import (
        DEFAULT_ROBOT_PROMPT, format_robot_prompt,
    )

    task = "A video recorded yesterday shows a robot."
    assert format_robot_prompt(task) == DEFAULT_ROBOT_PROMPT.format(task=task)


@pytest.mark.parametrize("as_module", [False, True])
def test_fastwam_cache_hit_needs_no_reader_or_image_packages(tmp_path, as_module):
    from loongforge.embodied.data.datasets.transforms.utils.wan_text_cache import cache_path, format_robot_prompt

    root = Path(__file__).resolve().parents[3]
    module = "loongforge.embodied.data.datasets.fastwam.transforms.precompute_text_embeds"
    path = root.joinpath(*module.split(".")).with_suffix(".py")
    entry = ["-m", module] if as_module else [str(path)]
    cache_path(tmp_path, format_robot_prompt(PROMPT), 128, "wan22ti2v5b").touch()
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\n"
        "for name in ('lerobot', 'torchdata', 'torchvision', 'PIL', 'cv2', 'albumentations', "
        "'loongforge.embodied.model'):\n    sys.modules[name] = None\n"
    )
    result = subprocess.run(
        [sys.executable, *entry, "--prompt", PROMPT, "--output-dir", str(tmp_path)],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": os.pathsep.join((str(tmp_path), str(root)))},
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "0 need encoding" in result.stderr

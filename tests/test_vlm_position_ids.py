# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_functions(relative_path, names, namespace=None):
    """Load selected pure-Python functions without importing the GPU stack."""
    path = REPO_ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {function.name for function in functions} == set(names)

    namespace = {} if namespace is None else namespace
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def test_qwen3vl_text_only_positions_count_valid_tokens():
    namespace = _load_functions(
        "loongforge/models/omni_models/get_position_idx_func.py",
        {"get_rope_index_qwen3vl", "get_mrope_index"},
        {"torch": torch, "Tuple": Tuple, "get_model_config": SimpleNamespace},
    )
    # attn_mask is True on padding: one full row and one right-padded row.
    batch = {
        "tokens": torch.arange(12).reshape(2, 6),
        "attn_mask": torch.tensor([[False] * 6, [False] * 4 + [True] * 2]),
        "image_grid_thw": None,
        "video_grid_thw": None,
    }

    position_ids, deltas = namespace["get_rope_index_qwen3vl"](batch)

    expected = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 1, 1]])
    assert torch.equal(position_ids, expected.expand(3, -1, -1))
    mrope_ids, mrope_deltas = namespace["get_mrope_index"](batch)
    assert torch.equal(position_ids, mrope_ids)
    assert torch.equal(deltas, mrope_deltas)

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""SFT dataset configuration and saved schema lookup."""

import json
from pathlib import Path

from megatron.core.datasets.utils import Split, get_blend_from_list

from loongforge.config_paths import CONFIGS_DIR

DEFAULT_DATASET_CONFIG = "sft_dataset_config.yaml"
PRESPLIT_SFT_FIELDS = frozenset({"chunk_group_size", "group_total_tokens"})


def get_default_sft_dataset_config() -> str | None:
    """Return the first existing default SFT dataset config, if any."""
    config_dir = CONFIGS_DIR / "data"
    candidates = [
        config_dir / DEFAULT_DATASET_CONFIG,
        config_dir / "sft_dataset_config.yml",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None


def uses_presplit_sft_data(
    data_path: list[str] | None,
    split_paths: tuple[list[str] | None, ...],
) -> bool:
    """Recognize the saved ChunkPipe schema before establishing optimizer-step capacity."""
    if data_path:
        sources = [(data_path, tuple(Split))]
    else:
        sources = [(paths, (split,)) for split, paths in zip(Split, split_paths, strict=True) if paths]
    modes = set()
    for paths, splits in sources:
        prefixes, _ = get_blend_from_list(paths)
        for prefix in prefixes:
            for split in splits:
                info = Path(prefix) / split.name / "dataset_info.json"
                if not info.exists():
                    continue
                with info.open(encoding="utf-8") as stream:
                    fields = json.load(stream)["features"].keys()
                present = PRESPLIT_SFT_FIELDS & fields
                if present and present != PRESPLIT_SFT_FIELDS:
                    raise ValueError("Pre-split SFT requires source group sizes and token counts.")
                modes.add(bool(present))
    if len(modes) > 1:
        raise ValueError("ChunkPipe SFT requires all selected dataset splits to use the same row format.")
    return True in modes

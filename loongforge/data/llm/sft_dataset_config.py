# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Default SFT dataset configuration lookup."""

from pathlib import Path

DEFAULT_DATASET_CONFIG = "sft_dataset_config.yaml"


def get_default_sft_dataset_config() -> str | None:
    """Return the first existing default SFT dataset config, if any."""
    config_dir = Path(__file__).parents[3] / "configs" / "data"
    candidates = [
        config_dir / DEFAULT_DATASET_CONFIG,
        config_dir / "sft_dataset_config.yml",
    ]

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return None

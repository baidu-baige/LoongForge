# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Public balanced review using independent model reload and measurements."""

from .policy import get_profile
from .validation import validate as validate_independent


def validate(
    folder,
    hand,
    case,
    reference_dir=None,
    seed_source=None,
    review_profile="balanced",
    robot_type=None,
    precomputed=None,
):
    profile = get_profile(review_profile)
    return validate_independent(
        folder,
        hand,
        case,
        reference_dir=reference_dir,
        seed_source=seed_source,
        review_profile=profile,
        robot_type=robot_type,
        precomputed=precomputed,
    )

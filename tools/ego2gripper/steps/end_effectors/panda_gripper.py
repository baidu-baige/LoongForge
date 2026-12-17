# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility names for old imports; algorithms live in the generic backend."""

from .morphology import get_backend

ARM_CAP = 3.0
FINGER_CAP = 0.1


def __getattr__(name):
    return getattr(get_backend("panda"), name)

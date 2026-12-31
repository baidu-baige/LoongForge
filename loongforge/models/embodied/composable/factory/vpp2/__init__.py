# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""VPP2: spec provider, config, model and checkpoint rename table."""

from . import spec  # noqa: F401  importing is registering
from .config import Vpp2Config
from .modeling import Vpp2ArchModel
from .transfer import (VPP2_PROJECTION_MODULE_PATHS, VPP2_RENAME_RULES,
                       VPP2_VIDEO_TOKEN_PREFIXES, vpp2_to_arch,
                       vpp2_split_to_arch)

__all__ = ["VPP2_PROJECTION_MODULE_PATHS", "VPP2_RENAME_RULES",
           "VPP2_VIDEO_TOKEN_PREFIXES", "Vpp2ArchModel", "Vpp2Config",
           "vpp2_split_to_arch", "vpp2_to_arch"]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Explicit CPU-only export of VPP2's six canonical projection tensors.

Run from the repository with ``bash examples/embodied/vpp2/generate_vpp2_projection_init.sh
--output /path/to/vpp2_projection_init_seed42.pt [--seed 42]
[--config /path/to/vpp2.yaml]``.
The config's model section is merged with Vpp2Config; the core is built on meta
so even the production topology allocates only the six output tensors.
This optional projection init checkpoint is for numerical alignment. Normal training retains the
three Linears' constructor initialization and does not require this tool.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch import Tensor, nn

from loongforge.embodied.model.arch.factory.vpp2.transfer import (
    VPP2_PROJECTION_MODULE_PATHS,
)


def canonical_projection_init(core: nn.Module, projection_module_paths,
                              seed: int = 42) -> dict[str, Tensor]:
    """Generate CPU FP32 tensors in the original, versioned Linear.reset order.

    A private generator preserves ambient RNG. Prefix order, dtype and the
    weight-then-bias draw order must stay fixed for existing bundles.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for prefix in projection_module_paths:
        module = core.get_submodule(prefix)
        weight = torch.empty(module.weight.shape,
                             device="cpu", dtype=torch.float32)
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=generator)
        bias = torch.empty(module.bias.shape,
                           device="cpu", dtype=torch.float32)
        bound = 1 / math.sqrt(weight.shape[1])
        nn.init.uniform_(bias, -bound, bound, generator=generator)
        out[f"{prefix}.weight"], out[f"{prefix}.bias"] = weight, bias
    return out


def export_projection_init(core, projection_module_paths, path, seed=42):
    """Export the legacy bundle envelope, refusing to overwrite any output."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite projection init checkpoint: {path}")
    state = canonical_projection_init(core, projection_module_paths, seed)
    # Exclusive creation also guards against another exporter racing this one.
    with path.open("xb") as output:
        torch.save({"state_dict": state}, output)


def main():
    from omegaconf import OmegaConf

    from loongforge.embodied.model.arch.factory.vpp2.config import Vpp2Config
    from loongforge.embodied.model.arch.factory.vpp2.modeling import Vpp2TrainerModel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=(
        Path(__file__).resolve().parents[3] / "configs/models/embodied/arch/vpp2.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite projection init checkpoint: {args.output}")
    cfg = OmegaConf.to_object(OmegaConf.merge(
        OmegaConf.structured(Vpp2Config), OmegaConf.load(args.config).get("model", {})))
    spec = cfg.build_spec()
    with torch.device("meta"):
        core = Vpp2TrainerModel.core_cls(
            spec, engine=Vpp2TrainerModel.build_engine(spec), layout=spec.build_layout())
    export_projection_init(core, VPP2_PROJECTION_MODULE_PATHS, args.output, args.seed)
    print(f"Projection init checkpoint saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()

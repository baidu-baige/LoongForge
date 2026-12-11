# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Serve an SO-ARM101 policy over loopback RPC via LoongForge's native PolicyServer.

Use --site (the default) for an installed MPS model or --config for a native
LoongForge CUDA eval configuration. Both modes share the same RPC server.
"""
import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[2]            # tools/soarm101
OUTPUTS = TOOL_ROOT.parent.parent / "outputs/soarm101"     # loongforge/outputs/soarm101
DEFAULT_SITE = OUTPUTS / "configs/site.yaml"


def load_site(path: Path) -> dict:
    import yaml
    site = yaml.safe_load(path.read_text())
    root = path.resolve().parent.parent                    # outputs/soarm101
    model = site["model"]
    if model["device"] != "mps":
        raise ValueError("--site expects model.device: mps; for CUDA use --config")
    model["install_dir"] = (root / model["install_dir"]).resolve()
    return site


def verify_install(install_dir: Path, expected_digest: str) -> None:
    install = json.loads((install_dir / "install_manifest.json").read_text())
    if install.get("checkpoint_sha256") != expected_digest:
        raise ValueError("Site configuration checkpoint digest does not match the installed model")
    files = json.loads((install_dir / "manifest.json").read_text())["files"]
    for relative, meta in sorted(files.items()):
        source = (install_dir / relative).resolve()
        if not source.is_relative_to(install_dir) or not source.is_file():
            raise ValueError(f"missing installed file: {relative}")
        if source.stat().st_size != meta["bytes"]:
            raise ValueError(f"size changed since install: {relative}")
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"digest mismatch: {relative}")
    logging.info("Verified %d installed model files against the manifest", len(files))


def load_mps(model: dict) -> dict:
    import yaml

    source = yaml.safe_load((model["install_dir"] / "serve_source.yaml").read_text())
    model_type = source["model"]["model_type"]
    if model.get("model_type", model_type) != model_type:
        raise ValueError("Site model_type differs from the installed model configuration")
    loaders = {"pi05": load_mps_pi05}
    if model_type not in loaders:
        raise ValueError(f"No MPS installer adapter for {model_type!r}; supported: {', '.join(loaders)}")
    return loaders[model_type](model, source)


def load_mps_pi05(model: dict, source_config: dict) -> dict:
    device = model["device"]
    install_dir = model["install_dir"]
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise ValueError("Do not silently enable CPU fallback for MPS serving")
    os.environ.update(
        PYTORCH_MPS_HIGH_WATERMARK_RATIO="1.0", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.85",
    )
    sys.path.insert(0, str(install_dir / "runtime_deps"))

    import torch
    import transformers
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    from loongforge.models.embodied.pi05.modeling_pi05 import PI05Policy
    from loongforge.models.embodied.pi05.model_configuration_pi05 import Pi05ModelConfig
    from safetensors.torch import load_file

    verify_install(install_dir, model["checkpoint_sha256"])

    server_cfg = source_config["server"]
    cfg = Pi05ModelConfig(**source_config["model"])
    if (cfg.action_dim != 6 or cfg.state_dim != 6 or cfg.action_horizon != model["action_horizon"]
            or cfg.compile_model or server_cfg["random_init"] or server_cfg["use_bf16"]
            or server_cfg["chunk_execute_steps"] != 0):
        raise ValueError("Installed model contract differs from the serving configuration")

    # Low-memory load: meta construction + strict assign; unchanged weights/dtypes.
    with torch.device("meta"):
        policy = PI05Policy(cfg)
    weights = load_file(str(install_dir / "checkpoint/model.safetensors"), device="cpu")
    if not all(key.startswith("model.") for key in weights):
        raise ValueError("Unexpected checkpoint prefix; no partial or lenient loading")
    core_weights = {key.removeprefix("model."): value for key, value in weights.items()}
    expected = policy.model.state_dict()
    if expected.keys() != core_weights.keys() or any(
        value.shape != expected[key].shape for key, value in core_weights.items()
    ):
        raise ValueError("Checkpoint keys/shapes do not exactly match the native core")
    policy.model.load_state_dict(core_weights, strict=True, assign=True)
    del expected, weights, core_weights
    # Nonpersistent buffers are not in safetensors; rebuild each with its own
    # upstream module constructor instead of replacing any methods.
    for name, module in policy.model.named_modules():
        own_meta = [(k, v) for k, v in module.named_buffers(recurse=False) if v.device.type == "meta"]
        if not own_meta:
            continue
        keys = {k for k, _ in own_meta}
        if hasattr(module, "position_ids") and keys == {"position_ids"}:
            old = module.position_ids
            module.register_buffer("position_ids",
                                   torch.arange(old.numel(), dtype=torch.int64).reshape(old.shape),
                                   persistent=False)
        elif hasattr(module, "rope_type") and keys == {"inv_freq", "original_inv_freq"}:
            fresh = type(module)(module.config, device=torch.device("cpu"))
            for key, _ in own_meta:
                module.register_buffer(key, getattr(fresh, key), persistent=False)
        else:
            raise RuntimeError("Unknown meta buffers: " + name)
    if any(t.device.type == "meta" for t in list(policy.parameters()) + list(policy.buffers())):
        raise RuntimeError("Unmaterialized tensor remains")
    policy._tokenizer_path = str(install_dir / "tokenizer")
    policy.model.to(device)
    policy.eval()

    # Preserve the configured model-name prefix for existing clients.
    prefix = f"loongforge-pi05-{model['name'].removeprefix('pi05_')}"
    stats = str(install_dir / "dataset_statistics.json")
    metadata = dict(
        framework="loongforge", model_type=cfg.model_type, model_device=device, random_init=False,
        ckpt_path=str(install_dir / "checkpoint"), action_dim=cfg.action_dim,
        action_horizon=cfg.action_horizon, checkpoint_sha256=model["checkpoint_sha256"],
        dataset_statistics_path=stats, tokenizer_path=policy._tokenizer_path,
        chunk_execute_steps=None,
    )
    logging.info("Loaded %s (torch %s, transformers %s) on %s",
                 model["name"], torch.__version__, transformers.__version__, device)
    return dict(model=policy, metadata=metadata, dataset_statistics_path=stats,
                action_dim=cfg.action_dim, request_id_prefix=prefix)


def validate_pi05_cuda_processor(server, checkpoint: Path) -> int:
    processor = json.loads((checkpoint / "processor_config.json").read_text())["processor_kwargs"]
    from loongforge.models.embodied.pi05.modeling_pi05 import DEFAULT_IMAGE_SIZE

    views = processor.get("num_images")
    # The bridge sends only real images, in checkpoint order; no padding mask.
    if type(views) is not int or views <= 0 or processor.get("image_mask") != [True] * views:
        raise ValueError("Checkpoint requires unsupported camera padding or an invalid view count")
    expected = {
        "image_size": DEFAULT_IMAGE_SIZE,
        "image_resize_strategy": "resize_with_pad",
        "image_normalize_mode": server.eval_image_normalize_mode,
        "normalization_mode": server.eval_normalization_mode,
        # Native PI05Policy.predict_action tokenizes to this fixed length.
        "max_token_len": 200,
        "use_aloha_pi_delta_actions": False,
    }
    if any(processor.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint preprocessing differs from native serving configuration")

    return views


def load_cuda(config: Path) -> tuple[dict, int]:
    from loongforge.evaluation.embodied.servers.eval_server_config import parse_eval_server_config

    server, model = parse_eval_server_config(str(config))
    if server.device != "cuda" and not server.device.startswith("cuda:"):
        raise ValueError("--config expects a CUDA device; for MPS use --site")
    if server.random_init or not server.ckpt_path:
        raise ValueError("This launcher requires a real checkpoint")
    if server.model_type == "pi05" and server.use_bf16:
        raise ValueError("Pi05 CUDA serving requires use_bf16: false to preserve native per-layer dtypes")
    if model.get("action_dim") != 6 or model.get("state_dim") != 6:
        raise ValueError("SO101 serving requires six action/state dimensions")
    checkpoint = Path(server.ckpt_path).expanduser()
    import torch
    from loongforge.evaluation.embodied.factories.registry import build_model_spec

    views = validate_pi05_cuda_processor(server, checkpoint) if server.model_type == "pi05" else None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    with (checkpoint / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    spec = build_model_spec(server, model)
    torch.cuda.empty_cache()
    if spec.metadata.get("action_dim") != 6:
        raise ValueError("Registered model must report six action dimensions")
    metadata = {**spec.metadata, "model_type": server.model_type, "model_device": server.device,
                "checkpoint_sha256": digest}
    if views is not None:
        metadata["num_images"] = views
    return dict(model=spec.model, metadata=metadata,
                dataset_statistics_path=server.dataset_statistics_path,
                action_dim=6, request_id_prefix=f"loongforge-{server.model_type}"), server.port


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--site", type=Path, default=DEFAULT_SITE, help="MPS site YAML (default)")
    mode.add_argument("--config", type=Path, help="native LoongForge CUDA eval YAML")
    args = parser.parse_args()

    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", NO_ALBUMENTATIONS_UPDATE="1",
    )
    logging.basicConfig(level=logging.INFO, force=True)
    root = TOOL_ROOT.parent.parent
    if (root / "loongforge" / "evaluation").is_dir():
        sys.path.insert(0, str(root))

    host = "127.0.0.1"
    if args.config is not None:
        kwargs, port = load_cuda(args.config)
    else:
        site = load_site(args.site)
        if site["service"]["host"] != host:
            raise ValueError("The unauthenticated policy service must bind to 127.0.0.1")
        port = site["service"]["port"]
        kwargs = load_mps(site["model"])

    from loongforge.evaluation.embodied.servers.loongforge_policy import GenericPredictActionPolicy
    from loongforge.evaluation.embodied.transport.rpc_server import PolicyServer

    handler = GenericPredictActionPolicy(**kwargs)
    PolicyServer(policy=handler, host=host, port=port, metadata=handler.metadata).serve_forever()


if __name__ == "__main__":
    main()

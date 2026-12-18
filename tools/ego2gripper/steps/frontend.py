# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run the existing frontend stages, optionally sharing their validated artifacts."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from . import action_alignment, config, depth_estimate, hand_mask, inpaint, loader
from .frontend_cache import FrontendCache, dependency_digest, input_digest, software_versions, video_encoder_identity


def _fingerprint(*paths):
    return {Path(path).name: dependency_digest(path) for path in paths}


def _package_code(module):
    from importlib.util import find_spec

    spec = find_spec(module)
    if spec is None:
        raise ValueError(f"Cannot locate {module} for frontend caching")
    locations = spec.submodule_search_locations
    if locations is not None:
        digests = [dependency_digest(Path(path), code_only=True) for path in locations]
        return digests[0] if len(digests) == 1 else digests
    return dependency_digest(spec.origin)


def _compute_identity(device):
    gpu = torch.device(device)
    return dict(
        device_type=gpu.type,
        accelerator=(torch.cuda.get_device_name(gpu) if gpu.type == "cuda" else None),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        precision=torch.get_float32_matmul_precision(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
    )


def _prepared_args(args, root, fps, with_depth):
    load = SimpleNamespace(input_dir=args.input_dir, output_dir=str(root / "01_load"), target_fps=fps)
    align = SimpleNamespace(
        input_dir=load.output_dir,
        output_dir=str(root / "02_align"),
        skip=args.action_skip,
        no_smooth=False,
        smooth_window=11,
    )
    mask = SimpleNamespace(
        zarr_dir=args.input_dir,
        output_dir=str(root / "03_mask"),
        sam3_checkpoint=args.sam3_checkpoint,
        device=args.device,
        fps=fps,
        dilation_px=0,
        body_prompt=args.body_prompt,
        mask_mode=args.mask_mode,
        no_body=args.no_body,
        episodes=args.episodes,
        max_frames=None,
    )
    fill = SimpleNamespace(
        zarr_dir=args.input_dir,
        mask_dir=mask.output_dir,
        output_dir=str(root / "04_inpaint"),
        episodes=args.episodes,
        mask_dilation=4,
        fps=fps,
        save_frames=False,
        max_frames=0,
        fp16=True,
        ref_stride=10,
        neighbor_length=10,
        subvideo_length=80,
        raft_iter=20,
    )
    depth = (
        SimpleNamespace(
            input_dir=fill.output_dir,
            output_dir=str(root / "05_depth"),
            model_id=None,
            backend="auto",
            device=args.device,
            batch=4,
            dtype="fp16",
            process_res=504,
            episodes=args.episodes,
        )
        if with_depth
        else None
    )
    return load, align, mask, fill, depth


def prepare_frontend(args, root, fps, with_depth):
    load, align, mask, fill, depth = _prepared_args(args, root, fps, with_depth)
    if getattr(args, "frontend_cache", None) is None:
        for index, (options, stage) in enumerate(
            ((load, loader), (align, action_alignment), (mask, hand_mask), (fill, inpaint), (depth, depth_estimate)),
            start=1,
        ):
            if options is not None:
                print(f"[{index}/8] {stage.__name__.rsplit('.', 1)[-1]}", flush=True)
                stage.run(options)
        return

    input_dir = Path(args.input_dir)
    sources = {Path(p).name: Path(p) for p in loader.discover_episodes(args.input_dir)}
    episodes = list(dict.fromkeys(args.episodes or sources))
    if not episodes or any(episode not in sources for episode in episodes):
        raise ValueError(f"Unknown or absent raw episodes: {[ep for ep in episodes if ep not in sources]}")
    cache_root = Path(args.frontend_cache).resolve()
    if cache_root == root.resolve() or root.resolve() in cache_root.parents or cache_root in root.resolve().parents:
        raise ValueError("The shared frontend cache must be outside the job output directory")
    if (
        cache_root == input_dir.resolve()
        or input_dir.resolve() in cache_root.parents
        or cache_root in input_dir.resolve().parents
    ):
        raise ValueError("The shared frontend cache must be outside the raw input directory")
    cache = FrontendCache(cache_root)

    # Hash the raw blobs and annotations once per episode. Source path also matters
    # because the loader writes it verbatim into the aligned artifact.
    inputs = {ep: dict(episode=ep, raw=input_digest(sources[ep]), path=str(sources[ep])) for ep in episodes}
    frontend_code = _fingerprint(__file__, FrontendCache.run.__code__.co_filename)
    common = software_versions("numpy", "scipy", "zarr", "numcodecs", "simplejpeg")
    imaging = software_versions("torch", "torchvision", "Pillow", "imageio", "opencv-python", "opencv-python-headless")
    encoder = video_encoder_identity()
    compute = _compute_identity(args.device)

    def run(stage, module, options, upstream, identity, expected=(), suffix="", skippable=()):
        settings = {
            key: value
            for key, value in vars(options).items()
            if key
            not in {
                "input_dir",
                "zarr_dir",
                "mask_dir",
                "output_dir",
                "device",
                "episodes",
                "sam3_checkpoint",
                "model_id",
            }
        }
        recipes = {
            ep: dict(
                stage=stage,
                input=inputs[ep],
                frontend_code=frontend_code,
                dependencies=identity,
                parameters=settings,
                upstream=upstream.get(ep),
            )
            for ep in episodes
        }

        def build(directory, names):
            stage_args = SimpleNamespace(**{**vars(options), "output_dir": str(directory), "episodes": names})
            if module is inpaint:
                scratch = Path(config.PROPAINTER_STAGE_ROOT)
                scratch.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="frontend-", dir=scratch) as stage_root:
                    stage_args.stage_root = stage_root
                    module.run(stage_args)
            else:
                module.run(stage_args)
            # The raw directory is shared with other consumers. A changed input
            # during an expensive miss must never be published under its old key.
            for episode in names:
                if input_digest(sources[episode]) != inputs[episode]["raw"]:
                    raise RuntimeError(f"Raw episode changed during frontend preparation: {episode}")

        entries = cache.run(stage, options.output_dir, recipes, build, expected, suffix=suffix, allow_missing=skippable)
        return {ep: {"key": value["key"], "files": value["files"]} for ep, value in entries.items()}

    loaded = run(
        "01_load",
        loader,
        load,
        {},
        dict(code=_fingerprint(loader.__file__), software=common),
        suffix=".npz",
        skippable=episodes,
    )
    no_alignment = [ep for ep in episodes if loaded[ep]["files"] is None]
    aligned = run(
        "02_align",
        action_alignment,
        align,
        loaded,
        dict(code=_fingerprint(action_alignment.__file__), software=common),
        suffix=".npz",
        skippable=no_alignment,
    )
    for ep in episodes:
        # SAM3 can borrow intrinsics, so include the exact resolved calibration.
        attrs, borrowed = config.fallback_episode_attrs(str(sources[ep]))
        calibration = {key: attrs.get(key) for key in ("intrinsics", "features")} if attrs else None
        inputs[ep] = {**inputs[ep], "sam3_intrinsics": dict(source=borrowed, attributes=calibration)}
    checkpoint = config.resolve_sam3_checkpoint(mask.sam3_checkpoint)
    if checkpoint is None:
        raise ValueError("No SAM3 checkpoint configured for the raw frontend")
    masked = run(
        "03_mask",
        hand_mask,
        mask,
        {},
        dict(
            code=_fingerprint(hand_mask.__file__, config.__file__),
            software={**common, **imaging},
            model=dependency_digest(checkpoint),
            sam3_code=_package_code("sam3"),
            accelerator=compute,
            encoder=encoder,
        ),
        expected=("masks.npz", "person_masks.npz", "hand_arm_masks.npz", "mask_overlay.mp4"),
    )
    filled = run(
        "04_inpaint",
        inpaint,
        fill,
        masked,
        dict(
            code=_fingerprint(inpaint.__file__, config.__file__),
            software={**common, **imaging},
            propainter=dependency_digest(Path(config.PROPAINTER_DIR), code_only=True),
            accelerator=_compute_identity("cuda:0"),
            encoder=encoder,
        ),
        expected=("bg.mp4", "meta.json", "debug_3panel.mp4"),
    )
    if depth is not None:
        depth.model_id = depth_estimate.resolve_model_id(depth.model_id)
        resolved_depth = Path(depth.model_id)
        if resolved_depth.exists():
            backend = depth_estimate.detect_backend(depth.model_id)
            package = "depth_anything_3" if backend == "da3" else "transformers"
            run(
                "05_depth",
                depth_estimate,
                depth,
                filled,
                dict(
                    code=_fingerprint(depth_estimate.__file__, config.__file__),
                    software={**common, **imaging},
                    model=dependency_digest(resolved_depth),
                    model_code=_package_code(package),
                    accelerator=compute,
                    encoder=encoder,
                ),
                expected=("scene_depth.npz", "depth_vis.mp4"),
            )
        else:
            # A mutable remote revision cannot be identified from its repository name.
            depth_estimate.run(depth)
            cache.events.append(dict(stage="05_depth", bypassed="model files not locally identifiable"))
    (root / "frontend_cache.json").write_text(
        json.dumps(dict(cache_root=str(cache_root), events=cache.events), indent=2) + "\n"
    )
    return [episode for episode in episodes if aligned[episode]["files"] is not None]

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Content-addressed snapshots for Panda + dexterous run-all, local Linux filesystems."""

from contextlib import contextmanager
import fcntl
from importlib import metadata, util
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import sys
import platform


FRONT = ("01_load", "02_align", "03_mask", "04_inpaint")
PANDA = ("06_retarget",)
SCHEMA = 2


def digest(file):
    with Path(file).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def fingerprint(directory):
    """Include relative names and file bytes. Follow linked inputs, rejecting directory cycles."""

    def walk(folder, parents):
        real = folder.resolve(strict=True)
        if real in parents:
            raise ValueError(f"Input directory cycle at {folder}")
        return key(
            {
                p.name: walk(p, parents | {real}) if p.is_dir() else digest(p)
                for p in sorted(folder.iterdir())
                if p.name not in (".git", "__pycache__") and p.suffix != ".pyc"
            }
        )

    return walk(Path(directory), set())


def runtime_identity():
    packages = {}
    for package in (
        "numpy",
        "scipy",
        "mujoco",
        "mink",
        "torch",
        "torchvision",
        "triton",
        "opencv-python-headless",
        "opencv-python",
        "zarr",
        "simplejpeg",
        "transformers",
    ):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    ffmpeg = shutil.which("ffmpeg")
    return dict(
        python=sys.version,
        platform=platform.platform(),
        packages=packages,
        image=os.getenv("EGO2ROBOT_RUNTIME_ID"),
        gl=os.getenv("MUJOCO_GL"),
        ffmpeg=digest(ffmpeg) if ffmpeg else None,
    )


def sam3_source():
    spec = util.find_spec("sam3")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("Shared cache requires an installed SAM3 package")
    return [fingerprint(folder) for folder in spec.submodule_search_locations]


def inventory(base, names, inputs_only=False):
    output = {}
    for name in names:
        folder = base / name
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"Missing or linked output: {folder}")
        for file in sorted(folder.rglob("*")):
            if file.is_symlink():
                raise ValueError(f"Unexpected output link: {file}")
            if file.is_file() and (not inputs_only or file.name != "meta.json"):
                output[str(file.relative_to(base))] = digest(file)
    if not output:
        raise ValueError("No shared artifacts produced")
    return output


def read_json(file):
    return json.loads(file.read_text())


def frame_count(path, expected):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        count = 0
        while cap.grab():
            count += 1
    finally:
        cap.release()
    if not expected or count != expected:
        raise ValueError(f"{path}: {count} frames, expected {expected}")


def validate_front(root, episodes):
    import numpy as np

    for ep in episodes:
        with np.load(root / "01_load" / f"{ep}.npz") as a, np.load(root / "02_align" / f"{ep}.npz") as b:
            n = len(a["obs_head_pose"])
            if n == 0 or len(b["state"]) != n or not np.array_equal(a["timestamps_ns"], b["timestamps_ns"]):
                raise ValueError(f"Incomplete load/align for {ep}")
        bg = root / "04_inpaint" / ep
        meta = read_json(bg / "meta.json")
        if meta["episode"] != ep or meta["n_frames"] != n:
            raise ValueError(f"Frame alignment mismatch for {ep}")
        mask_dir = root / "03_mask" / ep
        for name in ("masks.npz", "hand_arm_masks.npz", "person_masks.npz"):
            with np.load(mask_dir / name) as z:
                if z["masks"].shape != (n, meta["height"], meta["width"]):
                    raise ValueError(f"Unexpected mask shape in {name}")
        frame_count(mask_dir / "mask_overlay.mp4", n)
        frame_count(bg / "bg.mp4", n)


def validate_panda(root, episodes):
    import numpy as np

    folder = root / "06_retarget"
    rows = read_json(folder / "summary.json")
    if sorted(r["episode"] for r in rows) != sorted(episodes):
        raise ValueError("Incomplete Panda episode set")
    statuses = {}
    for row in rows:
        ep = row["episode"]
        n = read_json(root / "04_inpaint" / ep / "meta.json")["n_frames"]
        report = read_json(folder / f"{ep}_joint_pose.json")
        if not isinstance(report["before"], dict):
            raise ValueError("No angular baseline")
        with np.load(folder / f"{ep}_joint_pose_seed.npz") as seed:
            for k in ("qpos", "qadr", "p", "R", "masks", "positions", "quaternions", "fps", "config"):
                if seed[k].size == 0:
                    raise ValueError(f"Incomplete Panda seed {ep}: {k}")
            if (
                seed["p"].shape != (n, 2, 3)
                or seed["R"].shape != (n, 2, 3, 3)
                or seed["masks"].shape != (n, 2)
                or len(seed["qpos"]) != n
            ):
                raise ValueError(f"Panda seed frame count mismatch: {ep}")
        ik = folder / f"{ep}_ik.npz"
        if row.get("output") and not row.get("error") and not report["search_exhausted"]:
            with np.load(ik) as z:
                if len(z["qpos"]) != n:
                    raise ValueError(f"Incomplete IK for {ep}")
            frame_count(folder / f"{ep}_robot_on_bg.mp4", n)
            statuses[ep] = "ik"
        elif (
            row.get("output") is None
            and not ik.exists()
            and report["search_exhausted"]
            and row.get("error", "").startswith(ep + ": joint-pose recovery exhausted all candidates")
        ):
            statuses[ep] = "rejected_seed"
        else:
            raise ValueError(f"Panda error cannot be cached: {row}")
    return statuses


def copy_stages(src, dst, names):
    for name in names:
        shutil.copytree(src / name, dst / name)


def localize_summary(root):
    path = root / "06_retarget/summary.json"
    rows = read_json(path)
    for row in rows:
        if row.get("output"):
            row["output"] = str(path.parent / (row["episode"] + "_robot_on_bg.mp4"))
    path.write_text(json.dumps(rows, indent=2))


class Store:
    """Writers build in a private job. Never share writable output folders or inodes."""

    def __init__(self, cache):
        self.cache = Path(cache)

    def materialize(self, layer, identity, names, root, build, validate, check_source):
        token = key(identity)
        group = self.cache / layer
        group.mkdir(parents=True, exist_ok=True)
        entry = group / token
        start = time.monotonic()
        stats = dict(key=token, status="miss")
        with (group / (token + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stats["wait_s"] = time.monotonic() - start
            check_source()
            for orphan in group.glob("." + token + ".tmp-*"):
                if orphan.is_dir() and not orphan.is_symlink():
                    shutil.rmtree(orphan)
            if entry.is_symlink():
                raise ValueError("Unexpected linked cache entry")
            if entry.exists():
                try:
                    record = read_json(entry / "manifest.json")
                    if (
                        record["key"] != token
                        or key(record["identity"]) != token
                        or inventory(entry, names) != record["files"]
                    ):
                        raise ValueError("Cache checksum mismatch")
                    stats.update(producer=record["producer"], outcomes=record["outcomes"])
                except (OSError, ValueError, KeyError, TypeError) as error:
                    stats.update(status="rebuild", reason=str(error))
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                else:
                    with tempfile.TemporaryDirectory(dir=root, prefix=".restore-") as tmp:
                        tmp = Path(tmp)
                        copy_stages(entry, tmp, names)
                        if inventory(tmp, names) != record["files"]:
                            raise IOError("Failed to restore cache snapshot")
                        for name in names:
                            (tmp / name).rename(root / name)
                    if names == PANDA:
                        localize_summary(root)
                    stats.update(status="hit", seconds=time.monotonic() - start)
                    return stats
            build()
            outcomes = validate()
            check_source()
            with tempfile.TemporaryDirectory(dir=group, prefix="." + token + ".tmp-") as tmp:
                tmp = Path(tmp)
                copy_stages(root, tmp, names)
                files = inventory(tmp, names)
                if files != inventory(root, names):
                    raise IOError("Snapshot differs from producer")
                record = dict(key=token, identity=identity, files=files, producer=str(root), outcomes=outcomes)
                (tmp / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2))
                tmp.rename(entry)
            stats.update(producer=str(root), outcomes=outcomes, seconds=time.monotonic() - start)
            return stats


class SharedRun:
    def __init__(self, args, root, with_depth):
        self.root = root
        self.args = args
        self.started = time.monotonic()
        self.metrics = dict(
            start_unix=time.time(),
            stages={},
            cache={},
            hand=args.end_effector,
            gpu=os.getenv("EGO2ROBOT_PHYSICAL_GPU"),
            mode=getattr(args, "shared_cache", "off"),
        )
        self.mode = self.metrics["mode"]
        if self.mode not in ("off", "front", "all"):
            raise ValueError("shared_cache must be off, front or all")
        if self.mode != "off":
            reason = None
            if args.robot_type != "panda" or args.end_effector == "parallel_gripper":
                reason = "not a Panda hand job"
            elif with_depth or args.hand_depth_mode != "alpha":
                reason = "depth mode"
            elif not args.joint_pose:
                reason = "no joint-pose seed requested"
            elif any(root.iterdir()):
                reason = "existing output directory"
            if reason:
                self.metrics["bypass"] = reason
                self.mode = "off"
                print("SHARED_CACHE_BYPASS", reason, flush=True)
            else:
                configured = os.getenv("EGO2ROBOT_SHARED_CACHE_DIR")
                cache = Path(configured).expanduser() if configured else Path.home() / ".cache" / "ego2dex"
                cache = cache.resolve()
                source = Path(args.input_dir).resolve()
                output = root.resolve()
                if cache.is_relative_to(source) or cache.is_relative_to(output) or output.is_relative_to(cache):
                    raise ValueError("Shared cache must be outside the input and output directories")
                self.store = Store(cache)
        self.metrics["effective_mode"] = self.mode

    def save(self):
        self.metrics["elapsed_s"] = time.monotonic() - self.started
        path = self.root / "stage_metrics.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.metrics, indent=2))
        tmp.replace(path)

    @contextmanager
    def stage(self, name):
        t = time.monotonic()
        record = dict(start_unix=time.time(), status="failed")
        self.metrics["stages"][name] = record
        try:
            yield
            record["status"] = "complete"
        finally:
            record.update(elapsed_s=time.monotonic() - t, end_unix=time.time())
            self.save()
            print("STAGE_TIME", name, round(record["elapsed_s"], 3), flush=True)

    def source_digest(self):
        # Load/align process every episode, and intrinsics may come from a sibling.
        base = Path(self.args.input_dir)
        return key(
            {p.name: fingerprint(p) for p in sorted(base.iterdir()) if p.is_dir() and (p / "zarr.json").is_file()}
        )

    def unchanged(self):
        if self.source_digest() != self.raw_digest:
            raise RuntimeError("Input changed during shared run. Retry in a fresh output directory.")

    def prepare(self, frontend, panda):
        from steps import config, loader

        a = self.args
        base = Path(a.input_dir).resolve()
        if base == self.root.resolve() or base in self.root.resolve().parents:
            raise ValueError("Output must be outside the Zarr input directory")
        available = [Path(p).name for p in loader.discover_episodes(str(base))]
        self.episodes = list(a.episodes or available)
        if not self.episodes or len(set(self.episodes)) != len(self.episodes) or set(self.episodes) - set(available):
            raise ValueError("Missing, duplicated or unknown Zarr episode")
        self.raw_digest = self.source_digest()
        src = Path(__file__).resolve().parents[1]
        steps = src / "steps"
        model = config.resolve_sam3_checkpoint(a.sam3_checkpoint)
        if not model:
            raise ValueError("No SAM3 checkpoint")
        front_code = [
            "pipeline.py",
            "steps/shared_cache.py",
            "steps/loader.py",
            "steps/action_alignment.py",
            "steps/config.py",
            "steps/hand_mask.py",
            "steps/inpaint.py",
        ]

        def parameters(namespace):
            return {k: v for k, v in vars(namespace).items() if not k.endswith("_dir")}

        self.front_id = dict(
            schema=SCHEMA,
            episodes=self.episodes,
            input_dir=str(a.input_dir),
            zarr=self.raw_digest,
            stages=[parameters(x) for x in frontend],
            code={n: digest(src / n) for n in front_code},
            runtime=runtime_identity(),
            sam3=digest(model),
            sam3_code=sam3_source(),
            overlay=fingerprint(os.environ["EGO2ROBOT_FRONTEND_OVERLAY"])
            if os.getenv("EGO2ROBOT_FRONTEND_OVERLAY")
            else None,
            propainter=fingerprint(config.PROPAINTER_DIR),
        )
        if self.mode == "all":
            env_names = (
                "BASE_POSITION_WARM_START",
                "BASE_SEARCH_WORKERS",
                "CANDIDATE_WORKERS",
                "JOINT_POSE_REPAIR_OVERLAP",
                "INITIAL_REPAIR_FRAME_WORKERS",
            )
            self.panda_id = dict(
                schema=SCHEMA,
                frontend=key(self.front_id),
                params=parameters(panda),
                source=fingerprint(steps / "retarget"),
                code={p.name: digest(p) for p in steps.glob("*.py")},
                assets=fingerprint(Path(config.MENAGERIE_DIR) / "franka_emika_panda"),
                env={k: os.environ.get("EGO2ROBOT_" + k) for k in env_names},
            )

    def execute(self, modules, panda):
        if self.mode != "off":
            with self.stage("fingerprint"):
                self.prepare([args for _, _, args in modules[:4]], panda[2])

        def invoke(items):
            for name, module, params in items:
                with self.stage(name):
                    module.run(params)

        def reuse(layer, identity, names, items, validate):
            with self.stage("cache_" + layer):
                info = self.store.materialize(
                    layer,
                    identity,
                    names,
                    self.root,
                    lambda: invoke(items),
                    lambda: validate(self.root, self.episodes),
                    self.unchanged,
                )
                self.metrics["cache"][layer] = info
                print("SHARED_CACHE", layer, info["status"], info["key"], flush=True)

        if self.mode == "off":
            invoke(modules)
        else:
            reuse("front", self.front_id, FRONT, modules, validate_front)
        if self.mode == "all":
            # Bind Panda to the exact front-end bytes it will consume, including rebuilds.
            self.panda_id["upstream"] = key(inventory(self.root, FRONT, inputs_only=True))
            reuse("panda", self.panda_id, PANDA, [panda], validate_panda)
        else:
            invoke([panda])
        if self.mode != "off":
            self.unchanged()

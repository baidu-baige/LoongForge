# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Content-checked, per-episode cache for the raw gripper frontend."""

from contextlib import ExitStack
from importlib import metadata
from io import DEFAULT_BUFFER_SIZE
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _digest_file(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(128 * DEFAULT_BUFFER_SIZE), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
        after = os.fstat(stream.fileno())
    current = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(
        getattr(before, field) != getattr(after, field) or getattr(after, field) != getattr(current, field)
        for field in fields
    ):
        raise OSError(f"File changed while computing frontend cache identity: {path}")
    return digest


def _files(path, suffixes=None):
    """Fingerprint contents and relative names, following Zarr or model symlinks."""
    result = {}

    def visit(directory, relative, ancestors):
        info = directory.stat()
        identifier = info.st_dev, info.st_ino
        if identifier in ancestors:
            raise ValueError(f"Cycle in cache input: {directory}")
        ancestors = ancestors | {identifier}
        for item in sorted(directory.iterdir()):
            rel = relative / item.name
            if item.is_dir():
                if suffixes is None or item.name not in (".git", "__pycache__", ".pytest_cache"):
                    visit(item, rel, ancestors)
            elif (suffixes is None or item.suffix in suffixes) and item.is_file():
                result[rel.as_posix()] = _digest_file(item)

    visit(path, Path(), set())
    return result


def input_digest(path):
    return hashlib.sha256(_json_bytes(_files(path))).hexdigest()


def dependency_digest(path, code_only=False):
    path = Path(path).resolve(strict=True)
    if path.is_file():
        return _digest_file(path)
    suffixes = (
        {".py", ".json", ".yaml", ".yml", ".gz", ".so", ".txt", ".pt", ".pth", ".safetensors"} if code_only else None
    )
    files = _files(path, suffixes)
    if not files:
        raise ValueError(f"No fingerprintable files in frontend dependency: {path}")
    return hashlib.sha256(_json_bytes(files)).hexdigest()


def software_versions(*packages):
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def video_encoder_identity():
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
    return result.stdout


def _payload_hash(path):
    return _files(path) if path.is_dir() else {".": _digest_file(path)}


def _inspect(entry, artifact, key):
    try:
        manifest = json.loads((entry / "entry.json").read_text())
        if manifest["key"] != key:
            return None
        if hashlib.sha256(_json_bytes(manifest["recipe"])).hexdigest() != key:
            return None
        path = entry / artifact
        expected = manifest["files"]
        if expected is None:
            if path.exists():
                return None
        elif _payload_hash(path) != expected:
            return None
        return manifest
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _materialize(source, destination):
    """Keep job outputs independent of shared cache files and replace whole artifacts."""
    with tempfile.TemporaryDirectory(prefix=".frontend-", dir=destination.parent) as temp:
        temp = Path(temp)
        visible = temp / "new"
        previous = temp / "previous"
        if source is not None:
            if source.is_dir():
                shutil.copytree(source, visible)
            else:
                shutil.copy2(source, visible)
        if os.path.lexists(destination):
            os.replace(destination, previous)
        try:
            if source is not None:
                os.replace(visible, destination)
        except BaseException:
            if previous.exists() or previous.is_symlink():
                os.replace(previous, destination)
            raise


class FrontendCache:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = []

    def run(self, stage, output, recipes, build, expected_files=(), suffix="", allow_missing=()):
        """Build cache misses together so the SAM3 model stays resident for the batch."""
        start = time.monotonic()
        directory = self.root / stage
        directory.mkdir(parents=True, exist_ok=True)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        keys = {episode: hashlib.sha256(_json_bytes(recipe)).hexdigest() for episode, recipe in recipes.items()}
        if len(set(keys.values())) != len(keys):
            raise ValueError(f"Frontend cache recipes must distinguish episode names: {stage}")
        manifests, misses = {}, []
        with ExitStack() as locks:
            for key in sorted(keys.values()):
                lock = locks.enter_context((directory / (key + ".lock")).open("a"))
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            for episode, key in keys.items():
                manifest = _inspect(directory / key, episode + suffix, key)
                if manifest is None:
                    misses.append(episode)
                else:
                    manifests[episode] = manifest
            build_start = time.monotonic()
            if misses:
                with tempfile.TemporaryDirectory(prefix=".build-", dir=directory) as temp:
                    staging = Path(temp)
                    build(staging, misses)
                    for episode in misses:
                        artifact = episode + suffix
                        produced = staging / artifact
                        if not produced.exists():
                            if episode not in allow_missing:
                                raise RuntimeError(f"Frontend stage {stage} did not produce {episode}")
                            files = None
                        else:
                            for name in expected_files:
                                required = produced / name
                                if not required.is_file() or not required.stat().st_size:
                                    raise RuntimeError(
                                        f"Frontend stage {stage} produced an incomplete artifact: {required}"
                                    )
                            files = _payload_hash(produced)
                            if not files or (produced.is_file() and not produced.stat().st_size):
                                raise RuntimeError(f"Frontend stage {stage} produced an empty artifact: {produced}")
                        key = keys[episode]
                        manifest = dict(key=key, recipe=recipes[episode], files=files)
                        entry = staging / (".entry-" + key)
                        entry.mkdir()
                        if files is not None:
                            os.replace(produced, entry / artifact)
                        (entry / "entry.json").write_bytes(_json_bytes(manifest))
                        destination = directory / key
                        if destination.exists():
                            os.replace(destination, staging / (".old-" + key))
                        os.replace(entry, destination)
                        manifests[episode] = manifest
            build_wall = time.monotonic() - build_start if misses else 0.0
            for episode, manifest in manifests.items():
                artifact = episode + suffix
                value = directory / manifest["key"] / artifact if manifest["files"] is not None else None
                _materialize(value, output / artifact)
        self.events.append(
            dict(
                stage=stage,
                hits=len(keys) - len(misses),
                misses=len(misses),
                build_s=build_wall,
                wall_s=time.monotonic() - start,
                keys=keys,
            )
        )
        print("FRONTEND_CACHE", stage, "hits", len(keys) - len(misses), "misses", len(misses), flush=True)
        return manifests

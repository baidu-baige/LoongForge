# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The dataset landing rule.

``<landing>/data/datasets/<model>/`` must be flat: regular files at the top
level plus at most one sub-directory named ``transforms``.  A migration often
brings a package-shaped tree (``reader/loader.py``, ``reader/transforms/x.py``);
this module plans and applies the flattening without ever overwriting a file.

Safety:
- a destination collision is a conflict and blocks the whole apply;
- symlinked directories are conflicts (we never follow them);
- only ``__pycache__`` is deleted (generated artefacts), everything else is
  moved, and the move is recorded in a manifest for rollback.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "LayoutConflict",
    "LayoutPlan",
    "Move",
    "apply_flatten",
    "plan_flatten",
    "validate_flat",
]

ALLOWED_SUBDIR = "transforms"
_GENERATED_DIRS = frozenset({"__pycache__"})


class LayoutConflict(RuntimeError):
    """The flatten plan cannot be applied without losing a file."""


@dataclass(frozen=True)
class Move:
    src: Path
    dst: Path

    def to_dict(self) -> dict:
        return {"src": str(self.src), "dst": str(self.dst)}


@dataclass(frozen=True)
class LayoutPlan:
    root: Path
    moves: tuple[Move, ...] = ()
    conflicts: tuple[str, ...] = ()
    dirs_to_prune: tuple[Path, ...] = ()
    dirs_to_delete: tuple[Path, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.conflicts

    def to_dict(self) -> dict:
        return {
            "root": str(self.root),
            "moves": [move.to_dict() for move in self.moves],
            "conflicts": list(self.conflicts),
            "dirs_to_prune": [str(path) for path in self.dirs_to_prune],
            "dirs_to_delete": [str(path) for path in self.dirs_to_delete],
        }


def _target_for(root: Path, file_path: Path, subtree: Path) -> Path:
    relative = file_path.relative_to(subtree)
    parts = relative.parts
    if ALLOWED_SUBDIR in parts:
        # Keep everything after the last ``transforms`` component together:
        # a/b/transforms/ops.py -> <root>/transforms/ops.py
        index = len(parts) - 1 - list(reversed(parts)).index(ALLOWED_SUBDIR)
        tail = parts[index + 1 :]
        if not tail:
            return root / ALLOWED_SUBDIR / relative.name
        return root / ALLOWED_SUBDIR / Path(*tail)
    # Otherwise flatten to the basename: a/b/reader.py -> <root>/reader.py
    return root / relative.name


def plan_flatten(root: Path | str) -> LayoutPlan:
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"dataset directory does not exist: {root}")

    moves: list[Move] = []
    conflicts: list[str] = []
    prune: list[Path] = []
    delete: list[Path] = []
    claimed: dict[Path, Path] = {}

    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if entry.name == ALLOWED_SUBDIR and entry.is_dir() and not entry.is_symlink():
            continue
        if entry.is_file() or entry.is_symlink():
            continue
        if not entry.is_dir():
            continue
        if entry.is_symlink():
            conflicts.append(f"{entry}: symlinked directory is not flattened automatically")
            continue
        if entry.name in _GENERATED_DIRS:
            # Top-level caches are generated artefacts: delete, never flatten.
            delete.append(entry)
            continue

        for current_dir, dirnames, filenames in os.walk(entry, followlinks=False):
            current = Path(current_dir)
            for dirname in list(dirnames):
                candidate = current / dirname
                if candidate.is_symlink():
                    conflicts.append(
                        f"{candidate}: symlinked directory is not flattened automatically"
                    )
                    dirnames.remove(dirname)
                elif dirname in _GENERATED_DIRS:
                    delete.append(candidate)
                    dirnames.remove(dirname)
                else:
                    prune.append(candidate)
            for filename in filenames:
                source = current / filename
                destination = _target_for(root, source, entry)
                if destination in claimed and claimed[destination] != source:
                    conflicts.append(
                        f"{source} and {claimed[destination]} both flatten to {destination}"
                    )
                    continue
                claimed[destination] = source
                if destination.exists() and not _same_file(source, destination):
                    conflicts.append(f"{destination} already exists; refusing to overwrite")
                    continue
                if destination == source:
                    continue
                moves.append(Move(src=source, dst=destination))

        prune.append(entry)

    # Deepest first so empty parents can be removed after their children.
    prune = sorted(set(prune), key=lambda path: len(path.parts), reverse=True)
    delete = sorted(set(delete), key=lambda path: len(path.parts), reverse=True)
    return LayoutPlan(
        root=root,
        moves=tuple(sorted(moves, key=lambda move: str(move.src))),
        conflicts=tuple(sorted(set(conflicts))),
        dirs_to_prune=tuple(prune),
        dirs_to_delete=tuple(delete),
    )


def _same_file(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve() or os.path.samefile(left, right)
    except OSError:
        return False


def apply_flatten(
    plan: LayoutPlan,
    *,
    manifest_path: Path | str | None = None,
    dry_run: bool = False,
) -> dict:
    """Apply ``plan``.  Raises :class:`LayoutConflict` before any mutation."""

    if plan.conflicts:
        raise LayoutConflict("; ".join(plan.conflicts))
    if not plan.root.exists():
        raise FileNotFoundError(f"dataset directory does not exist: {plan.root}")

    manifest = {
        "root": str(plan.root),
        "dry_run": bool(dry_run),
        "moved": [],
        "deleted": [],
        "pruned": [],
        "conflicts": [],
    }

    if not dry_run:
        for move in plan.moves:
            move.dst.parent.mkdir(parents=True, exist_ok=True)
            if move.dst.exists() and not _same_file(move.src, move.dst):
                raise LayoutConflict(f"{move.dst} appeared during flatten; refusing to overwrite")
            shutil.move(str(move.src), str(move.dst))
            manifest["moved"].append(move.to_dict())

        for directory in plan.dirs_to_delete:
            if directory.exists():
                shutil.rmtree(directory)
                manifest["deleted"].append(str(directory))

        for directory in plan.dirs_to_prune:
            if not directory.exists():
                continue
            try:
                directory.rmdir()
                manifest["pruned"].append(str(directory))
            except OSError:
                # Not empty: a conflict should have caught this, but never
                # destroy data to make the shape pass.
                manifest["conflicts"].append(f"{directory} is not empty after flatten")
    else:
        manifest["moved"] = [move.to_dict() for move in plan.moves]
        manifest["deleted"] = [str(path) for path in plan.dirs_to_delete]
        manifest["pruned"] = [str(path) for path in plan.dirs_to_prune]

    if manifest_path is not None:
        target = Path(manifest_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(target)

    return manifest


def validate_flat(root: Path | str) -> list[str]:
    """Return human-readable violations; empty means the directory is flat."""

    root = Path(root).expanduser().resolve()
    if not root.exists():
        return [f"dataset directory does not exist: {root}"]
    if not root.is_dir():
        return [f"dataset path is not a directory: {root}"]

    violations: list[str] = []
    for entry in sorted(root.iterdir(), key=lambda item: item.name):
        if entry.name in _GENERATED_DIRS:
            continue
        if entry.is_symlink() and entry.is_dir():
            violations.append(f"{entry}: symlinked directories are not allowed")
            continue
        if not entry.is_dir():
            continue
        if entry.name != ALLOWED_SUBDIR:
            violations.append(
                f"{entry}: only the '{ALLOWED_SUBDIR}' sub-directory is allowed; "
                "flatten the directory contents"
            )
    transforms = root / ALLOWED_SUBDIR
    if transforms.exists() and not transforms.is_dir():
        violations.append(f"{transforms}: '{ALLOWED_SUBDIR}' must be a directory")
    return violations

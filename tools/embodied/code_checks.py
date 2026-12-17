# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Source checks for hand-written rules that no installed linter enforces.

Four rules, each of which was found by hand often enough to be worth
automating:

1. ``comment_language`` -- Chinese in a comment or a docstring. Chinese inside
   any *other* string literal is left alone on purpose: those are error and
   log messages that callers and tests match on, so rewriting them is a
   behaviour change rather than a comment edit.
2. ``unused_imports`` -- an imported name that no code node references.
   ``__all__`` entries count as references (a re-exporting ``__init__`` is the
   normal case) and an import line carrying ``noqa`` is skipped (an import
   kept for its registration side effect is the normal case).
3. ``code_style`` -- over-long lines, trailing whitespace, and missing blank
   lines before a top-level definition. The blank-line rule is computed from
   the AST rather than from a regex over the previous line, because a
   multi-line decorator makes every textual version of that rule wrong.
4. ``reflection`` -- ``getattr`` and its relatives, ``object.__setattr__``,
   ``inspect``, ``importlib`` and ``MappingProxyType`` under
   ``loongforge/embodied/model/arch``. A spec reaches an implementation
   through declared fields and protocols, so a new reflective site is a
   design question rather than a style one. The sites that predate the rule
   are registered in ``REFLECTION_ALLOWED`` by file, enclosing scope and
   name; line numbers would go stale on every unrelated edit.

Usage::

    PYTHONPATH=. python -m tools.embodied.code_checks loongforge/embodied
    PYTHONPATH=. python -m tools.embodied.code_checks \
        --rule code_style --limit 79 tools/embodied

The exit status is the number of findings, capped at 125, so the module is
usable as a shell gate.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# ``pyproject.toml:282`` sets ``line-length = 120`` for the whole repository.
# Pass ``--limit`` to check a subtree written to a narrower local convention.
DEFAULT_LINE_LIMIT = 120

_CJK = re.compile(r"[\u4e00-\u9fff]")

_DEFINITION = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_DOCSTRING_OWNER = (ast.Module, ast.ClassDef, ast.FunctionDef,
                    ast.AsyncFunctionDef)


@dataclass(frozen=True)
class Finding:
    """One rule violation, addressed the way an editor can jump to it.

    Attributes:
        path: Path as it was given on the command line.
        line: 1-based line number.
        rule: Name of the rule that fired.
        detail: What is wrong, short enough to read in a list.
    """

    path: str
    line: int
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.detail}"


def _docstring_lines(tree: ast.AST) -> set[int]:
    """Return every line occupied by a module, class, or function docstring.

    Args:
        tree: Parsed module.

    Returns:
        The set of 1-based line numbers.
    """
    out: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _DOCSTRING_OWNER):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if (isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)):
            end = first.end_lineno or first.lineno
            out.update(range(first.lineno, end + 1))
    return out


def _literal_lines(tree: ast.AST, docstrings: set[int]) -> set[int]:
    """Return every line occupied by a string literal that is not a docstring.

    Args:
        tree: Parsed module.
        docstrings: Output of ``_docstring_lines``, whose literals are
            comment-like and so must not be excused.

    Returns:
        The set of 1-based line numbers.
    """
    out: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Constant, ast.JoinedStr)):
            continue
        if not hasattr(node, "lineno") or node.lineno in docstrings:
            continue
        end = node.end_lineno or node.lineno
        out.update(range(node.lineno, end + 1))
    return out


def comment_language(path: str, src: str) -> list[Finding]:
    """Report Chinese characters outside a runtime string literal.

    Args:
        path: Path used in the findings.
        src: File contents.

    Returns:
        One finding per offending line.
    """
    tree = ast.parse(src, path)
    docstrings = _docstring_lines(tree)
    literals = _literal_lines(tree, docstrings)
    out = []
    for i, line in enumerate(src.splitlines(), 1):
        if not _CJK.search(line):
            continue
        if i in literals and i not in docstrings:
            continue
        out.append(Finding(path, i, "comment_language",
                           f"Chinese in a comment or docstring: "
                           f"{line.strip()[:72]}"))
    return out


def _exported_names(tree: ast.AST) -> set[str]:
    """Return the string entries of every ``__all__`` assignment.

    Args:
        tree: Parsed module.

    Returns:
        The exported names.
    """
    out: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "__all__"
                   for target in node.targets):
            continue
        for element in getattr(node.value, "elts", ()):
            if isinstance(element, ast.Constant) and isinstance(
                    element.value, str):
                out.add(element.value)
    return out


def unused_imports(path: str, src: str) -> list[Finding]:
    """Report imported names that no code node references.

    Args:
        path: Path used in the findings.
        src: File contents.

    Returns:
        One finding per unused import, ordered by line.
    """
    lines = src.split("\n")
    tree = ast.parse(src, path)
    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        end = node.end_lineno or node.lineno
        if any("noqa" in lines[i - 1] for i in range(node.lineno, end + 1)):
            continue
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            if name != "annotations":
                imported[name] = node.lineno
    used = {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name)}
    used |= {node.attr for node in ast.walk(tree)
             if isinstance(node, ast.Attribute)}
    used |= {node.value.id for node in ast.walk(tree)
             if isinstance(node, ast.Attribute)
             and isinstance(node.value, ast.Name)}
    used |= _exported_names(tree)
    return [Finding(path, line, "unused_imports", f"{name} is never used")
            for line, name in sorted((line, name)
                                     for name, line in imported.items()
                                     if name not in used)]


def code_style(path: str, src: str, *,
               limit: int = DEFAULT_LINE_LIMIT) -> list[Finding]:
    """Report over-long lines, trailing whitespace, and missing blank lines.

    The blank-line rule reads the first decorator's line number from the AST,
    so a definition behind a multi-line decorator is judged by where that
    decorator starts. Every textual form of the rule gets this wrong, because
    the line above such a definition is the decorator's closing bracket.

    Args:
        path: Path used in the findings.
        src: File contents.
        limit: Maximum line length, inclusive.

    Returns:
        One finding per violation, in line order.
    """
    lines = src.split("\n")
    out = []
    for i, line in enumerate(lines, 1):
        if len(line) > limit:
            out.append(Finding(path, i, "code_style",
                               f"line is {len(line)} columns, over {limit}"))
        if line != line.rstrip():
            out.append(Finding(path, i, "code_style", "trailing whitespace"))
    for node in ast.parse(src, path).body:
        if not isinstance(node, _DEFINITION):
            continue
        start = min([node.lineno]
                    + [d.lineno for d in node.decorator_list])
        if start > 3 and lines[start - 3:start - 1] != ["", ""]:
            out.append(Finding(path, start, "code_style",
                               "top-level definition needs two blank lines "
                               "above it"))
    return sorted(out, key=lambda finding: finding.line)


REFLECTION_SCOPE = "loongforge/embodied/model/arch/"

_REFLECTIVE_CALLS = frozenset({"getattr", "hasattr", "setattr", "delattr",
                               "vars", "eval", "exec", "__import__",
                               "globals", "locals"})
_REFLECTIVE_ATTRS = frozenset({"__setattr__", "__delattr__", "__dict__",
                               "MappingProxyType"})
_REFLECTIVE_MODULES = frozenset({"inspect", "importlib"})

# (path below REFLECTION_SCOPE, enclosing scope, name) -> why it stays.
_POST_INIT_LOOP = ("a __post_init__ loop over this dataclass's own field "
                   "names; the names are literals in the same function")
REFLECTION_ALLOWED: dict[tuple[str, str, str], str] = {
    ("builder.py", "<module>", "MappingProxyType"):
        "read-only outputs and metrics handed to step hooks for one forward",
    ("builder.py", "WorldModel.__init_subclass__", "vars"):
        "refuses a subclass that overrides the retired sample_timesteps",
    ("diffusion/timesteps.py", "BetaDist.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("geometry.py", "GeometrySpec.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("streams/cache.py", "CacheSignature.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("streams/conditions.py", "ConditionSpec.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("streams/routing.py", "KVRoute.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("streams/spec.py", "StreamSpec.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("streams/state.py", "QKV.__post_init__", "getattr"):
        _POST_INIT_LOOP,
    ("factory/base.py", "ArchModelBase.__init__", "setattr"):
        "towers become nn.Module children named by the declared tower_sources",
    ("factory/base.py", "ArchModelBase.__init__", "getattr"):
        "reads back a tower registered by the setattr above",
    ("factory/base.py", "ArchModelBase.train", "getattr"):
        "reads back a tower registered in __init__",
    ("factory/base.py", "ArchModelBase.build_towers", "getattr"):
        "the checkpoint path field named by TowerSource.path_field",
    ("factory/base.py", "ArchModelBase._sample_at_step", "hasattr"):
        "accepts both a batch object with to_sample and a plain mapping",
    ("spec/__init__.py", "<module>", "__getattr__"):
        "PEP 562 lazy export that breaks the spec <-> world import cycle",
    ("spec/__init__.py", "__getattr__", "getattr"):
        "PEP 562 lazy export that breaks the spec <-> world import cycle",
    ("spec/core.py", "_impl_name", "getattr"):
        "error-message label for an arbitrary callable, lambdas included",
    ("spec/overrides.py", "resolve_diffusion", "getattr"):
        "walks dataclasses.fields() of the provider's diffusion defaults",
    ("towers.py", "build_wan_vae", "getattr"):
        "WanVideoVAE wraps the module in .model, WanVideoVAE38 does not",
}


class _ReflectionVisitor(ast.NodeVisitor):
    """Collect (line, scope, name) for every reflective construct."""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.hits: list[tuple[int, str, str]] = []

    def _hit(self, node: ast.AST, name: str) -> None:
        self.hits.append((node.lineno, ".".join(self.scope) or "<module>",
                          name))

    def _scoped(self, node: ast.AST) -> None:
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "__getattr__" and not self.scope):
            self._hit(node, "__getattr__")
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def visit_Call(self, node: ast.Call) -> None:
        if (isinstance(node.func, ast.Name)
                and node.func.id in _REFLECTIVE_CALLS):
            self._hit(node, node.func.id)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _REFLECTIVE_ATTRS:
            self._hit(node, node.attr)
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in _REFLECTIVE_MODULES:
                self._hit(node, root)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".")[0]
        if root in _REFLECTIVE_MODULES:
            self._hit(node, root)
        for alias in node.names:
            if alias.name in _REFLECTIVE_ATTRS:
                self._hit(node, alias.name)


def reflection(path: str, src: str) -> list[Finding]:
    """Report reflective constructs in the architecture package.

    Files outside ``REFLECTION_SCOPE`` are skipped, since the tools and the
    tests reflect over objects legitimately. A registered site is skipped
    for every occurrence in its scope, so one ``REFLECTION_ALLOWED`` entry
    covers a loop that repeats the same call.

    Args:
        path: Path used in the findings and to decide the scope.
        src: File contents.

    Returns:
        One finding per unregistered site, in line order.
    """
    posix = pathlib.Path(path).as_posix()
    if REFLECTION_SCOPE not in posix:
        return []
    relative = posix.split(REFLECTION_SCOPE, 1)[1]
    visitor = _ReflectionVisitor()
    visitor.visit(ast.parse(src, path))
    return [Finding(path, line, "reflection",
                    f"{name} in {scope}; use a declared field or protocol, "
                    f"or register it in REFLECTION_ALLOWED")
            for line, scope, name in sorted(visitor.hits)
            if (relative, scope, name) not in REFLECTION_ALLOWED]


RULES = {"comment_language": comment_language,
         "unused_imports": unused_imports,
         "code_style": code_style,
         "reflection": reflection}


def expand(paths: Iterable[str]) -> list[str]:
    """Expand directories into the ``.py`` files below them.

    Args:
        paths: Files or directories.

    Returns:
        Sorted paths, with each directory replaced by its Python files.
    """
    out: list[str] = []
    for raw in paths:
        path = pathlib.Path(raw)
        if path.is_dir():
            out.extend(str(child) for child in sorted(path.rglob("*.py")))
        else:
            out.append(str(path))
    return out


def check(paths: Iterable[str], *, rules: Sequence[str] = (),
          limit: int = DEFAULT_LINE_LIMIT) -> list[Finding]:
    """Run the selected rules over the selected files.

    Args:
        paths: Files or directories; directories are expanded.
        rules: Rule names to run, defaulting to all of them.
        limit: Line-length limit handed to ``code_style``.

    Returns:
        Every finding, grouped by file in path order.

    Raises:
        KeyError: A requested rule does not exist.
    """
    selected = tuple(rules) or tuple(RULES)
    unknown = [name for name in selected if name not in RULES]
    if unknown:
        raise KeyError(f"unknown rule(s) {unknown}; known rules are "
                       f"{sorted(RULES)}")
    out: list[Finding] = []
    for path in expand(paths):
        src = pathlib.Path(path).read_text(encoding="utf-8")
        for name in selected:
            rule = RULES[name]
            out.extend(rule(path, src, limit=limit)
                       if rule is code_style else rule(path, src))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Print every finding and return a shell-usable exit status.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        The number of findings, capped at 125 so it survives as an exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+",
                        help="files or directories to check")
    parser.add_argument("--rule", action="append", default=[],
                        choices=sorted(RULES),
                        help="run only this rule; repeatable")
    parser.add_argument("--limit", type=int, default=DEFAULT_LINE_LIMIT,
                        help=f"line-length limit "
                             f"(default {DEFAULT_LINE_LIMIT})")
    args = parser.parse_args(argv)
    findings = check(args.paths, rules=args.rule, limit=args.limit)
    for finding in findings:
        print(finding)
    print(f"--- {len(findings)} finding(s)")
    return min(len(findings), 125)


if __name__ == "__main__":
    sys.exit(main())

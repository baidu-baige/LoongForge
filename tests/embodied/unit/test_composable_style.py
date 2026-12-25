# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""The six hand-written source rules, enforced instead of remembered.

``tools/embodied/code_checks.py`` holds the rules; this file points them at the
architecture package, its tests, and the tools themselves, and asserts zero
findings. Five of the six encode a standing project decision rather than a
style preference:

- comments and docstrings are English, while Chinese inside an error or log
  message is left alone, because tests match on those strings;
- an import is either used, re-exported through ``__all__``, or marked
  ``noqa`` to say it is kept for a registration side effect;
- the architecture package reaches implementations through declared fields
  and protocols, so a reflective call there is either registered with a
  reason or a finding;
- a model's ``modeling.py`` declares class attributes only (``composable/AGENTS.md``
  C1), and a model package defines no ``nn.Module`` (C2). The source rule
  for C2 only sees direct ``torch.nn`` bases, so a case below also imports
  every model package and checks the classes it defines.

Half the cases here check the *checkers*. A source check that has quietly
stopped firing passes every file, which looks exactly like a clean tree, so
each rule is also handed a snippet it must reject.
"""

from __future__ import annotations

import ast
import importlib
import pathlib

import pytest
from torch import nn

from loongforge.models.embodied.composable.factory.base import ArchModelBase
from loongforge.models.embodied.composable.factory.checkpoint import SplitCheckpointMixin
from tools.embodied import code_checks

# ``pyproject.toml:282`` is the authority on line length for the repository.
LIMIT = code_checks.DEFAULT_LINE_LIMIT

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CHECKED = ("loongforge/models/embodied/composable",
           "tools/embodied")


def checked_paths() -> list[str]:
    """Return the directories plus the architecture test files themselves.

    The test files are listed by glob rather than by naming the directory,
    because ``tests/embodied/unit`` also holds the FP8 and optimizer cases,
    which predate these rules and are not in scope here.

    Returns:
        Absolute paths, directories included; ``code_checks.expand`` walks
        them.
    """
    here = pathlib.Path(__file__).parent
    out = [str(REPO_ROOT / path) for path in CHECKED]
    out.extend(str(path) for path in sorted(here.glob("test_composable_*.py")))
    out.append(str(here / "composable_parity.py"))
    return out


@pytest.mark.parametrize("rule", sorted(code_checks.RULES))
def test_the_architecture_sources_satisfy_every_rule(rule):
    """One case per rule, so a failure names which rule broke.

    Reporting every finding rather than the first keeps a single run enough
    to fix the tree.
    """
    findings = code_checks.check(checked_paths(), rules=[rule], limit=LIMIT)
    assert not findings, "\n".join(str(finding) for finding in findings)


def test_every_checked_path_exists_and_holds_python_files():
    """A path that stopped existing would make its rule pass vacuously."""
    expanded = code_checks.expand(checked_paths())
    assert len(expanded) > 60
    for path in CHECKED:
        assert (REPO_ROOT / path).is_dir(), path
        assert any(name.startswith(str(REPO_ROOT / path))
                   for name in expanded), path


def test_chinese_in_a_comment_is_a_finding_but_in_a_message_is_not(tmp_path):
    """The rule's whole point is the distinction between the two.

    The comment and the docstring are findings; the ``ValueError`` text is
    not, because callers and tests match on that string.
    """
    source = tmp_path / "sample.py"
    source.write_text(
        '"""\u6587\u6863."""\n\n\n'
        'def f():\n'
        '    # \u6ce8\u91ca\n'
        '    raise ValueError("\u9519\u8bef")\n',
        encoding="utf-8")
    findings = code_checks.check([str(source)], rules=["comment_language"])
    assert [finding.line for finding in findings] == [1, 5]


def test_a_noqa_import_and_an_all_entry_both_count_as_used(tmp_path):
    """Three imports, one genuinely unused, and only that one reported."""
    source = tmp_path / "sample.py"
    source.write_text(
        'import json\n'
        'import os  # noqa: F401  registers a codec\n'
        'import sys\n\n'
        '__all__ = ["json"]\n',
        encoding="utf-8")
    findings = code_checks.check([str(source)], rules=["unused_imports"])
    assert [(finding.line, finding.detail) for finding in findings] == [
        (3, "sys is never used")]


def test_a_multi_line_decorator_does_not_fake_a_blank_line_violation(tmp_path):
    """The reason the blank-line rule reads the AST and not the line above.

    ``second`` sits directly under a decorator's closing bracket, which every
    textual form of this rule reports as missing blank lines. ``third`` is a
    real violation and must still be caught.
    """
    source = tmp_path / "sample.py"
    source.write_text(
        'import pytest\n\n\n'
        '@pytest.mark.parametrize(\n'
        '    "x", [1, 2]\n'
        ')\n'
        'def second(x):\n'
        '    return x\n'
        'def third():\n'
        '    return 0\n',
        encoding="utf-8")
    findings = code_checks.check([str(source)], rules=["code_style"])
    assert [finding.line for finding in findings] == [9]


def test_the_line_limit_is_the_argument_and_not_a_constant(tmp_path):
    """Same file, two limits, two answers.

    The architecture package is held to the repository limit, while a subtree
    written to a narrower convention can be checked at that convention
    without editing the rule.
    """
    source = tmp_path / "sample.py"
    source.write_text(f'X = "{"a" * 90}"\n', encoding="utf-8")
    assert not code_checks.check([str(source)], rules=["code_style"],
                                 limit=120)
    narrow = code_checks.check([str(source)], rules=["code_style"], limit=79)
    assert [finding.line for finding in narrow] == [1]


def test_reflection_fires_inside_the_arch_package_only(tmp_path):
    """Each construct is a finding under composable; the same file elsewhere is not.

    The registry is keyed by scope, so a registered name still fires when it
    moves to another function.
    """
    src = ("import inspect\n"
           "from types import MappingProxyType\n\n\n"
           "def f(x):\n"
           "    object.__setattr__(x, 'a', 1)\n"
           "    return getattr(x, 'a')\n\n\n"
           "class GeometrySpec:\n"
           "    def __post_init__(self):\n"
           "        return getattr(self, 'field')\n")
    inside = tmp_path / code_checks.REFLECTION_SCOPE / "geometry" / "spec.py"
    inside.parent.mkdir(parents=True)
    inside.write_text(src)
    outside = tmp_path / "tools" / "geometry.py"
    outside.parent.mkdir()
    outside.write_text(src)
    found = code_checks.reflection(str(inside), src)
    assert [(f.line, f.detail.split(";")[0]) for f in found] == [
        (1, "inspect in <module>"),
        (2, "MappingProxyType in <module>"),
        (6, "__setattr__ in f"),
        (7, "getattr in f"),
    ]
    assert code_checks.reflection(str(outside), src) == []


def test_every_registered_reflection_site_still_exists():
    """A stale entry would silently allow the next site at that scope."""
    root = REPO_ROOT / code_checks.REFLECTION_SCOPE
    live = set()
    for path in code_checks.expand([str(root)]):
        visitor = code_checks._ReflectionVisitor()
        visitor.visit(ast.parse(
            pathlib.Path(path).read_text(encoding="utf-8")))
        relative = pathlib.Path(path).relative_to(root).as_posix()
        live.update((relative, scope, name)
                    for _, scope, name in visitor.hits)
    assert set(code_checks.REFLECTION_ALLOWED) <= live, sorted(
        set(code_checks.REFLECTION_ALLOWED) - live)


FACTORY = REPO_ROOT / code_checks.MODEL_PACKAGE_SCOPE


def model_packages() -> list[pathlib.Path]:
    """Return every ``factory/<model>/`` package, the shared families excluded."""
    return sorted(path.parent for path in FACTORY.glob("*/__init__.py")
                  if path.parent.name != "families")


def test_a_model_class_holds_declarations_only():
    """C1: a helper, a method, a lambda and an unknown attribute all fire.

    The docstring, the whitelisted attributes and the named hook do not. The
    same source in a family package or in ``spec.py`` is out of scope.
    """
    src = ('"""Demo."""\n'
           'from x import Base, hook\n\n\n'
           'def helper():\n'
           '    return 1\n\n\n'
           'class Demo(Base):\n'
           '    """Doc."""\n'
           '    config_cls = object\n'
           '    batch_checks = (hook, lambda batch: None)\n'
           '    model_id = "x"\n\n'
           '    def forward(self):\n'
           '        return 0\n')
    scope = code_checks.MODEL_PACKAGE_SCOPE
    found = code_checks.model_attributes(f"/r/{scope}demo/modeling.py", src)
    assert [(f.line, f.detail.split(";")[0].split(" is ")[0]) for f in found] == [
        (5, "function helper"),
        (12, "lambda"),
        (13, "model_id"),
        (15, "method Demo.forward"),
    ]
    for path in (f"/r/{scope}families/modeling.py", f"/r/{scope}demo/spec.py",
                 f"/r/{scope}modeling.py", "/r/tools/demo/modeling.py"):
        assert code_checks.model_attributes(path, src) == [], path


def test_a_torch_module_in_a_model_package_is_a_finding():
    """C2: every spelling of a ``torch.nn`` base fires inside a model package.

    Family packages and ``factory/`` top-level files own the shared modules
    (``VideoStreamFamilyBase``, ``WorldModel``), so they are out of scope.
    """
    src = ('import torch\n'
           'from torch import nn\n'
           'from torch.nn import Module\n\n\n'
           'class A(nn.Module):\n'
           '    pass\n\n\n'
           'class B(torch.nn.ModuleDict):\n'
           '    pass\n\n\n'
           'class C(Module):\n'
           '    pass\n\n\n'
           'class D:\n'
           '    pass\n')
    scope = code_checks.MODEL_PACKAGE_SCOPE
    found = code_checks.model_modules(f"/r/{scope}demo/preprocess.py", src)
    assert [f.line for f in found] == [6, 10, 14]
    for path in (f"/r/{scope}families/video_stream.py",
                 f"/r/{scope}world_model.py", "/r/tools/demo/x.py"):
        assert code_checks.model_modules(path, src) == [], path


def test_every_model_attribute_is_declared_on_a_base():
    """C1 says a model attribute is declared on a base first, with a default.

    ``core_cls`` stays off the list, because a WAM never rebinds the core (C3).
    """
    declared = set(vars(ArchModelBase)) | set(vars(SplitCheckpointMixin))
    assert code_checks.MODEL_ATTRIBUTES <= declared, sorted(
        code_checks.MODEL_ATTRIBUTES - declared)
    assert "core_cls" not in code_checks.MODEL_ATTRIBUTES


def test_every_model_package_has_a_model_class_and_no_torch_module():
    """C1 and C2 checked on the imported packages, not only on their source.

    A package without a ``modeling.py`` class would pass C1 vacuously. A
    subclass of a composable block (``class X(WanVideoStream)``) passes the
    ``model_modules`` source rule, so every class a model package defines is
    tested with ``issubclass`` as well.
    """
    packages = model_packages()
    assert len(packages) >= 4, packages
    offenders = []
    for package in packages:
        modeling = package / "modeling.py"
        assert any(isinstance(node, ast.ClassDef) for node in ast.parse(
            modeling.read_text(encoding="utf-8")).body), modeling
        for path in sorted(package.glob("*.py")):
            name = ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
            module = importlib.import_module(name)
            # The model class is itself an nn.Module through ArchModelBase;
            # it is the one subclass C2 allows, and only in modeling.py.
            shell = ArchModelBase if path.name == "modeling.py" else ()
            offenders.extend(
                f"{name}.{value.__name__}" for value in vars(module).values()
                if isinstance(value, type) and value.__module__ == name
                and issubclass(value, nn.Module)
                and not issubclass(value, shell))
    assert not offenders, offenders


def test_an_unknown_rule_name_is_refused_rather_than_skipped():
    """Mistyping a rule must not silently check nothing."""
    with pytest.raises(KeyError, match="unknown rule"):
        code_checks.check(checked_paths(), rules=["style"])

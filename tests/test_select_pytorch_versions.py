# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO, StringIO
import json
from pathlib import Path
import runpy
import shlex
import sys

import pytest
import yaml
from packaging.requirements import Requirement

from tests.ci_test_utils import load_module

selector = load_module(
    "select_pytorch_versions",
    Path(__file__).resolve().parents[1] / ".github/scripts/select_pytorch_versions.py",
)
select_versions = selector.select_versions
build_python_torch_matrix = selector.build_python_torch_matrix


def test_latest_patch_in_each_of_two_newest_stable_series():
    candidates = [
        "2.9.12+cpu", "2.10.0+cpu", "2.10.10+cpu", "2.10.2", "2.10.10",
        "2.11.0rc1+cpu", "2.11.0.dev20261119+cpu", "2.11.0+cu130", "2.8.0",
    ]

    assert select_versions(candidates) == ["2.10.10", "2.9.12"]


def test_manual_versions_must_have_compatible_wheels():
    candidates = ["2.9.0+cpu", "2.10.0+cpu"]

    assert select_versions(candidates, "2.9.0, 2.10.0, 2.9.0") == ["2.9.0", "2.10.0"]
    with pytest.raises(ValueError, match="No compatible stable CPU wheel"):
        select_versions(candidates, "2.11.0")


def test_fails_when_fewer_than_two_stable_series_are_available():
    with pytest.raises(ValueError, match="Expected two stable PyTorch series"):
        select_versions(["2.10.0+cpu", "2.10.1+cpu", "2.11.0rc1+cpu"])


def test_matrix_respects_each_torch_releases_python_requirement():
    matrix = build_python_torch_matrix(
        ["2.15.0", "2.14.1"],
        ["3.10", "3.11", "3.12"],
        {"2.15.0": ">=3.11", "2.14.1": ">=3.10"},
    )

    assert matrix["include"] == [
        {"python-version": "3.11", "torch-version": "2.15.0"},
        {"python-version": "3.12", "torch-version": "2.15.0"},
        {"python-version": "3.10", "torch-version": "2.14.1"},
        {"python-version": "3.11", "torch-version": "2.14.1"},
        {"python-version": "3.12", "torch-version": "2.14.1"},
    ]


def test_matrix_fails_when_no_python_pair_is_supported():
    with pytest.raises(ValueError, match="No stable PyTorch release supports"):
        build_python_torch_matrix(
            ["2.15.0"],
            ["3.10"],
            {"2.15.0": ">=3.11"},
        )


def test_selection_job_installs_packaging_before_running_selector():
    workflow_path = (
        Path(__file__).resolve().parents[1] / ".github/workflows/pytorch-compatibility.yml"
    )
    steps = yaml.safe_load(workflow_path.read_text())["jobs"]["versions"]["steps"]
    installed = set()
    for step in steps:
        if step.get("id") == "select":
            break
        command = shlex.split(step.get("run", ""))
        if command[:4] == ["python", "-m", "pip", "install"]:
            installed.update(Requirement(value).name for value in command[4:])

    assert "packaging" in installed


def test_fetch_requires_python_reads_official_release_metadata(monkeypatch):
    requests = []

    def urlopen(url, *, timeout):
        requests.append(url)
        assert timeout > 0
        return BytesIO(json.dumps({"info": {"requires_python": ">=3.11"}}).encode())

    monkeypatch.setattr(selector, "urlopen", urlopen)

    assert selector.fetch_requires_python("2.15.0") == ">=3.11"
    assert requests == ["https://pypi.org/pypi/torch/2.15.0/json"]


def test_fetch_requires_python_rejects_missing_requirement(monkeypatch):
    monkeypatch.setattr(selector, "urlopen", lambda url, *, timeout: BytesIO(b'{"info": {}}'))

    with pytest.raises(ValueError):
        selector.fetch_requires_python("2.15.0")


def test_command_line_writes_matrix_from_input_and_environment(monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / ".github/scripts/select_pytorch_versions.py"
    output = tmp_path / "github-output"
    output.write_text("existing=value\n")
    monkeypatch.setattr(sys, "stdin", StringIO(json.dumps({"versions": ["2.15.0+cpu", "2.14.1+cpu"]})))
    monkeypatch.setenv("TORCH_VERSIONS", "2.15.0")
    monkeypatch.setenv("PYTHON_VERSIONS", " 3.10, 3.11 ")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    def urlopen(url, *, timeout):
        assert url == "https://pypi.org/pypi/torch/2.15.0/json"
        assert timeout > 0
        return BytesIO(b'{"info": {"requires_python": ">=3.11"}}')

    monkeypatch.setattr("urllib.request.urlopen", urlopen)

    runpy.run_path(str(script), run_name="__main__")

    lines = output.read_text().splitlines()
    assert lines[0] == "existing=value"
    assert json.loads(lines[1].removeprefix("matrix=")) == {
        "include": [{"python-version": "3.11", "torch-version": "2.15.0"}]
    }

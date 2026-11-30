#!/usr/bin/env python3
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Run pinned-asset validation with complete logs and real subprocess exits."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def checked(argv):
    return subprocess.check_output(argv, text=True).strip()


def snapshot(root):
    names = checked(["git", "-C", str(root), "ls-files", "-z"]).split("\0")
    names += checked([
        "git", "-C", str(root), "ls-files", "--others",
        "--exclude-standard", "-z",
    ]).split("\0")
    hashes = {}
    for name in names:
        path = root / name
        if name.startswith(("outputs/", "tests/")) or path.suffix not in {".py", ".yaml", ".sh"}:
            continue
        if path.is_file():
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "head": checked(["git", "-C", str(root), "rev-parse", "HEAD"]),
        "sources": hashes,
    }


def docker(container, root, env, command):
    argv = ["docker", "exec", "-w", str(root)]
    for name, value in sorted(env.items()):
        argv += ["-e", f"{name}={value}"]
    return argv + [container] + command


def launcher_command(launcher):
    """Capture the final exec after the launcher's normal asset checks."""
    return [
        "bash", "-c",
        """exec() { /usr/bin/python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"; }
launcher=$1
shift
source "$launcher"
""",
        "capture-launcher", launcher,
    ]


def normalize_metrics(rows):
    """Normalize master metric names without changing the raw evidence."""
    normalized = []
    for row in rows:
        row = dict(row)
        for canonical, alias in (("loss_action", "action_loss"), ("loss_video", "video_loss")):
            if canonical in row and alias in row and row[canonical] != row[alias]:
                raise ValueError(f"Conflicting metric aliases: {canonical}, {alias}")
            if canonical not in row and alias in row:
                row[canonical] = row[alias]
        normalized.append(row)
    return normalized


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--container", default="zhangqiu_pro6000")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--projection-init-checkpoint", type=Path, required=True)
    parser.add_argument("--projection-init-sha256", required=True)
    parser.add_argument("--megatron", type=Path, required=True)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--master-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--deterministic-mode", action="store_true")
    args = parser.parse_args()
    if bool(args.master_root) != bool(args.reference_root):
        raise ValueError("master-root and reference-root must be provided together")
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    if not output.is_relative_to(root / "outputs") or output.exists():
        raise ValueError("Choose a fresh output directory under DEV/outputs")
    ids = args.gpus.split(",")
    if len(set(ids)) != len(ids) or any(not x.isdigit() for x in ids):
        raise ValueError("GPU IDs must be distinct numeric IDs")
    if args.steps < 1:
        raise ValueError("steps must be positive")
    bundle = args.projection_init_checkpoint.resolve()
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    if digest != args.projection_init_sha256:
        raise ValueError("projection init hash mismatch")
    megatron = args.megatron.resolve()
    if checked(["git", "-C", str(megatron), "rev-parse", "HEAD"]) != (
        "64c279afb879229cff12fb293624e3691990403f"
    ) or checked(["git", "-C", str(megatron), "status", "--porcelain"]):
        raise ValueError("Fixed Megatron revision or cleanliness mismatch")
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": os.pathsep.join((str(root), str(megatron))),
        "LOONGFORGE_PATH": str(root),
        "LOONGFORGE_PYTHON_BIN": "/usr/bin/python3",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1", "PYTHONHASHSEED": "42",
        "TORCH_CUDA_ARCH_LIST": "7.5 8.0 8.6 9.0 10.0 12.0+PTX",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "VPP2_ASSETS_ROOT": str(args.assets_root.resolve()),
        "VPP2_PROJECTION_INIT_CHECKPOINT": str(bundle),
        "VPP2_PROJECTION_INIT_SHA256": digest,
        "OUTPUT_DIR": str(output / "train"),
        "GPUS_PER_NODE": str(len(ids)), "TRAIN_ITERS": str(args.steps),
        "MASTER_PORT": "29539",
    }
    extra_flags = ["--deterministic-mode"] if args.deterministic_mode else []
    if args.deterministic_mode:
        env["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    env["VPP2_EXPECT_DETERMINISTIC"] = str(int(args.deterministic_mode))
    env["DETERMINISTIC_MODE"] = str(int(args.deterministic_mode))
    launcher = str(root / "examples/embodied/vpp2/run_vpp2_sft_ddp_finetune.sh")
    command = json.loads(checked(docker(
        args.container, root, env, launcher_command(launcher),
    )))
    flags = command[command.index("--model-name"):]
    before = snapshot(root)
    output.mkdir(parents=True)
    report = {
        "command": command, "environment": env, "source_snapshot": before,
        "projection_init_sha256": digest, "training_exit_code": None,
    }
    # Meta validation is deliberately not described as resident loading proof.
    preflight = """
import dataclasses,json,os,sys,torch
from pathlib import Path
from loongforge.embodied.train.parser import parse_train_args
from loongforge.embodied.model.arch.factory.vpp2.modeling import Vpp2ArchModel
from loongforge.embodied.model.arch.factory.vpp2.transfer import VPP2_SPLIT_CHECKPOINT
from loongforge.embodied.model.arch.factory.vpp2.initialization import load_split_initializers
import megatron.core
sys.argv=['train.py']+sys.argv[1:]
t,m,d=parse_train_args()
assert t.deterministic_mode == bool(int(os.environ["VPP2_EXPECT_DETERMINISTIC"]))
if t.deterministic_mode:
    assert t.dataloader_seed_workers and not t.cudnn_benchmark
s=m.build_spec()
assert s.geometry.latent_grid==(5,28,56)
assert len(d.observation_delta_indices)==17
assert t.save_interval==0 and t.seed==42
with torch.device('meta'):
    core=Vpp2ArchModel.core_cls(s,engine=Vpp2ArchModel.build_engine(s),layout=s.build_layout())
r=load_split_initializers(core,VPP2_SPLIT_CHECKPOINT,m.video_checkpoint_path,
    m.action_dit_pretrained_path,
    projection_init_checkpoint=m.projection_init_checkpoint)
assert r.validation_only and r.random_tensors==6
assert not torch.cuda.is_initialized()
print('PREFLIGHT_JSON='+json.dumps({
    'training':dataclasses.asdict(t),'model':dataclasses.asdict(m),
    'data':dataclasses.asdict(d),'initializer':dataclasses.asdict(r),
    'megatron_import':megatron.core.__file__},default=str))
"""
    with (output / "preflight.log").open("w") as log:
        result = subprocess.run(docker(
            args.container, root, env, ["/usr/bin/python3", "-c", preflight, *flags],
        ), stdout=log, stderr=subprocess.STDOUT)
    report["preflight_exit_code"] = result.returncode
    (output / "report.json").write_text(json.dumps(report, indent=2))
    if result.returncode:
        print(f"CPU preflight failed: {output / 'preflight.log'}")
        return result.returncode
    if not args.run:
        print(f"CPU preflight passed; no GPU training requested: {output}")
        return 0
    usage = checked([
        "nvidia-smi", "--query-gpu=index,memory.used",
        "--format=csv,noheader,nounits",
    ])
    memory = dict(line.replace(" ", "").split(",") for line in usage.splitlines())
    if any(int(memory[x]) > 100 for x in ids):
        raise RuntimeError("Selected GPUs are occupied; no processes will be killed")
    if snapshot(root) != before:
        raise RuntimeError("Sources changed during preflight; rerun with a fresh output")
    env["CUDA_VISIBLE_DEVICES"] = args.gpus
    with (output / "training.log").open("w") as log:
        result = subprocess.run(docker(
            args.container, root, env, ["bash", launcher],
        ), stdout=log, stderr=subprocess.STDOUT)
    report["training_exit_code"] = result.returncode
    report["sources_unchanged"] = snapshot(root) == before
    metrics_path = output / "train" / "metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()] if (
        metrics_path.is_file()
    ) else []
    report["metric_rows"] = len(metrics)
    report["metrics_valid"] = (
        [row.get("step") for row in metrics] == list(range(1, args.steps + 1))
        and all(
            math.isfinite(row.get("loss_action", float("nan")))
            and math.isfinite(row.get("grad_norm", float("nan")))
            and row.get("loss_video") == 0
            and row.get("nan_iterations") == 0
            and row.get("skipped_iterations") == 0
            for row in metrics
        )
    )
    report["passed"] = (
        result.returncode == 0 and report["sources_unchanged"]
        and len(metrics) == args.steps and report["metrics_valid"]
        and not list((output / "train").rglob("*.pt"))
    )
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(f"Training exit={result.returncode}, metric_rows={len(metrics)}: {output}")
    if report["passed"] and args.master_root:
        master = args.master_root.resolve()
        reference = args.reference_root.resolve()
        if checked(["git", "-C", str(master), "rev-parse", "HEAD"]) != (
            "68162c3e9a7bcccc8a2cafd57e5b3ca8a8c274b4"
        ) or checked(["git", "-C", str(master), "status", "--porcelain"]):
            raise ValueError("Pinned master revision or cleanliness mismatch")
        master_before = snapshot(master)
        master_env = dict(
            env, LOONGFORGE_PATH=str(master), VPP2_CONFIG_SIDE="master",
            PYTHONPATH=os.pathsep.join((str(master), str(megatron))),
            OUTPUT_DIR=str(output / "master"), SAVE_INTERVAL="0",
            LOG_INTERVAL="1", VPP2_PREFLIGHT_BUNDLE_SHA256=digest,
        )
        # Only the external reference launcher still requires these legacy names.
        master_env["VPP2_PROJECTION_STATE_PATH"] = master_env.pop(
            "VPP2_PROJECTION_INIT_CHECKPOINT")
        master_env["VPP2_SHARED6_SHA256"] = master_env.pop("VPP2_PROJECTION_INIT_SHA256")
        master_launcher = str(
            reference / "examples/embodied/vpp2/run_vpp2_sft_ddp_finetune.sh"
        )
        master_command = json.loads(checked(docker(
            args.container, master, master_env,
            ["bash", master_launcher, "--print-command-json", *extra_flags],
        )))
        report["master_command"] = master_command
        report["master_source_snapshot"] = master_before
        report["master_environment"] = master_env
        master_parse = """
import dataclasses,json,os,sys,torch
from loongforge.embodied.train.parser import parse_train_args
sys.argv=['train.py']+sys.argv[1:]
t,m,d=parse_train_args()
assert t.deterministic_mode == bool(int(os.environ["VPP2_EXPECT_DETERMINISTIC"]))
if t.deterministic_mode:
    assert t.dataloader_seed_workers and not t.cudnn_benchmark
assert t.save_interval==0 and t.seed==42
assert not torch.cuda.is_initialized()
print(json.dumps({'training':dataclasses.asdict(t),'model':dataclasses.asdict(m),
    'data':dataclasses.asdict(d)},default=str))
"""
        parse_env = dict(master_env, CUDA_VISIBLE_DEVICES="")
        with (output / "master_preflight.log").open("w") as log:
            pre = subprocess.run(docker(
                args.container, master, parse_env,
                ["/usr/bin/python3", "-c", master_parse,
                 *master_command[master_command.index("--model-name"):]],
            ), stdout=log, stderr=subprocess.STDOUT)
        report["master_preflight_exit_code"] = pre.returncode
        if pre.returncode:
            (output / "report.json").write_text(json.dumps(report, indent=2))
            return pre.returncode
        with (output / "master.log").open("w") as log:
            baseline = subprocess.run(docker(
                args.container, master, master_env,
                ["bash", master_launcher, "--run", *extra_flags],
            ), stdout=log, stderr=subprocess.STDOUT)
        report["master_exit_code"] = baseline.returncode
        master_metrics_path = output / "master" / "metrics.jsonl"
        baseline_metrics = normalize_metrics([
            json.loads(line) for line in master_metrics_path.read_text().splitlines()
        ]) if master_metrics_path.is_file() else []
        report["master_metric_rows"] = len(baseline_metrics)
        report["master_sources_unchanged"] = snapshot(master) == master_before
        complete = (
            baseline.returncode == 0 and len(baseline_metrics) == args.steps
            and report["master_sources_unchanged"]
            and [r.get("step") for r in baseline_metrics] == list(range(1, args.steps + 1))
            and all(
                math.isfinite(r.get("loss_action", float("nan")))
                and math.isfinite(r.get("grad_norm", float("nan")))
                and r.get("loss_video") == 0
                and r.get("nan_iterations") == 0 and r.get("skipped_iterations") == 0
                for r in baseline_metrics
            )
            and not list((output / "master").rglob("*.pt"))
        )
        report["comparison_training_complete"] = complete
        if complete:
            absolute = [
                abs(dev["loss_action"] - base["loss_action"])
                for dev, base in zip(metrics, baseline_metrics)
            ]
            relative = [
                error / max(abs(base["loss_action"]), 1e-12)
                for error, base in zip(absolute, baseline_metrics)
            ]
            report["loss_comparison"] = {
                "mean_absolute_error": sum(absolute) / args.steps,
                "max_absolute_error": max(absolute),
                "mean_relative_error": sum(relative) / args.steps,
                "max_relative_error": max(relative),
                "loss_parity_accepted": None,
            }
        (output / "report.json").write_text(json.dumps(report, indent=2))
        print(f"Master exit={baseline.returncode}, metric_rows={len(baseline_metrics)}")
        return 0 if complete else (baseline.returncode or 1)
    return result.returncode if result.returncode else (0 if report["passed"] else 1)


if __name__ == "__main__":
    sys.exit(main())

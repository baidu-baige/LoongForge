# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Publish the same enhanced result preview for every robot morphology."""

import argparse
import json
from pathlib import Path
import shutil


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Enhanced gripper result videos and contact sheets")
    parser.add_argument("--ik_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--episodes", nargs="*")
    return parser


def run(args):
    source = Path(args.ik_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for video in sorted(source.glob("*_robot_on_bg.mp4")):
        episode = video.name[: -len("_robot_on_bg.mp4")]
        if args.episodes and episode not in args.episodes:
            continue
        destination = output / (episode + "_demo.mp4")
        shutil.copy2(video, destination)
        sheet = source / "_render" / episode / "contact_sheet.jpg"
        if sheet.is_file():
            shutil.copy2(sheet, output / (episode + "_contact_sheet.jpg"))
        label = source / (episode + "_gripper_quality.json")
        quality = json.loads(label.read_text()) if label.is_file() else {}
        rows.append(
            dict(
                episode=episode,
                video=str(destination),
                quality_passed=quality.get("quality_passed"),
                visual_review_pending=quality.get("visual_review_pending", True),
            )
        )
    if not rows:
        raise ValueError("No complete enhanced result previews found")
    (output / "summary.json").write_text(json.dumps(rows, indent=2))
    return rows

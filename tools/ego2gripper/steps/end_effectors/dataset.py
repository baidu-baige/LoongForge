# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Export completed gripper episodes with quality labels, including failed reviews."""

import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from steps import lerobot_writer


def build_arg_parser():
    return lerobot_writer.build_arg_parser()


def run(args):
    return write_dataset(args)


def stage_episode(result, output, episode, expected_frames, metadata):
    result, output = Path(result), Path(output)
    status = json.loads((result / "status.json").read_text())
    report = json.loads((result / "independent_validation.json").read_text())
    if not status.get("complete") or not status.get("generated"):
        raise ValueError(f"Cannot export an incomplete result: {result}")
    for name in ("scene.xml", "trajectory.npz", "robot_on_bg.mp4"):
        if hashlib.sha256((result / name).read_bytes()).hexdigest() != report["sha256"][name]:
            raise ValueError(f"Output changed after validation: {result / name}")
    if report["decoded_video_frames"] != expected_frames or report["frames"] != expected_frames:
        raise ValueError(f"Video frame count mismatch: {episode}")
    trajectory = np.load(result / "trajectory.npz")
    motors = np.load(result / "motor_actions.npz")
    quality = np.load(result / "ik_quality.npz")
    state = motors["motor_state"].astype(np.float32)
    if state.shape != (expected_frames, len(motors["motor_names"])) or not np.isfinite(state).all():
        raise ValueError(f"Invalid motor state: {episode}")
    if (
        trajectory["qpos"].shape != (expected_frames, len(trajectory["state_names"]))
        or not np.isfinite(trajectory["qpos"]).all()
    ):
        raise ValueError(f"Invalid physical trajectory: {episode}")
    np.testing.assert_allclose(
        motors["physical_from_motor_offset"] + state.astype(float) @ motors["physical_from_motor_matrix"].T,
        trajectory["qpos"],
        atol=2e-7,
        rtol=0,
    )
    for key in ("ik_ok", "ik_err_pos", "ik_err_rot"):
        if quality[key].shape != (expected_frames, 2):
            raise ValueError(f"Quality length mismatch: {episode}/{key}")
    failed_checks = [key for key, value in report["checks"].items() if not value]
    label = dict(
        episode=episode,
        quality_passed=bool(report["passed"]),
        review_profile=report.get("review_profile", "balanced"),
        failed_checks=failed_checks,
        visual_review_pending=bool(report.get("visual_review_pending", True)),
        included_despite_quality_failure=not report["passed"],
        export_policy="all_completed",
        input_integrity_verified=True,
        frames=expected_frames,
    )
    fields = dict(metadata)
    for key in ("timestamp", "timestamps_ns", "source_frame_indices", "obs_head_pose", "camera_K"):
        if key in trajectory:
            fields[key] = trajectory[key]
    fields.update(
        qpos=trajectory["qpos"],
        state=state,
        state_names=motors["motor_names"],
        robot_type=np.asarray(report["robot_type"]),
        optimization_backend=np.asarray("unified_enhanced"),
        **{
            key: motors[key]
            for key in ("physical_state_names", "physical_from_motor_matrix", "physical_from_motor_offset")
        },
        **{key: quality[key] for key in ("ik_ok", "ik_err_pos", "ik_err_rot")},
        quality_passed=np.asarray(label["quality_passed"]),
        quality_failed_checks_json=np.asarray(json.dumps(failed_checks)),
    )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / (episode + "_ik.npz"), **fields)
    shutil.copy2(result / "robot_on_bg.mp4", output / (episode + "_robot_on_bg.mp4"))
    (output / (episode + "_gripper_quality.json")).write_text(json.dumps(label, indent=2))
    return label


def write_dataset(args):
    """Keep the original writer and append the gripper quality evidence to its output."""
    episodes = args.episodes or lerobot_writer.discover_episodes(args.ik_dir, args.state_dir)
    labels = []
    for episode in episodes:
        path = Path(args.ik_dir) / (episode + "_gripper_quality.json")
        label = json.loads(path.read_text())
        if label["episode"] != episode:
            raise ValueError(f"Quality label episode mismatch: {path}")
        labels.append(label)
    lerobot_writer.run(args)
    dataset = Path(args.output_dir)
    episode_file = dataset / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(episode_file)
    if table.num_rows != len(labels):
        raise ValueError("Exported episode count differs from quality labels")
    for index, row in enumerate(table.select(["episode_index", "length"]).to_pylist()):
        if row["episode_index"] != index or row["length"] != labels[index]["frames"]:
            raise ValueError("Exported episode ordering or length differs from quality evidence")
    columns = {
        "quality/passed": pa.array([x["quality_passed"] for x in labels], type=pa.bool_()),
        "quality/failed_checks": pa.array([x["failed_checks"] for x in labels], type=pa.list_(pa.string())),
        "quality/review_profile": pa.array([x["review_profile"] for x in labels], type=pa.string()),
        "quality/visual_review_pending": pa.array([x["visual_review_pending"] for x in labels], type=pa.bool_()),
    }
    for name, values in columns.items():
        if name in table.column_names:
            table = table.set_column(table.column_names.index(name), name, values)
        else:
            table = table.append_column(name, values)
    pq.write_table(table, episode_file)
    evidence = dataset / "meta/gripper_quality"
    evidence.mkdir(parents=True, exist_ok=True)
    for index, (episode, label) in enumerate(zip(episodes, labels)):
        label = dict(label, episode_index=index)
        (evidence / f"episode_{index:06d}.json").write_text(json.dumps(label, indent=2))
        source = Path(args.ik_dir) / "_render" / episode
        if source.is_dir():
            dest = evidence / f"episode_{index:06d}"
            dest.mkdir(exist_ok=True)
            for name in ("independent_validation.json", "projection_verification.json"):
                if (source / name).exists():
                    shutil.copy2(source / name, dest / name)
    summary = dict(
        export_policy="all_completed",
        episodes=len(labels),
        quality_passed=sum(x["quality_passed"] for x in labels),
        quality_failed=sum(not x["quality_passed"] for x in labels),
        failed_quality_does_not_block_export=True,
        quality_reports_preserved=True,
    )
    (dataset / "meta/gripper_export_summary.json").write_text(json.dumps(summary, indent=2))
    print("GRIPPER_DATASET_COMPLETE", json.dumps(summary), flush=True)
    return summary

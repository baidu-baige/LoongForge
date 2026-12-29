# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run the same frozen Orientation background/camera for a registered hand."""

import argparse
import json
import os
import time
import traceback
from pathlib import Path
from .registry import NAMES


def recover_finished_video(output, hand, case):
    """Finalize a fully rendered result after an interrupted metadata write."""
    import cv2
    import mujoco
    import numpy as np

    if not all(
        (output / f).exists()
        for f in [
            "scene.xml",
            "finger_trajectory_pre_render.npz",
            "robot_on_bg.mp4",
            "task_tcp_mapping_result.json",
            "projection_verification.json",
        ]
    ):
        return None
    ref = np.load(Path("/orientation/references") / case / "hand_reference.npz")
    q = np.load(output / "finger_trajectory_pre_render.npz")["qpos"]
    cap = cv2.VideoCapture(str(output / "robot_on_bg.mp4"))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    if count != len(q):
        return None
    m = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    times = (ref["timestamps_ns"] - ref["timestamps_ns"][0]).astype(float) / 1e9
    np.savez_compressed(
        output / "trajectory.npz",
        qpos=q,
        state=q.astype(np.float32),
        state_names=np.asarray([m.joint(j).name for j in range(m.njnt)]),
        timestamp=times,
        timestamps_ns=ref["timestamps_ns"],
        source_frame_indices=ref["source_frame_indices"],
        camera_K=ref["intrinsics"],
        obs_head_pose=ref["obs_head_pose"],
        robot_type="panda_" + hand + "_source_video",
    )
    from .validate_result import validate

    validation = validate(output, hand, case)
    if not validation["passed"]:
        raise RuntimeError("Recovered complete video failed independent validation")
    report = dict(
        frames=len(q),
        rigid_arm_mapping=json.loads((output / "task_tcp_mapping_result.json").read_text()),
        source_pipeline="Orientation17",
        hand=hand,
        result_video_only=True,
        metadata_recovered_after_render=True,
        replacement_flow_passed=True,
        independent_validation=validation,
        contact_quality_passed=False,
        coupled_physics_validated=False,
        training_validated=False,
    )
    (output / "replacement_report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", choices=NAMES, required=True)
    ap.add_argument("--case", default="case_01")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    os.environ["EGO2ROBOT_END_EFFECTOR"] = args.hand
    output = Path(args.output)
    output.mkdir(exist_ok=True, parents=True)
    status = dict(hand=args.hand, case=args.case, started=time.time(), complete=False)

    def stage(name):
        status.update(stage=name, updated=time.time())
        (output / "status.json").write_text(json.dumps(status, indent=2))
        print("STAGE", name, flush=True)

    try:
        from .provenance import capture

        capture(
            output, args.hand, dict(case=args.case, output=str(output), source_camera_and_clock="frozen Orientation17")
        )
        origin = json.loads(Path("/app/PIPELINE_ORIGIN.json").read_text())
        assert origin["pipeline"] == "Orientation17"
        for name, digest in origin["source_code_sha256"].items():
            if name not in origin["changed_existing_files"]:
                assert __import__("hashlib").sha256((Path("/app") / name).read_bytes()).hexdigest() == digest, name
        assert not Path("/workspace/ego2robot_blog").exists()
        from .hand_swap import swap_grippers

        report = recover_finished_video(output, args.hand, args.case)
        if report is None:
            report = swap_grippers(
                Path("/orientation/cache") / args.case / "output",
                Path("/orientation/references") / args.case,
                output,
                stage,
                make_comparison=False,
            )
        from .validate_result import validate

        validation = validate(output, args.hand, args.case)
        if not validation["passed"]:
            raise RuntimeError("Independent exported-result validation rejected the generated video")
        status.update(
            complete=True,
            stage="result_video_generated",
            pipeline="Orientation17",
            hand=args.hand,
            frames=report["frames"],
        )
    except Exception as exc:
        status.update(stage="failed", error=str(exc))
        traceback.print_exc()
        raise
    finally:
        (output / "status.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

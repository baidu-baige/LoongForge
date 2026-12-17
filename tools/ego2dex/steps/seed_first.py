# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Single-episode registered-hand path. A seed is never certified as Panda IK."""

import json
import os
import traceback


def eligible(args, root, depth):
    from steps.loader import discover_episodes
    from steps.hands.registry import NAMES

    if not (
        getattr(args, "seed_first", False)
        and args.robot_type == "panda"
        and args.end_effector in NAMES + ("sharpa",)
        and args.joint_pose
        and args.motion_continuity
        and not depth
        and args.hand_depth_mode == "alpha"
        and getattr(args, "shared_cache", "off") == "off"
        and not os.environ.get("EGO2ROBOT_ABILITY_SCHEME")
        and not any(root.iterdir())
    ):
        return False
    episodes = args.episodes or discover_episodes(args.input_dir)
    return len(episodes) == 1


def run_hand(args, root, panda_stage, shared, solve):
    hand = args.end_effector
    hand_dir = "06_retarget_" + hand
    stage_name = hand_dir
    folder = root / "06_retarget"

    from steps.rejected_trial import receipt_scope

    def execute(*, write_receipt=False):
        with shared.stage(stage_name), receipt_scope(write_receipt):
            return solve(args, root, folder)

    if not getattr(panda_stage[2], "defer_recovery", False):
        return execute()
    rows = json.loads((folder / "summary.json").read_text())
    if len(rows) != 1 or rows[0].get("status") != "recovery_deferred":
        return execute()
    ep = rows[0]["episode"]
    decision = dict(episode=ep, panda="recovery_deferred")
    record = root / "seed_first.json"
    try:
        output = execute(write_receipt=getattr(args, "reuse_rejected_hand", False))
        render = output / "_render" / ep
        active = json.loads((render / "independent_validation.json").read_text())
        original = json.loads((render / "original_reference_validation.json").read_text())
        decision.update(
            active=active["passed"],
            original=original["passed"],
            failed=[k for k, v in active["checks"].items() if not v],
        )
        if (
            active["passed"]
            and not decision["failed"]
            and active["checks"]["base_sides"]
            and active["checks"]["native_arm_contacts_zero"]
            and active["frames"] == active["decoded_video_frames"] > 0
            and (output / (ep + "_ik.npz")).is_file()
        ):
            decision["selection"] = "validated_hand"
            record.write_text(json.dumps(decision, indent=2))
            print("SEED_FIRST", decision, flush=True)
            return output
    except Exception:
        decision["trial_error"] = traceback.format_exc()
    from steps.front_barrier import wait_for_front

    wait_for_front()
    decision["selection"] = "full_search_fallback"
    record.write_text(json.dumps(decision, indent=2))
    print("SEED_FIRST", decision, flush=True)
    from steps import rejected_trial as retry

    receipt = None
    if (
        getattr(args, "reuse_rejected_hand", False)
        and decision.get("active") is False
        and "trial_error" not in decision
        and os.getenv("EGO2ROBOT_PARALLEL_INITIALIZATIONS", "0") == "0"
    ):
        try:
            receipt = retry.snapshot(root, ep, hand, output)
        except Exception as exc:
            decision["reuse_miss"] = repr(exc)
    archive = root / "seed_first_trial"
    archive.mkdir()
    for path in (folder, root / hand_dir):
        if path.exists():
            path.rename(archive / path.name)
    # Do not let a speculative solution, rejection or target symlink seed the retry.
    panda_stage[2].defer_recovery = False
    stages = shared.metrics["stages"]
    stages["hand_trial"] = stages.pop(stage_name)
    with shared.stage("panda_full_retry"):
        panda_stage[1].run(panda_stage[2])
    if not getattr(args, "reuse_rejected_hand", False):
        return execute()
    with shared.stage(stage_name), retry.retry_scope(root, ep, hand, receipt, decision), receipt_scope(bool(receipt)):
        try:
            result = solve(args, root, folder)
            decision["retry_hand"] = "recomputed"
        except retry.VerifiedRejection:
            retry.restore(root, hand, receipt)
            result = root / hand_dir
            decision.update(retry_hand="revalidated_rejection", fingerprint=receipt["fingerprint"])
    record.write_text(json.dumps(decision, indent=2))
    print("HAND_RETRY", decision, flush=True)
    return result

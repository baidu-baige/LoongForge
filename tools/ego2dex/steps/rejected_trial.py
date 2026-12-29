# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Reuse a completed, independently rejected hand solve within one job."""

import json
import shutil
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


def hand_stage(hand):
    return "06_retarget_" + hand


_probe = ContextVar("same_job_rejection", default=None)
_receipt_enabled = ContextVar("hand_rejection_receipt", default=False)


@contextmanager
def receipt_scope(enabled):
    token = _receipt_enabled.set(enabled)
    try:
        yield
    finally:
        _receipt_enabled.reset(token)


def receipt_requested():
    return _receipt_enabled.get()


class VerifiedRejection(Exception):
    """Unwind the second setup before numerical optimization or rendering."""


def read(path):
    return json.loads(path.read_text())


def require(value, reason):
    if not value:
        raise ValueError(reason)


def snapshot(root, ep, hand_name, hand):
    from steps.hands.ability_scheme import file_hash, matches_hand_solution, HAND_RECEIPT

    render = hand / "_render" / ep
    active = read(render / "independent_validation.json")
    raw = read(render / "original_reference_validation.json")
    require(active == read(render / "stable_reference_validation.json"), "validation mismatch")
    for report in (active, raw):
        require(
            report["hand"] == hand_name
            and report["case"] == ep
            and report["frames"] == report["decoded_video_frames"] > 0,
            "incomplete trial",
        )
    require(
        active["passed"] is False
        and (
            hand_name == "sharpa"
            or (
                active["checks"]["task_mapping"] is False
                and not read(render / "task_tcp_mapping_result.json")["passed"]
            )
        ),
        "not a completed rejection",
    )
    require(
        not (render / "palm_seed_audit.json").exists()
        or "candidate_error" not in read(render / "palm_seed_audit.json"),
        "palm recovery error",
    )
    for name in ("v28", "v29"):
        recovery = read(render / (name + "_recovery.json"))
        require(
            "error" not in recovery
            and (
                recovery.get("reason") in ("disabled", "not_needed", "candidate_rejected_baseline_retained")
                or hand_name == "sharpa"
                and recovery.get("status") == "disabled"
            ),
            "incomplete recovery",
        )
    identity = read(render / HAND_RECEIPT)["fingerprint"]
    require(identity and matches_hand_solution(render, identity, hand=hand_name), "invalid hand-solve receipt")
    required = [
        "scene.xml",
        "trajectory.npz",
        "motor_actions.npz",
        "ik_quality.npz",
        "robot_masks.npz",
        "projection_verification.json",
        "robot_on_bg.mp4",
        "replacement_report.json",
        "fixed_mounts.json",
        "hand_solution_receipt.json",
        "_target_reference/source_rotation_revision.json",
    ]
    for path in [
        *(render / f for f in required),
        hand / (ep + "_ik.npz"),
        hand / (ep + "_robot_on_bg.mp4"),
        hand / "_references" / ep / "hand_reference.npz",
    ]:
        require(not path.is_symlink() and path.is_file() and path.stat().st_size, "missing " + str(path))
    files = {str(p.relative_to(hand)): file_hash(p) for p in sorted(hand.rglob("*")) if p.is_file()}
    front = {
        name: file_hash(root / name / ep / f)
        for name, f in [("03_mask", "hand_arm_masks.npz"), ("04_inpaint", "bg.mp4")]
    }
    return dict(fingerprint=identity, files=files, front=front)


def identical_panda(root, ep):
    first = root / "seed_first_trial/06_retarget"
    final = root / "06_retarget"
    error = (
        ep + ": joint-pose recovery exhausted all candidates without "
        "a valid continuous trajectory; see joint_pose report"
    )
    require(
        read(final / "summary.json") == [dict(episode=ep, output=None, error=error)], "Panda did not exhaust normally"
    )
    seed = ep + "_joint_pose_seed.npz"
    for folder in (first, final):
        require(
            not list(folder.glob("*_ik.npz")) and list(folder.glob("*_joint_pose_seed.npz")) == [folder / seed],
            "different IK or episode",
        )
    a, b = [read(folder / (ep + "_joint_pose.json")) for folder in (first, final)]
    require(
        a.get("recovery_deferred") is True
        and b["search_exhausted"] is True
        and b["after"] is None
        and a["before"] == b["before"]
        and (first / seed).read_bytes() == (final / seed).read_bytes(),
        "changed Panda inputs",
    )


@contextmanager
def retry_scope(root, ep, hand_name, receipt, decision):
    candidate = None
    if receipt:
        try:
            identical_panda(root, ep)
            candidate = (root, ep, hand_name, receipt, decision)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            decision["reuse_miss"] = str(exc)
    token = _probe.set(candidate)
    try:
        yield
    finally:
        _probe.reset(token)


def check_retry(hand_name, key, render, reference, seed):
    """Compare the newly reconstructed model, poses, camera, reference and settings."""
    candidate = _probe.get()
    if candidate is None:
        return
    root, ep, expected_hand, receipt, decision = candidate
    hand_dir = hand_stage(hand_name)
    old = root / "seed_first_trial" / hand_dir
    try:
        require(hand_name == expected_hand, "hand type changed")
        require(key == receipt["fingerprint"] and render == root / hand_dir / "_render" / ep, "solver identity changed")
        require(snapshot(root, ep, hand_name, old) == receipt, "artifact or foreground/background changed")
        previous = old / "_render" / ep
        require(
            (previous / "fixed_mounts.json").read_bytes() == (render / "fixed_mounts.json").read_bytes(),
            "mounts changed",
        )
        revalidate(previous, ep, Path(reference).parent, root / "06_retarget" / (ep + "_joint_pose_seed.npz"), seed)
    except Exception as exc:
        # Any ambiguity falls through to the original second solve.
        decision["reuse_miss"] = repr(exc)
        print("HAND_REUSE_MISS", repr(exc), flush=True)
        return
    raise VerifiedRejection()


def revalidate(previous, ep, reference, raw_seed, active_seed):
    hand_name = read(previous / "independent_validation.json")["hand"]
    if hand_name == "sharpa":
        from steps.sharpa.validate_result import precompute, validate
    else:
        from steps.hands.validate_result import validate, precompute

    # validate writes IK and motor data. Keep both the trial and retry clean.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in (
            "scene.xml",
            "trajectory.npz",
            "projection_verification.json",
            "task_tcp_mapping_result.json",
            "robot_on_bg.mp4",
        ):
            shutil.copyfile(previous / name, folder / name)
        if hand_name == "sharpa":
            shutil.copyfile(previous / "task_tcp_goals.npz", folder / "task_tcp_goals.npz")
            pc = precompute(folder, reference)
        else:
            pc = precompute(folder, hand_name, ep, reference_dir=reference)
        for name, seed in [
            ("original_reference_validation.json", raw_seed),
            ("independent_validation.json", active_seed),
        ]:
            old = read(previous / name)
            kwargs = (
                dict(
                    require_goal_match=name == "independent_validation.json",
                    write_artifacts=name == "independent_validation.json",
                    _precomputed=pc,
                )
                if hand_name == "sharpa"
                else dict(_precomputed=pc)
            )
            new = validate(folder, hand_name, ep, reference_dir=reference, seed_source=seed, **kwargs)
            require(all(old[k] == v for k, v in new.items() if k != "seed_source"), "revalidation mismatch: " + name)
        for name in ("motor_actions.npz", "ik_quality.npz"):
            require((previous / name).read_bytes() == (folder / name).read_bytes(), name + " changed")


def restore(root, hand_name, receipt):
    # The new Panda report stays live. The archived trial stays intact.
    archive = root / "seed_first_trial"
    hand_dir = hand_stage(hand_name)
    staged = archive / "verified_hand"
    shutil.copytree(archive / hand_dir, staged, symlinks=True)
    if hand_name == "sharpa":
        from .sharpa.runner import _refresh_artifacts

        report_path = next((staged / "_render").glob("*/run_provenance.json"))
        provenance = read(report_path)

        def archived_panda(path):
            location = Path(path)
            if location.is_relative_to(root / "06_retarget"):
                return str(archive / location.relative_to(root))
            return path

        provenance["original_input_sha256"] = {
            archived_panda(path): value for path, value in provenance["original_input_sha256"].items()
        }
        provenance["reused_trial_panda"] = str(archive / "06_retarget")
        report_path.write_text(json.dumps(provenance, indent=2))
        _refresh_artifacts(report_path.parent)
    (root / hand_dir).rename(archive / "retry_setup")
    staged.rename(root / hand_dir)
    (archive / "reuse_receipt.json").write_text(json.dumps(receipt, indent=2))


def write_acceptance_summary(root, hand, episodes):
    """Summarize quality checks for the episodes in the standard dataset."""
    reports = []
    hand_name = hand.name.removeprefix("06_retarget_")
    for ep in episodes:
        path = hand / "_render" / ep / "independent_validation.json"
        active = read(path)
        original = read(path.with_name("original_reference_validation.json"))
        require(active["hand"] == hand_name and active["case"] == ep, "hand or episode mismatch")
        require(
            active == read(path.with_name("stable_reference_validation.json"))
            and active["frames"] == active["decoded_video_frames"] > 0
            and active["checks"]
            and active["passed"] == all(active["checks"].values()),
            "inconsistent validation",
        )
        status = "rejected" if not active["passed"] else ("accepted" if original["passed"] else "review")
        report = dict(
            episode=ep,
            status=status,
            active=active["passed"],
            original=original["passed"],
            failed=[key for key, passed in active["checks"].items() if not passed],
            failed_raw=[key for key, passed in original["checks"].items() if not passed],
            export_dir="07_lerobot",
            validation=str(path.relative_to(root)),
        )
        reports.append(report)
        print("HAND_ACCEPTANCE", report, flush=True)
    summary = reports[0] if len(reports) == 1 else dict(episodes=reports, export_dir="07_lerobot")
    temporary = root / "acceptance.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(root / "acceptance.json")

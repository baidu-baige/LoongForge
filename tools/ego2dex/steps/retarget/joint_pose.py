# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Bounded joint base/parallel-jaw symmetry search, validated over full tracks.

The 180-degree alternative is fixed for each arm over the entire episode.
Only the Panda's symmetric finger geometry is currently supported.
"""

from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import replace
from itertools import islice, product
from functools import partial
import multiprocessing
from multiprocessing.util import register_after_fork
import os
import signal
from os import environ, getpid
from time import perf_counter
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .continuity import ContinuousProblem, ContinuityConfig, reconstruct_continuous_trajectory
from .posture import refine_posture, refine_recovery_stages
from .rendering import build_dual_model, mat_to_quat
from .targets import _quat_to_mat

from .candidate_map import bounded_candidates, ordered_candidates, _worker_count, _init_worker, _evaluate


class _InitialReady(Exception):
    """Unwind the current speculative pool before returning the primary result."""


@contextmanager
def _speculative_candidates(evaluate, tasks, check):
    # Keep the normal ordered, bounded window, but wake up for the primary
    # result even if the next candidate is still solving. Fork inherits models.
    workers = _worker_count(tasks, "EGO2ROBOT_CANDIDATE_WORKERS")
    if not workers:
        yield iter(())
        return
    with multiprocessing.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(evaluate,)) as pool:
        remaining = iter(tasks)
        # Pool replaces a crashed worker but leaves its outstanding result pending.
        initial_workers = tuple(pool._pool)
        pending = deque(pool.apply_async(_evaluate, (task,)) for task in islice(remaining, workers))

        def results():
            while pending:
                item = pending.popleft()
                while not item.ready():
                    check()
                    if any(worker.exitcode is not None for worker in initial_workers):
                        raise RuntimeError("speculative candidate worker exited before returning its result")
                    item.wait(0.05)
                check()
                yield item.get()
                for task in islice(remaining, 1):
                    pending.append(pool.apply_async(_evaluate, (task,)))

        yield results()


def _overlap_repair(repair, search):
    """Run primary repair in one fork. The caller owns all alternate pools."""
    ctx = multiprocessing.get_context("fork")
    reader, writer = ctx.Pipe(duplex=False)

    def run():
        reader.close()
        # Only this process may keep the result pipe open. A hard exit must
        # wake the caller even when a frame worker is still computing.
        register_after_fork(writer, type(writer).close)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        os.setpgid(0, 0)
        try:
            writer.send((True, repair()))
        except BaseException as exc:
            writer.send((False, exc))
        finally:
            writer.close()

    child = ctx.Process(target=run)
    outcome = None
    messages = []

    def receive():
        nonlocal outcome
        if outcome is None:
            try:
                outcome = reader.recv()
            except EOFError as exc:
                child.join()
                raise RuntimeError(f"initial repair exited without a result (exitcode={child.exitcode})") from exc
        ok, value = outcome
        if not ok:
            raise value
        return value

    def check():
        if outcome is None and reader.poll():
            if receive()[0] is not None:
                raise _InitialReady
            for message in messages:
                print(message, flush=True)
            messages.clear()

    def emit(message):
        check()
        if outcome is None:
            messages.append(message)
        else:
            print(message, flush=True)

    def candidates(evaluate, tasks):
        check()
        if outcome is not None:
            return bounded_candidates(evaluate, tasks)
        return _speculative_candidates(evaluate, tasks, check)

    alternate = None
    try:
        child.start()
        writer.close()  # later candidate forks must not inherit the write end
        try:
            alternate = search(candidates, emit)
        except _InitialReady:
            pass
        except Exception:
            # A speculative failure is observable only if serial execution
            # would have needed the alternate branch.
            if receive()[0] is None:
                raise
        primary = receive()
        if primary[0] is None:
            for message in messages:
                print(message, flush=True)
        return primary, alternate
    finally:
        writer.close()
        if child.pid is not None:
            if outcome is None:
                # Let Python unwind the solver context and reap frame workers.
                # A hard exit/native stall still needs group-wide cleanup.
                if child.is_alive():
                    with suppress(ProcessLookupError):
                        if os.getpgid(child.pid) == child.pid:
                            os.kill(child.pid, signal.SIGINT)
                        else:
                            child.terminate()  # still starting, before any nested fork
                    child.join(1.0)
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                if child.is_alive():  # interrupted before setpgid
                    child.kill()
            child.join()
        reader.close()
        child.close()


def _joint_pose_screen_worker(task, *, context):
    candidate_id, offset, yaw, flips, noise = task
    (
        model,
        initial,
        qadr,
        refs,
        p,
        R,
        masks,
        fps,
        spec,
        base_positions,
        base_quaternions,
        cfg,
        frames,
        direction,
        fovy,
    ) = context
    positions = np.array(base_positions) + offset * np.array([-direction, direction])
    quats = []
    for side, quat in enumerate(base_quaternions):
        turn = Rotation.from_rotvec([0, 0, np.deg2rad(yaw) * (1 if side == 0 else -1)]).as_matrix()
        quats.append(mat_to_quat(_quat_to_mat(quat) @ turn))
    trial = build_dual_model(positions[0], quats[0], positions[1], quats[1], fovy, spec)
    trial.geom_margin[:] = np.maximum(trial.geom_margin, cfg.clearance)
    tp, tR = symmetric_targets(p, R, spec, flips)
    problem = ContinuousProblem(
        trial, qadr, refs, tp, tR, masks, fps, replace(cfg, orientation_weight=1.0, max_nfev=45)
    )
    seeds = np.asarray(initial).copy()
    losses = []
    failed = 0
    for frame_index, frame in enumerate(frames):
        problem.frame(frame, initial[frame])
        options = []
        for seed_index in range(2):
            seed = initial[frame, qadr].copy()
            if seed_index:
                seed = np.clip(seed + noise[frame_index], problem.lower, problem.upper)
            q = problem.solve(seed, bounded=False)
            residual, _ = problem.evaluate(q)
            errors = [
                np.linalg.norm(residual[s * 6 : s * 6 + 3]) / cfg.position_weight for s in range(2) if masks[frame, s]
            ]
            loss = float(np.sum(residual[:12] ** 2) + np.sum(residual[12 + 2 * len(qadr) :] ** 2))
            options.append((max(errors, default=0) > cfg.position_tolerance, loss, q))
        bad, loss, q = min(options, key=lambda value: (value[0], value[1]))
        seeds[frame, qadr] = q
        losses.append(loss)
        failed += bad
    return dict(
        seeds=seeds,
        p=tp,
        R=tR,
        positions=positions,
        quaternions=np.array(quats),
        flips=list(flips),
        offset=offset,
        yaw=yaw,
        screen_failed=int(failed),
        screen_loss=float(np.mean(losses)),
        candidate_id=candidate_id,
    )


def jaw_rotation(spec, side):
    quat = spec.tcp_rot_site_left if side == 0 else spec.tcp_rot_site_right
    return _quat_to_mat((quat or spec.tcp_rot_site) if spec.ee_site else spec.tcp_rot_body)


def symmetric_targets(p, R, spec, flips):
    if spec.name != "panda" or spec.gripper_mode != "symmetric":
        raise ValueError("Jaw symmetry has only been validated for Panda")
    offset = np.asarray(spec.tcp_pos_site if spec.ee_site else spec.tcp_pos_body)
    target_p, target_R = np.array(p, copy=True), np.array(R, copy=True)
    for side, flip in enumerate(flips):
        if not flip:
            continue
        tcp = jaw_rotation(spec, side)
        symmetry = tcp @ np.diag([-1.0, -1.0, 1.0]) @ tcp.T
        target_R[:, side] = R[:, side] @ symmetry
        # Keep the physical TCP fixed, even when the IK reference is offset.
        center = p[:, side] + np.einsum("nij,j->ni", R[:, side], offset)
        target_p[:, side] = center - np.einsum("nij,j->ni", target_R[:, side], offset)
    return target_p, target_R


def pose_metrics(problem, track, original_R, spec):
    raw = np.full((len(track), 2), np.nan)
    equivalent = raw.copy()
    approach = raw.copy()
    opening = raw.copy()
    for t, q in enumerate(track):
        problem.data.qpos[:] = q
        mujoco.mj_forward(problem.model, problem.data)
        for side, (kind, index) in enumerate(problem.refs):
            if not problem.masks[t, side]:
                continue
            R = (problem.data.site_xmat[index] if kind == "site" else problem.data.xmat[index]).reshape(3, 3)
            tcp = jaw_rotation(spec, side)
            target = original_R[t, side] @ tcp
            actual = R @ tcp
            raw[t, side] = Rotation.from_matrix(target.T @ actual).magnitude()
            alternative = target @ np.diag([-1.0, -1.0, 1.0])
            equivalent[t, side] = min(raw[t, side], Rotation.from_matrix(alternative.T @ actual).magnitude())
            approach[t, side] = np.arccos(np.clip(target[:, 2] @ actual[:, 2], -1, 1))
            opening[t, side] = np.arccos(np.clip(abs(target[:, 1] @ actual[:, 1]), 0, 1))

    def means(values):
        return [
            float(np.nanmean(values[:, s]) * 180 / np.pi) if np.isfinite(values[:, s]).any() else None for s in range(2)
        ]

    return dict(
        raw_orientation_mean_deg=means(raw),
        symmetry_orientation_mean_deg=means(equivalent),
        symmetry_orientation_p95_deg=float(np.nanpercentile(equivalent, 95) * 180 / np.pi),
        approach_mean_deg=means(approach),
        opening_line_mean_deg=means(opening),
    )


def angular_eligible(report, baseline):
    substantial = score(report) <= score(baseline) * 0.8
    for key in ("symmetry_orientation_mean_deg", "approach_mean_deg", "opening_line_mean_deg"):
        old = np.asarray(baseline[key], dtype=float)
        new = np.asarray(report[key], dtype=float)
        valid = np.isfinite(old)
        limit = np.maximum(old + 0.25, 5.0) if substantial else old + 0.25
        if np.any(~np.isfinite(new[valid])) or np.any(new[valid] > limit[valid]):
            return False
    return report["symmetry_orientation_p95_deg"] <= baseline["symmetry_orientation_p95_deg"] + 0.25


def eligible(report, baseline):
    if not report["accepted"] or not angular_eligible(report, baseline):
        return False
    # A stuck seed is not a temporal-quality baseline. Its measured angular
    # errors remain useful: recovery must not trade correct jaws for position.
    if not baseline["accepted"]:
        return True
    substantial = score(report) <= score(baseline) * 0.8
    # Changing a base/IK branch can require a longer, but smoother path.
    # This bounded tradeoff applies only to a >=20% pose improvement.
    velocity_ratio = 1.25 if substantial else 1.05
    if report["velocity_rms_rad_s"] > baseline["velocity_rms_rad_s"] * velocity_ratio + 1e-6:
        return False
    if report["acceleration_rms_rad_s2"] > baseline["acceleration_rms_rad_s2"] * 1.05 + 1e-6:
        return False
    if (
        "max_acceleration_rad_s2" in report
        and "max_acceleration_rad_s2" in baseline
        and report["max_acceleration_rad_s2"] > baseline["max_acceleration_rad_s2"] * 1.05 + 1e-6
    ):
        return False
    return True


def score(report):
    return float(np.nanmean(np.asarray(report["symmetry_orientation_mean_deg"], dtype=float)))


def joint_pose_search(
    model,
    initial,
    qadr,
    refs,
    p,
    R,
    masks,
    fps,
    spec,
    base_positions,
    base_quaternions,
    config=None,
    shortlist=4,
    *,
    defer_recovery=False,
):
    """Return a selected model, trajectory, targets, bases, and diagnostics."""
    cfg = config or ContinuityConfig()
    initial = np.asarray(initial)
    original = ContinuousProblem(model, qadr, refs, p, R, masks, fps, cfg)
    before, _, _ = original.measure(initial)
    before.update(pose_metrics(original, initial, R, spec))
    angular_guard = dict(targets=R, tcp=[jaw_rotation(spec, s) for s in range(2)], baseline=before)
    recovering = not before["accepted"]
    before.update(flips=[False, False], base_offset_m=0.0, base_yaw_deg=0.0)
    if recovering and defer_recovery:
        return None, dict(
            before=before,
            after=None,
            initial_seed_accepted=False,
            search_exhausted=False,
            recovery_deferred=True,
            attempts=[],
            screen=[],
            recovery_refinements=[],
        )

    def repair_initial():
        # Only tracks and diagnostics cross the process boundary.
        started = perf_counter()
        repaired_candidates = []
        _, diagnostics, _, _ = refine_recovery_stages(
            model,
            initial,
            qadr,
            refs,
            p,
            R,
            masks,
            fps,
            max_nfev=160,
            config=cfg,
            angular_guard=angular_guard,
            frame_workers=int(environ.get("EGO2ROBOT_INITIAL_REPAIR_FRAME_WORKERS", "1")),
            candidate_callback=lambda q, r: repaired_candidates.append((q, r)),
        )
        repaired_reports = []
        best_track = best_report = None
        for q, report in repaired_candidates:
            report.update(pose_metrics(original, q, R, spec))
            report.update(
                flips=[False, False],
                base_offset_m=0.0,
                base_yaw_deg=0.0,
                recovery_method="initial_branch_whole_track",
                eligible=eligible(report, before),
            )
            repaired_reports.append(report)
            if report["eligible"] and (
                best_report is None or report["acceleration_rms_rad_s2"] < best_report["acceleration_rms_rad_s2"]
            ):
                best_track, best_report = q, report
        print(f"joint-pose initial repair elapsed_s={perf_counter() - started:.3f}", flush=True)
        return best_track, best_report, dict(optimizer=diagnostics, candidates=repaired_reports)

    def search(window=None, emit=partial(print, flush=True)):
        return _alternate_search(
            model,
            initial,
            qadr,
            refs,
            p,
            R,
            masks,
            fps,
            spec,
            base_positions,
            base_quaternions,
            cfg,
            shortlist,
            before,
            angular_guard,
            window,
            emit,
        )

    alternate = initial_repair = None
    if recovering and before["position_max_m"] <= 0.03:
        if (
            environ.get("EGO2ROBOT_JOINT_POSE_REPAIR_OVERLAP", "0") == "1"
            and not multiprocessing.current_process().daemon
        ):
            (track, report, initial_repair), alternate = _overlap_repair(repair_initial, search)
        else:
            track, report, initial_repair = repair_initial()
        if track is not None:
            best = dict(
                model=model,
                qpos=track,
                p=p.copy(),
                R=R.copy(),
                positions=np.array(base_positions),
                quaternions=np.array(base_quaternions),
                report=report,
            )
            return best, dict(
                before=before,
                after=report,
                attempts=initial_repair["candidates"],
                initial_repair=initial_repair,
                recovery_refinements=[],
                recovered=True,
                initial_seed_accepted=False,
                search_exhausted=False,
                changed=True,
                screen=[],
                selection_policy="unchanged absolute physical and angular non-regression guards",
            )
    best, diagnostics = search() if alternate is None else alternate
    diagnostics["initial_repair"] = initial_repair
    return best, diagnostics


def _alternate_search(
    model,
    initial,
    qadr,
    refs,
    p,
    R,
    masks,
    fps,
    spec,
    base_positions,
    base_quaternions,
    cfg,
    shortlist,
    before,
    angular_guard,
    window,
    emit,
):
    recovering = not before["accepted"]
    best = (
        dict(
            model=model,
            qpos=initial.copy(),
            p=p.copy(),
            R=R.copy(),
            positions=np.array(base_positions),
            quaternions=np.array(base_quaternions),
            report=before,
        )
        if not recovering
        else None
    )
    candidates = []
    attempts = []
    rejected = []
    n = len(initial)
    frames = np.unique(np.r_[np.linspace(0, n - 1, 7).astype(int), n // 2, n // 4, 3 * n // 4])
    direction = np.asarray(base_positions[1]) - base_positions[0]
    direction = direction / max(np.linalg.norm(direction), 1e-9)
    fovy = float(model.cam_fovy[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "ego")])
    bases = ((0.0, 0.0), (0.05, 0.0), (0.10, 0.0), (0.05, 20.0), (0.05, -20.0))
    descriptors = []
    rng = np.random.default_rng(20261028)
    for candidate_id, ((offset, yaw), flips) in enumerate(product(bases, product((False, True), repeat=2))):
        noise = rng.normal(0, 0.65, (len(frames), len(qadr)))
        descriptors.append((candidate_id, offset, yaw, flips, noise))
    context = (
        model,
        initial,
        qadr,
        refs,
        p,
        R,
        masks,
        fps,
        spec,
        base_positions,
        base_quaternions,
        cfg,
        frames,
        direction,
        fovy,
    )
    started = perf_counter()
    screen_worker = partial(_joint_pose_screen_worker, context=context)
    if window is None:
        screened = ordered_candidates(screen_worker, descriptors, "EGO2ROBOT_CANDIDATE_WORKERS")
        window = bounded_candidates
    else:
        with window(screen_worker, descriptors) as results:
            screened = list(results)
    emit(f"joint-pose screen elapsed_s={perf_counter() - started:.3f}")
    for candidate in sorted(screened, key=lambda item: item["candidate_id"]):
        candidates.append(candidate)
        emit(
            f"joint-pose screen offset={candidate['offset']} yaw={candidate['yaw']} "
            f"flips={candidate['flips']} failed={candidate['screen_failed']} "
            f"loss={candidate['screen_loss']:.4f}"
        )
    ordered = sorted(candidates, key=lambda c: (c["screen_failed"], c["screen_loss"]))
    # Include the best fixed-base symmetry alternative as an explicit control.
    chosen = ordered[:shortlist]
    fixed = next(c for c in ordered if c["offset"] == 0 and c["yaw"] == 0)
    if not any(c is fixed for c in chosen):
        chosen.append(fixed)
    if recovering:
        # A sparse screen ranks candidates, but cannot establish full-track
        # infeasibility. If the shortlist fails, evaluate the remaining bases.
        chosen += [c for c in ordered if not any(c is x for x in chosen)]
    parent_pid = getpid()

    def candidate_model(c):
        if "model" in c:
            return c["model"]  # original seed, or a model built in the serial path
        trial = build_dual_model(
            c["positions"][0], c["quaternions"][0], c["positions"][1], c["quaternions"][1], fovy, spec
        )
        trial.geom_margin[:] = np.maximum(trial.geom_margin, cfg.clearance)
        if getpid() == parent_pid:
            c["model"] = trial
        return trial

    # Fork inherits the inputs. Only ranks go into the pool and only tracks
    # and reports come back. Parent selection consumes the serial prefix.
    def reconstruct(rank):
        c = chosen[rank]
        trial = candidate_model(c)
        track, report, _, _ = reconstruct_continuous_trajectory(
            trial, c["seeds"], qadr, refs, c["p"], c["R"], masks, fps, replace(cfg, orientation_weight=1.0, max_seeds=3)
        )
        problem = ContinuousProblem(trial, qadr, refs, c["p"], c["R"], masks, fps, cfg)
        report.update(pose_metrics(problem, track, R, spec))
        report.update(flips=c["flips"], base_offset_m=c["offset"], base_yaw_deg=c["yaw"], screen_loss=c["screen_loss"])
        report["eligible"] = eligible(report, before)
        reports = [report]
        failed_track = track if recovering and not report["eligible"] else None
        # Try whole-track temporal repair on any feasible alternate branch.
        if report["accepted"]:
            if failed_track is not None:
                failed_track = track.copy()  # preserve the pre-refinement branch for top3
            refinement_candidates = []
            _, refinement, _, _ = refine_posture(
                trial,
                track,
                qadr,
                refs,
                c["p"],
                c["R"],
                masks,
                fps,
                max_nfev=120,
                config=cfg,
                angular_guard=angular_guard,
                candidate_callback=lambda q, r: refinement_candidates.append((q, r)),
            )
            report["refinement_diagnostics"] = refinement
            for refined, r in refinement_candidates:
                r.update(pose_metrics(problem, refined, R, spec))
                r.update(
                    flips=c["flips"], base_offset_m=c["offset"], base_yaw_deg=c["yaw"], eligible=eligible(r, before)
                )
                reports.append(r)
                if eligible(r, before) and (not eligible(report, before) or score(r) < score(report)):
                    track, report = refined, r
        return track, report, reports, failed_track

    def selection(c, track, report):
        return dict(
            qpos=track, p=c["p"], R=c["R"], positions=c["positions"], quaternions=c["quaternions"], report=report
        )

    winner = None
    started = perf_counter()
    with window(reconstruct, range(len(chosen))) as results:
        for c, (track, report, reports, failed_track) in zip(chosen, results):
            attempts.extend(reports)
            if failed_track is not None:
                rejected.append((c, failed_track, reports[0]))
            emit(f"joint-pose candidate {reports[0]}")
            if report["eligible"] and (best is None or score(report) < score(best["report"]) - 0.05):
                winner, best = c, selection(c, track, report)
            if recovering and best is not None:
                break
    emit(f"joint-pose full candidates elapsed_s={perf_counter() - started:.3f}")
    recovery_refinements = []
    if recovering and best is None:
        # Sparse/forward propagation can get trapped around a few difficult
        # frames. Optimize all frames together on the three closest tracks.
        # The original seed is also eligible for repair; alternate bases are
        # not assumed to be better than the original.
        rejected.append(
            (
                dict(
                    model=model,
                    p=p,
                    R=R,
                    positions=np.array(base_positions),
                    quaternions=np.array(base_quaternions),
                    flips=[False, False],
                    offset=0.0,
                    yaw=0.0,
                ),
                initial.copy(),
                before,
            )
        )
        ranked = sorted(
            rejected,
            key=lambda item: (
                not angular_eligible(item[2], before),
                item[2]["self_collision_frames"]
                + item[2]["cross_arm_collision_frames"]
                + item[2]["midpoint_collision_intervals"],
                item[2]["position_max_m"],
                item[2]["position_failed_frames"],
            ),
        )
        ranks = []
        for rank, (_, _, failed) in enumerate(ranked[:3]):
            if failed["position_max_m"] > 0.03:
                continue
            ranks.append(rank)

        def repair(rank):
            c, track, _ = ranked[rank]
            trial = candidate_model(c)
            refined, diagnostics, _, _ = refine_posture(
                trial,
                track,
                qadr,
                refs,
                c["p"],
                c["R"],
                masks,
                fps,
                max_nfev=160,
                config=cfg,
                allow_infeasible=True,
                angular_guard=angular_guard,
            )
            problem = ContinuousProblem(trial, qadr, refs, c["p"], c["R"], masks, fps, cfg)
            report, _, _ = problem.measure(refined)
            report.update(pose_metrics(problem, refined, R, spec))
            report.update(
                flips=c["flips"],
                base_offset_m=c["offset"],
                base_yaw_deg=c["yaw"],
                recovery_method="whole_track",
                eligible=eligible(report, before),
            )
            return refined, report, diagnostics

        started = perf_counter()
        with window(repair, ranks) as results:
            for rank, (refined, report, diagnostics) in zip(ranks, results):
                c, _, failed = ranked[rank]
                recovery_refinements.append(dict(before=failed, after=report, optimizer=diagnostics))
                emit(
                    f"joint-pose global recovery offset={c['offset']} yaw={c['yaw']} "
                    f"flips={c['flips']} error_mm={failed['position_max_m'] * 1000:.3f}"
                )
                emit(f"joint-pose global recovery result {report}")
                if report["eligible"]:
                    winner, best = c, selection(c, refined, report)
                    break
        emit(f"joint-pose top3 recovery elapsed_s={perf_counter() - started:.3f}")
    if winner is not None:
        best["model"] = candidate_model(winner)
    # Search margins are not physical geometry; restore the original policy.
    if best is not None:
        best["model"].geom_margin[:] = model.geom_margin
    return best, dict(
        before=before,
        after=best["report"] if best else None,
        attempts=attempts,
        initial_repair=None,
        recovered=bool(recovering and best is not None),
        recovery_refinements=recovery_refinements,
        initial_seed_accepted=bool(before["accepted"]),
        search_exhausted=bool(best is None),
        changed=bool(best is not None and not np.array_equal(best["qpos"], initial)),
        screen=[{k: c[k] for k in ("flips", "offset", "yaw", "screen_failed", "screen_loss")} for c in candidates],
        symmetry_policy="one constant 180-degree TCP approach-axis rotation per arm; Panda only",
        selection_policy=dict(
            hard_velocity_rad_s=cfg.max_velocity,
            hard_position_tolerance_m=cfg.position_tolerance,
            acceleration_rms_max_ratio=1.05,
            acceleration_peak_max_ratio=1.05,
            substantial_pose_improvement_fraction=0.20,
            substantial_velocity_rms_max_ratio=1.25,
            other_velocity_rms_max_ratio=1.05,
            substantial_other_arm_angle_floor_deg=5.0,
        ),
    )

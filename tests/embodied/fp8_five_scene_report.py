#!/usr/bin/env python3
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Offline report for fp8_five_scene_regression.py; torch/CUDA not required.

JSON always works with the Python standard library. Fetch the output matrix and
run locally with --plots when matplotlib is unavailable on the training host.
Report uses embedded per-case curves, so plots do not require remote checkpoints.
"""

import argparse
import json
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

from fp8_five_scene_regression import (
    CONTROLS, SCENES, atomic_json, build_case, selected_models, verify_case_artifacts,
)

CAPTION = (
    "Training-loss observations, not task accuracy or a <1% guarantee. RNG/input/noise pairing "
    "unverified even with the same seed. S3/C3 load S1's model-only checkpoint; S4/C4 load "
    "S3's model-only checkpoint (C4 unpacks to BF16). S5 continues S3, not S1 or an "
    "uninterrupted control. Performance uses iteration durations after five NEW warmup steps, "
    "excludes startup/load/save and has compile disabled. GPU peaks are sampled whole-device "
    "launch-to-exit memory, not allocator peaks; polling exclusivity is not a reservation."
)


def is_loss_metric(key):
    return key == "loss" or key.endswith("_loss") or (
        key.startswith("loss_") and key != "loss_scale")


def stats(values):
    return {"count": len(values), "mean": statistics.fmean(values) if values else None,
            "max": max(values) if values else None, "last": values[-1] if values else None}


def summarize(row, warmup):
    metrics = row.get("metrics", [])
    fields = sorted({key for r in metrics for key in r if is_loss_metric(key) or key == "grad_norm"})
    result = {"status": row["status"], "error": row.get("error"),
              "output": row["output"], "source_checkpoint": row.get("source_checkpoint"),
              "resume_checkpoint": row.get("resume_checkpoint"),
              "optimizer": row["optimizer"], "rng_pairing": "rng_unverified",
              "curves": metrics,
              "curve_statistics": {key: stats([r[key] for r in metrics if key in r]) for key in fields},
              "sampling": row.get("sampling"), "resume_scope": row.get("resume_scope"),
              "hardware": row.get("idle_evidence", {}).get("hardware"),
              "fp8_linear_count": row.get("fp8_linear_count", 0),
              "dataloader_restore_warning": row.get("dataloader_restore_warning"),
              "bf16_codec_verified": row.get("bf16_codec_verified", False)}
    steady = metrics[warmup:]
    times = [r["elapsed_time_ms"] for r in steady if r.get("elapsed_time_ms", 0) > 0]
    valid = (row["status"] == "PASS" and bool(steady) and len(times) == len(steady)
             and row.get("performance_comparable", False))
    result["performance"] = {
        "discard_first_new_steps": warmup, "measured_steps": [r["iteration"] for r in steady],
        "iteration_ms": stats(times),
        "global_samples_per_sec_per_step": stats([64000 / value for value in times]),
        "per_device_samples_per_sec_per_step": stats([8000 / value for value in times]),
        "global_samples_per_sec": 64 * len(times) * 1000 / sum(times) if times else None,
        "per_device_samples_per_sec": 8 * len(times) * 1000 / sum(times) if times else None,
        "comparable": valid, "scope": "trainer iteration timer, not end-to-end wall time",
        "reason": "sampled exclusive host; matched batch and per-model optimizer" if valid else
                  "missing/failed case, insufficient durations or exclusivity not verified",
    }
    return result


def comparison(candidate, reference, scope):
    """Observed step-aligned relative errors; never call unpaired curves precise."""
    result = {"scope": scope, "comparable": False, "rng_pairing": "rng_unverified",
              "reason": "Production has no audited init/input/noise pairing trace; same seed is insufficient",
              "relative_error_definition": "abs(candidate-reference)/max(abs(reference),1e-12)",
              "observed_relative_error": {}, "within_one_percent_claim": None}
    if not candidate or not reference:
        result["reason"] = "Matched BF16 companion missing; no valid precision comparison"
        return result
    if candidate["status"] != "PASS" or reference["status"] != "PASS":
        result["reason"] = "Candidate or matched reference failed"
        return result
    left, right = candidate.get("metrics", []), reference.get("metrics", [])
    # Local new-step alignment only; S5 is deliberately never sent here.
    for key in sorted({k for r in left for k in r if is_loss_metric(k) or k == "grad_norm"}):
        curve = []
        for local, (a, b) in enumerate(zip(left, right), 1):
            if key in a and key in b and math.isfinite(a[key]) and math.isfinite(b[key]):
                curve.append({"new_step": local,
                              "relative_error": abs(a[key] - b[key]) / max(abs(b[key]), 1e-12)})
        result["observed_relative_error"][key] = {
            **stats([r["relative_error"] for r in curve]), "curve": curve}
    result["same_model_only_source"] = (
        candidate.get("source_checkpoint") == reference.get("source_checkpoint")
        if candidate.get("source_checkpoint") else False)
    result["reference_output"] = reference["output"]
    result["reference_checkpoint"] = reference.get("evidence", {}).get("checkpoint")
    return result


def audit_local(state, root):
    """Optional independent re-read on host with original artifacts still present."""
    failures = []
    if root != Path(state["output_root"]).resolve():
        return {"passed": False, "failures": ["Artifact audit requires original output root"],
                "scope": "original local artifacts only"}
    models = selected_models(state)
    for section, required in (("matrix", SCENES),
                              ("controls", CONTROLS if state["expected_control_new_steps"] else ())):
        for model in models:
            scenes = state.get(section, {}).get(model, {})
            for scene in dict.fromkeys((*required, *scenes)):
                try:
                    if scene not in (SCENES if section == "matrix" else CONTROLS):
                        raise ValueError("Unknown scene")
                    row = scenes[scene]
                    # Reconstruct flags/runtime with current harness, retaining provisioned
                    # asset paths (the reuse coordinator already compared these to its CLI).
                    args = SimpleNamespace(
                        framework_tree=Path(state["framework_tree"]).resolve(), output_root=root,
                        steps=state["steps"], seed=row["seed"], master_port=29700,
                        assets_root=Path(row["asset_environment"]["LOCAL_VLA_ARTIFACTS_ROOT"]),
                        asset_config=None)
                    canonical, _ = build_case(args, model, scene, 0)
                    canonical["asset_environment"] = row["asset_environment"]
                    verify_case_artifacts(row, model, scene, state["steps"], root, canonical)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failures.append(f"{model}/{scene}: {exc}")
    return {"passed": not failures, "failures": failures,
            "selected_models": models,
            "scope": "current commands/runtime and original log/metrics/header/source/resume/sampling re-read; not optimizer tensor equality"}


def make_report(state, warmup):
    models = selected_models(state)
    expected = len(SCENES) * len(models)
    if state.get("expected_main_cases", expected) != expected:
        raise ValueError("Main expectation differs from active selected_models")
    if state.get("expected_main_new_steps", expected * state["steps"]) != expected * state["steps"]:
        raise ValueError("Main step expectation differs from active selected_models")
    control_steps_expected = state["expected_control_new_steps"]
    if control_steps_expected not in (0, len(CONTROLS) * len(models) * state["steps"]):
        raise ValueError("Control expectation differs from active selected_models")
    control_expected = control_steps_expected // state["steps"]
    if state.get("expected_control_cases", control_expected) != control_expected:
        raise ValueError("Control case/step expectations differ")
    report = {"schema_version": 1, "caption": CAPTION, "framework_tree": state["framework_tree"],
              "original_output_root": state["output_root"], "steps": state["steps"],
              "selected_models": models, "run_scope": state.get("run_scope", "fresh"),
              "reused_maincases": state.get("reused_maincases"),
              "main_cases": expected, "models": {}}
    passed = control_passed = new_steps = control_steps = 0
    for model in models:
        matrix, controls = state["matrix"][model], state.get("controls", {}).get(model, {})
        if set(matrix) != set(SCENES) or set(controls) - set(CONTROLS):
            raise ValueError(f"Invalid scene keys for active model: {model}")
        output = {"original_output_root": state["output_root"],
                  "run_scope": report["run_scope"],
                  "scenes": {scene: summarize(matrix[scene], warmup) for scene in SCENES},
                  "controls": {scene: summarize(row, warmup) for scene, row in controls.items()}}
        output["precision_comparisons"] = {
            "s2_vs_s1": comparison(matrix[SCENES[1]], matrix[SCENES[0]], "Online FP8 vs BF16, initialization unverified"),
            "s3_vs_c3": comparison(matrix[SCENES[2]], controls.get(CONTROLS[0]), "Same S1 model-only source; reset optimizer/scheduler"),
            "s4_vs_c4": comparison(matrix[SCENES[3]], controls.get(CONTROLS[1]), "Same S3 FP8 source; BF16 reference uses exact codec unpack"),
            "s5": {"comparable": False, "scope": "Strict resume of S3 checkpoint only",
                   "reason": "No uninterrupted control; no same-initialization claim versus S1"},
        }
        baseline = output["scenes"][SCENES[0]]["performance"]
        for scene, summary in output["scenes"].items():
            perf = summary["performance"]
            perf["vs_s1_speedup"] = (
                perf["global_samples_per_sec"] / baseline["global_samples_per_sec"]
                if perf["comparable"] and baseline["comparable"] else None)
            perf["vs_s1_scope"] = "throughput only; differing training trajectory is not paired precision"
        report["models"][model] = output
        for row in matrix.values():
            passed += row["status"] == "PASS"
            new_steps += len(row.get("metrics", []))
        for row in controls.values():
            control_passed += row["status"] == "PASS"
            control_steps += len(row.get("metrics", []))
    report["completion"] = {"main_passed": passed, "main_expected": expected,
                            "verified_main_new_steps": new_steps,
                            "expected_main_new_steps": state["steps"] * expected,
                            "controls_passed": control_passed,
                            "controls_expected": control_expected,
                            "verified_control_new_steps": control_steps,
                            "expected_control_new_steps": state["expected_control_new_steps"]}
    return report


def plot_report(report, directory, formats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    for model, data in report["models"].items():
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        loss_ax, grad_ax, time_ax, throughput_ax = axes.flat
        loss_keys = sorted({k for row in data["scenes"].values()
                            for r in row["curves"] for k in r if is_loss_metric(k)})
        loss_key = next((k for k in ("loss", "action_loss", "loss_action", "total_loss", "lm_loss") if k in loss_keys),
                        loss_keys[0] if loss_keys else "loss")
        for ordinal, (scene, row) in enumerate({**data["scenes"], **data["controls"]}.items()):
            metrics = row["curves"]
            color = f"C{ordinal}"
            style = "--" if scene in CONTROLS else "-"
            x = list(range(1, len(metrics) + 1))
            for ax, key in ((loss_ax, loss_key), (grad_ax, "grad_norm"), (time_ax, "elapsed_time_ms")):
                points = [(step, r[key]) for step, r in zip(x, metrics) if key in r]
                if points:
                    ax.plot(*zip(*points), style, label=scene, color=color)
            measured = set(row["performance"]["measured_steps"])
            points = [(step, 64000 / r["elapsed_time_ms"])
                      for step, r in zip(x, metrics)
                      if r["iteration"] in measured and r.get("elapsed_time_ms", 0) > 0]
            if points:
                throughput_ax.plot(*zip(*points), style, label=scene, color=color)
        inset = loss_ax.inset_axes([.57, .56, .4, .4])
        for name, comp in data["precision_comparisons"].items():
            points = comp.get("observed_relative_error", {}).get(loss_key, {}).get("curve", [])
            if points:
                inset.plot([r["new_step"] for r in points],
                           [100 * r["relative_error"] for r in points], label=name)
        inset.set_title("Observed error %, RNG unverified", fontsize=7)
        inset.tick_params(labelsize=6)
        for ax, title in ((loss_ax, loss_key), (grad_ax, "Global pre-clip gradient norm"),
                          (time_ax, "Trainer iteration ms (all steps)"),
                          (throughput_ax, "Global samples/s (after warmup)")):
            ax.set_title(title)
            ax.set_xlabel("New step in case (S5: source step + new step)")
            ax.grid(alpha=.25)
            ax.legend(fontsize=7)
        fig.suptitle(f"{model}: five scenes + optional BF16 controls ({report['run_scope']})")
        fig.text(.03, .015, CAPTION, wrap=True, fontsize=7)
        fig.tight_layout(rect=(0, .10, 1, .96))
        for extension in formats:
            fig.savefig(directory / f"{model}_five_scene.{extension}", dpi=160)
        plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-root", required=True, type=Path, help="Original or fetched directory containing matrix.json")
    cli.add_argument("--report-json", type=Path, help="Default: output-root/report.json")
    cli.add_argument("--warmup-steps", type=int, default=5, help="Discard this many NEW steps from each performance curve")
    cli.add_argument("--audit-artifacts", action="store_true", help="Re-read original host logs/checkpoints, not usable with matrix-only fetch")
    cli.add_argument("--plots", action="store_true", help="Requires local matplotlib; four panels per model")
    cli.add_argument("--plot-dir", type=Path)
    cli.add_argument("--formats", nargs="+", choices=("png", "svg"), default=["png", "svg"])
    args = cli.parse_args()
    if args.warmup_steps < 5:
        cli.error("At least the first five new steps must be discarded")
    root = args.output_root.resolve()
    state = json.loads((root / "matrix.json").read_text())
    if state.get("schema_version") != 1:
        cli.error("Unsupported matrix schema")
    report = make_report(state, args.warmup_steps)
    if args.audit_artifacts:
        if root != Path(state["output_root"]).resolve():
            cli.error("Artifact audit requires the original output root; fetched matrix supports summary/plots only")
        report["artifact_audit"] = audit_local(state, root)
    destination = (args.report_json or root / "report.json").resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(destination, report)
    print(json.dumps(report["completion"], indent=2))
    print(f"JSON: {destination}")
    if args.plots:
        try:
            plot_report(report, (args.plot_dir or root / "plots").resolve(), args.formats)
        except ImportError as exc:
            print(f"JSON was written; plotting unavailable ({exc}). Fetch matrix.json and plot locally.")
            return 2
    completion = report["completion"]
    controls_complete = (completion["controls_passed"] == completion["controls_expected"] and
                         completion["verified_control_new_steps"] == completion["expected_control_new_steps"])
    return 0 if (completion["main_passed"] == completion["main_expected"] and
                 completion["verified_main_new_steps"] == completion["expected_main_new_steps"]) and controls_complete and (
        not args.audit_artifacts or report["artifact_audit"]["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

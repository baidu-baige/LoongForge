# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Command line entry point for the model-migration RSI.

Examples::

    # Natural-language invocation, exactly as the skills are documented.
    # ``spec_path`` points at the model's port profile (see core/port.py).
    python -m loongforge.embodied.rsi_workflow.model_migration.core \
        "使用skill:model-adaptation对<模型名>进行模型移植，\\
         base_path = /path/to/base-a、/path/to/base-b\\
         transplant_path = /path/to/transplant\\
         landing_dir = loongforge/embodied\\
         spec_path = /path/to/port/spec.json\\
         scope = all"

    # Flag form
    python -m ...core run --skill model-adaptation --model my-model \\
        --base-path /path/to/base --transplant-path /path/to/transplant ...

    # Structural audit of an existing landing
    python -m ...core check --model my-model --transplant-path /path/to/transplant ...

    # Scheduler self-test (no GPU, no model agent)
    python -m ...core selftest
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import RunConfig
from .dataset_layout import plan_flatten
from .gates import GateResult, has_failures, parity_gates, preflight, structural_gates
from .invocation import (
    InvocationError,
    parse_invocation,
    SKILL_MODEL_ADAPTATION,
    SKILL_PRECISION_ALIGNMENT,
)
from .pipeline import Pipeline, RunReport
from .runner import resolve_backend
from .skills import build_skill_prompt

__all__ = ["main"]

SUBCOMMANDS = ("run", "synth", "plan", "check", "selftest")
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_BLOCKED = 2
EXIT_USAGE = 64


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in SUBCOMMANDS and not argv[0].startswith("-"):
        argv = ["run", *argv]

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_USAGE

    if args.command == "selftest":
        return _selftest(args)
    try:
        config = _config_from_args(args)
    except (InvocationError, ValueError) as exc:
        print(f"rsi: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.command == "run":
        return _run(args, config)
    if args.command == "synth":
        return _synth(args, config)
    if args.command == "plan":
        return _plan(args, config)
    return _check(args, config)


# -- subcommands -----------------------------------------------------------
def _run(args, config: RunConfig) -> int:
    if args.dry_run:
        paths = []
        for skill in config.skills_for_scope():
            prompt = build_skill_prompt(config, skill)
            paths.append(str(prompt.md_path))
        print(f"rsi: dry run; prompts prepared:\n" + "\n".join(f"  {path}" for path in paths))
        return EXIT_PASS

    backend = resolve_backend(args.agent, args.agent_cmd)
    synth_backend = None
    if args.agent == "builtin" and config.spec_path is None:
        synth_backend = resolve_backend(args.synth_agent, args.synth_cmd)
    pipeline = Pipeline(
        config,
        backend,
        apply_layout=not args.no_apply_layout,
        skip_precision=args.skip_precision,
        resume=args.resume,
        synth_backend=synth_backend,
    )
    report = pipeline.run()
    _print_report(report, as_json=args.json)
    return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL, "BLOCKED": EXIT_BLOCKED}.get(report.status, EXIT_FAIL)


def _synth(args, config: RunConfig) -> int:
    """Write the port-profile synthesis prompt into a workspace and stop."""

    from .synthesis import build_synthesis_prompt
    from .workspace import temp_root

    out = Path(args.out).expanduser().resolve() if args.out else (temp_root() / config.run_id)
    if out.exists():
        import shutil

        shutil.rmtree(out)
    out.mkdir(parents=True)

    prompt = build_synthesis_prompt(config, out)
    print(f"rsi: profile workspace: {out}")
    print(f"rsi: hand-off prompt:   {prompt.md_path}")
    print(f"rsi: payload:           {prompt.json_path}")
    print("rsi: write spec.json + generator.py + probe.py there, then run:")
    print(
        "  python -m loongforge.embodied.rsi_workflow.model_migration.core run "
        f"\"<same invocation>\" --agent builtin --spec-path {out / 'spec.json'} "
        f"--run-id {config.run_id}"
    )
    return EXIT_PASS


def _check(args, config: RunConfig) -> int:
    gates: list[GateResult] = []
    if args.preflight:
        gates.extend(preflight(config))
    gates.extend(structural_gates(config))
    if args.with_parity:
        gates.extend(parity_gates(config))

    if args.json:
        print(json.dumps([gate.to_dict() for gate in gates], indent=2, ensure_ascii=False))
    else:
        _print_gates(gates)
    return EXIT_FAIL if has_failures(gates) else EXIT_PASS


def _plan(args, config: RunConfig) -> int:
    gates = preflight(config)
    payload: dict = {
        "model": config.model,
        "slug": config.slug,
        "paths": config.to_dict(),
        "preflight": [gate.to_dict() for gate in gates],
    }
    if config.dataset_dir.exists():
        try:
            payload["dataset_layout"] = plan_flatten(config.dataset_dir).to_dict()
        except OSError as exc:
            payload["dataset_layout"] = {"error": str(exc)}
    else:
        payload["dataset_layout"] = {"error": f"dataset dir does not exist: {config.dataset_dir}"}

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return EXIT_FAIL if has_failures(gates) else EXIT_PASS


def _selftest(args) -> int:
    from .selftest import run_selftest

    report, work = run_selftest(keep=args.keep)
    _print_report(report, as_json=args.json)
    print(f"rsi: selftest work dir: {work}")
    return EXIT_PASS if report.status == "PASS" else EXIT_FAIL


# -- printing --------------------------------------------------------------
def _print_report(report: RunReport, *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    print(f"RSI {report.status}: {report.model} (run {report.run_id})")
    for stage in report.stages:
        print(f"  [{stage.status:7}] {stage.name}: {stage.detail}")
    failures = [gate for gate in report.gates if gate.status == "fail"]
    if failures:
        print("  failed gates:")
        for gate in failures:
            print(f"    - {gate.name}: {gate.detail}")
    print(f"  report: {report.run_dir / 'RSI_REPORT.md'}")


def _print_gates(gates: list[GateResult]) -> None:
    for gate in gates:
        print(f"[{gate.status:4}] {gate.name}: {gate.detail}")


# -- argument parsing ------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rsi",
        description="Model-migration RSI: schedule the model-adaptation and precision-alignment skills.",
    )
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run the skills for one invocation")
    _add_selection_args(run)
    _add_config_args(run)
    run.add_argument("--agent", default="auto", choices=["auto", "claude", "codex", "command", "builtin", "manual", "none"])
    run.add_argument("--agent-cmd", default=None, help="command template for --agent command")
    run.add_argument(
        "--synth-agent",
        default="auto",
        choices=["auto", "claude", "codex", "command", "none"],
        help="backend that authors the temporary port profile when --spec-path is absent",
    )
    run.add_argument("--synth-cmd", default=None, help="command template for --synth-agent command")
    run.add_argument("--no-apply-layout", action="store_true", help="plan the dataset flatten but do not apply it")
    run.add_argument("--skip-precision", action="store_true", help="run model-adaptation only")
    run.add_argument("--resume", action="store_true", help="reuse passed stages from state.json")
    run.add_argument("--dry-run", action="store_true", help="write prompts and stop before the agent")
    run.add_argument("--json", action="store_true")

    synth = sub.add_parser(
        "synth",
        help="write the port-profile synthesis prompt for the current agent; no migration",
    )
    _add_selection_args(synth)
    _add_config_args(synth)
    synth.add_argument("--out", default=None, help="workspace dir (default: model_migration/temp/<run_id>)")

    plan = sub.add_parser("plan", help="resolve paths, preflight and dataset plan; no writes to the transplant")
    _add_selection_args(plan)
    _add_config_args(plan)

    check = sub.add_parser("check", help="audit an existing landing without running an agent")
    _add_selection_args(check)
    _add_config_args(check)
    check.add_argument("--preflight", action="store_true", help="also require BASE/transplant/log paths")
    check.add_argument("--with-parity", action="store_true", help="also read precision-alignment evidence")
    check.add_argument("--json", action="store_true")

    selftest = sub.add_parser("selftest", help="run the scheduler against a synthetic fake agent")
    selftest.add_argument("--keep", action="store_true")
    selftest.add_argument("--json", action="store_true")

    return parser


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "invocation",
        nargs="*",
        help="natural-language invocation (e.g. '使用skill:model-adaptation对<模型名>进行模型移植，...')",
    )
    parser.add_argument("--skill", choices=[SKILL_MODEL_ADAPTATION, SKILL_PRECISION_ALIGNMENT])
    parser.add_argument("--model")


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-path", action="append", default=[], help="BASE root (repeatable)")
    parser.add_argument("--transplant-path")
    parser.add_argument("--landing-dir", default="loongforge/embodied")
    parser.add_argument("--scope", default="all")
    parser.add_argument("--base-log-dir")
    parser.add_argument("--transplant-log-dir")
    parser.add_argument("--dataset-root")
    parser.add_argument(
        "--spec-path",
        default=None,
        help="port profile JSON for --agent builtin (generator/probe plugins)",
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--loss-rel-tol", type=float, default=1e-4)
    parser.add_argument("--grad-rel-tol", type=float, default=1e-3)
    parser.add_argument("--timeout", type=int, default=8 * 3600)


def _config_from_args(args) -> RunConfig:
    if args.invocation:
        text = "\n".join(args.invocation)
        invocation = parse_invocation(text)
        # Flags are also accepted alongside invocation text; an explicit
        # --spec-path must not be silently ignored.
        spec_flag = getattr(args, "spec_path", None)
        if spec_flag and "spec_path" not in invocation.params:
            invocation = replace(
                invocation, params={**invocation.params, "spec_path": (spec_flag,)}
            )
    else:
        invocation = parse_invocation(_text_from_flags(args))

    return RunConfig.from_invocation(
        invocation,
        run_id=args.run_id,
        run_root=args.run_root,
        loss_rel_tol=args.loss_rel_tol,
        grad_rel_tol=args.grad_rel_tol,
        agent_timeout_s=args.timeout,
    )


def _text_from_flags(args) -> str:
    skill = args.skill or SKILL_MODEL_ADAPTATION
    if not args.model:
        raise InvocationError("--model is required when no invocation text is given")
    if not args.base_path:
        raise InvocationError("--base-path is required (repeat it for every BASE root)")
    if not args.transplant_path:
        raise InvocationError("--transplant-path is required")

    action = "进行模型移植" if skill == SKILL_MODEL_ADAPTATION else "做精度对齐"
    lines = [
        f"使用skill:{skill}对{args.model}{action}，",
        "base_path = " + "、".join(args.base_path),
        f"transplant_path = {args.transplant_path}",
        f"landing_dir = {args.landing_dir}",
        f"scope = {args.scope}",
    ]
    if args.base_log_dir:
        lines.append(f"base_log_dir = {args.base_log_dir}")
    if args.transplant_log_dir:
        lines.append(f"transplant_log_dir = {args.transplant_log_dir}")
    if args.dataset_root:
        lines.append(f"dataset_root = {args.dataset_root}")
    if args.spec_path:
        lines.append(f"spec_path = {args.spec_path}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

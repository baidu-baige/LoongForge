# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Improve one task's offline program round by round, unattended.

Each round: a model rewrites the best program from its failures
(``evolve``), the candidate is run on the dev layouts (``run.py --mode
program`` in a fresh process), and it is kept only if it is no worse than the
best (``gate``); otherwise it is rolled back.

By default the programs see what the benchmark's official setting provides
(colour images and the arm state, no depth; ``--depth`` turns depth on) and
may put ``--max-asks`` questions per episode to the model at run time.

With ``--demos <direct-drive output dir>`` the first version is not written
blind: it is distilled from recorded episodes in which a model drove the same
task step by step (``run.py --mode pose``), successful ones first.

With ``--max-help N`` the program may also hand single sub-goals to the model
at run time (``api.assist``), N model calls per episode for version 1. The
help is then taken away step by step: every accepted version lowers the
budget of the next one (``--help-shrink`` times the most calls the best
version spent on a layout), a version that saves calls but loses a layout is
rolled back, and after rollbacks the budget is loosened again up to what the
best spent. At the end the best version is also scored with no model at all.
``--max-help -1`` takes N from the recorded episodes. Example::

    python -m loongforge.embodied.agent.rsi.loop --task stack_bowls \\
        --dev 0-2 --holdout 5-6 --rounds 2 --preset gpt-6-astra --out runs/rsi_stack_bowls

Needs the SAM3 service (``services/sam3_server.py``) and ``$ROBODOJO_ROOT``.

Output directory: ``programs/vNNN.py`` (every version), ``best.py``,
``runs/vNNN/`` (episode directories and run.log), ``evolve/vNNN_{prompt,reply}.txt``,
``lineage.jsonl`` (one line per version: plan, results, accepted or rolled
back) and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from loongforge.embodied.agent.core.segmenter import SegmenterClient
from loongforge.embodied.agent.planners.llm import MODEL_PRESETS, LLMClient, LLMConfig
from loongforge.embodied.agent.rsi import evolve, gate
from loongforge.embodied.agent.rsi.adapters import feedback_metadata, get_adapter
from loongforge.embodied.agent.rsi.attribute import VersionReport, collect
from loongforge.embodied.agent.rsi.split import format_layouts, make_split

logger = logging.getLogger("loongforge.embodied.agent.rsi")


class Loop:
    """State and steps of one RSI run."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.adapter = get_adapter(args.adapter)
        self.out = Path(args.out).resolve()
        self.split = make_split(args.dev, args.holdout)
        for name in ("programs", "runs", "evolve"):
            (self.out / name).mkdir(parents=True, exist_ok=True)
        preset = dict(MODEL_PRESETS.get(args.preset or "", {}))
        model = args.model or preset.get("model")
        if not model:
            raise SystemExit("error: --model is required unless --preset is specified")
        self.llm_config = LLMConfig(
            model=model,
            base_url=args.base_url,
            api_key=os.environ.get(args.api_key_env),
            api_style=preset.get("api_style", "chat"),
            reasoning_effort=args.reasoning_effort or preset.get("reasoning_effort"),
            stream=True,  # writing a program takes minutes; see LLMConfig.stream
            require_served_model=not args.allow_model_substitution,
            substitution_wait_s=args.substitution_wait,
        )
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        self.served: set = set()  # models that really answered (program writing and run-time help)
        self.demos = []
        if args.demos:
            self.demos = self.adapter.select_demos(
                self.adapter.load_demos(Path(args.demos), args.suite, args.task), args.max_demos
            )
            logger.info("recorded episodes used: %s", [d.headline() for d in self.demos] or "none found")
        # run-time model help that is taken away step by step: budget (model calls per episode) of each version
        self.help_mode = args.max_help != 0
        self.caps: Dict[int, int] = {}
        self.first_cap = args.max_help
        if args.max_help < 0:
            # as much as the model needed to drive the whole task in the recorded episodes
            turns = [d.turns for d in self.demos if d.turns]
            self.first_cap = min(60, max(10, max(turns))) if turns else 30
        if self.help_mode:
            logger.info("run-time model help: %d calls per episode for version 1", self.first_cap)

    # ---- steps ----

    def program_path(self, version: int) -> Path:
        return self.out / "programs" / f"v{version:03d}.py"

    def next_cap(self, best_report: VersionReport, best_cap: int, rejections: int) -> int:
        """Model-call budget of the next candidate, from what the best version spent on the layouts it solved.

        After an accepted version the budget shrinks; when candidates at the
        lower budget keep being rolled back it is loosened again, up to what
        the best spent (where only a better result gets a candidate accepted).
        """
        wins = [e.help_calls for e in best_report.valid if e.success]
        failed = [e.help_calls for e in best_report.valid if not e.success]
        if not wins or (failed and max(failed) == 0 and max(wins) == 0):
            # Nothing to shrink from: no layout succeeds yet, or the program fails where it never asked for
            # help. The next version keeps the budget and is told to use it.
            return best_cap
        used = max(wins)  # what success cost; a failed layout usually burns the whole budget
        if used <= 0:
            return 0
        shrink = self.args.help_shrink
        factor = [shrink, shrink, (1.0 + shrink) / 2.0, 1.0][min(rejections, 3)]
        cap = int(math.ceil(used * factor))
        if factor < 1.0 and cap <= 2:
            cap = 0  # a couple of calls left: go without
        return min(best_cap, cap)

    def evaluate(self, version: int, layouts: List[int], label: str = "", cap: Optional[int] = None) -> VersionReport:
        """Run one version on ``layouts`` in a fresh process; layouts hit by infrastructure failures get one rerun.

        ``cap`` overrides the version's own model-call budget (0: no model at run time).
        """
        run_out = self.out / "runs" / (f"v{version:03d}" + (f"_{label}" if label else ""))
        cap = self.caps.get(version, 0) if cap is None else cap
        report = VersionReport(version, [])
        for attempt in range(2):
            self._run_episodes(self.program_path(version), layouts, run_out, attempt, cap)
            report = collect(run_out, self.args.suite, self.args.task, layouts, version)
            for episode in report.episodes:
                self.served.update((episode.record.get("help") or {}).get("served_model") or [])
            if not report.invalid_layouts:
                break
            logger.warning("v%03d: layouts %s not judged (attempt %d)", version, report.invalid_layouts, attempt + 1)
        return report

    def _run_episodes(self, program: Path, layouts: List[int], run_out: Path, attempt: int, cap: int = 0) -> None:
        run_out.mkdir(parents=True, exist_ok=True)
        execution = self.adapter.execution(self.args.task)
        command = [
            sys.executable, "-u", "-m", "loongforge.embodied.agent.run",
            "--mode", "program", "--program", str(program),
            "--embodiment", execution.embodiment, "--suite", self.args.suite, "--tasks", self.args.task,
            "--episodes", format_layouts(layouts), "--env-seed", str(self.args.env_seed),
            "--device-id", str(self.args.device_id),
            "--program-timeout", str(self.args.episode_timeout), "--out", str(run_out),
            *execution.extra_args,
        ]  # fmt: skip
        if self.args.depth:
            command.append("--depth")
        calls = cap if self.help_mode else self.args.max_asks
        if calls > 0:
            # the program's run-time model calls go to the same model, with their own reasoning effort
            style = (self.args.help_api_style if self.help_mode else None) or self.llm_config.api_style
            command += ["--max-help" if self.help_mode else "--max-asks", str(calls), "--model", self.llm_config.model,
                        "--api-style", style, "--api-key-env", self.args.api_key_env]  # fmt: skip
            if self.args.base_url:
                command += ["--base-url", self.args.base_url]
            if self.args.allow_model_substitution:
                command.append("--allow-model-substitution")
            command += ["--substitution-wait", str(self.args.substitution_wait)]
            # hand-overs think as hard as direct drive does (the preset's effort); questions get by with less
            effort = self.args.ask_reasoning_effort
            if self.help_mode:
                effort = self.args.help_reasoning_effort or self.llm_config.reasoning_effort
            if effort:
                command += ["--reasoning-effort", effort]
        # run.py skips layouts that already have a judged result and reruns the others.
        per_episode = self.args.episode_timeout + 60.0 + calls * 120.0 + (self.args.substitution_wait if calls else 0.0)
        limit = self.args.startup_timeout + len(layouts) * per_episode
        started = time.time()
        with open(run_out / f"run{attempt}.log", "w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = "killed after timeout"
        logger.info("ran %s on layouts %s: exit=%s, %.0fs", program.name, layouts, code, time.time() - started)

    def write_version(
        self,
        version: int,
        best_version: Optional[int],
        best_report: Optional[VersionReport],
        rejected: List[evolve.Attempt],
    ) -> str:
        """Ask the model for version ``version`` and save it; returns the model's plan.

        In help mode ``self.caps[version]`` (set by the caller) is the budget the version is written for.
        """
        llm = LLMClient(self.llm_config)
        best_source = self.program_path(best_version).read_text() if best_version else None
        proposal = evolve.propose(
            llm, self.args.task, best_version, best_source, best_report, rejected,
            with_images=not self.args.no_images, depth=self.args.depth, max_asks=self.args.max_asks,
            demos=self.demos, help_mode=self.help_mode, max_help=self.caps.get(version, 0),
            best_cap=self.caps.get(best_version) if best_version else None, adapter=self.adapter,
        )  # fmt: skip
        self.program_path(version).write_text(proposal.source)
        (self.out / "evolve" / f"v{version:03d}_prompt.txt").write_text(proposal.prompt_text)
        (self.out / "evolve" / f"v{version:03d}_reply.txt").write_text(proposal.reply_text)
        for key in self.tokens:
            self.tokens[key] += proposal.usage.get(key, 0)
        if getattr(llm, "served_model", None):
            self.served.add(llm.served_model)
        logger.info("v%03d written (%d lines). %s", version, proposal.source.count("\n"), proposal.plan[:300])
        return proposal.plan

    def record(self, entry: Dict[str, Any]) -> None:
        with open(self.out / "lineage.jsonl", "a") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ---- driver ----

    def run(self) -> Dict[str, Any]:
        args = self.args
        if not SegmenterClient().healthy():
            raise SystemExit("error: the SAM3 service is not reachable; start services/sam3_server.py first")
        started = time.time()

        version = 1
        self.caps[version] = self.first_cap if self.help_mode else 0
        if args.seed_program:
            shutil.copyfile(args.seed_program, self.program_path(version))
            plan = f"seed program {args.seed_program}"
        else:
            plan = self.write_version(version, None, None, [])
        best_report = self.evaluate(version, self.split.dev)
        best_version = version
        self._promote(best_version)
        self.record(
            {"version": version, "round": 0, "parent": None, "plan": plan, "accepted": True,
             "reason": "baseline", "help_cap": self.caps[version], "dev": best_report.to_dict()}
        )  # fmt: skip
        logger.info("v%03d baseline: %s", version, best_report.headline())

        rejected: List[evolve.Attempt] = []
        rounds_done = 0
        for round_index in range(1, args.rounds + 1):
            if best_report.valid and best_report.successes == len(self.split.dev) and best_report.max_help == 0:
                logger.info("every dev layout succeeds without the model; stopping before round %d", round_index)
                break
            version += 1
            if self.help_mode:
                self.caps[version] = self.next_cap(best_report, self.caps[best_version], len(rejected))
                logger.info(
                    "round %d: v%03d may spend %d model calls per episode (best v%03d was allowed %d, spent up to %d)",
                    round_index, version, self.caps[version], best_version, self.caps[best_version],
                    best_report.max_help,
                )  # fmt: skip
            else:
                self.caps[version] = 0
            try:
                plan = self.write_version(version, best_version, best_report, rejected)
            except evolve.EvolveError as exc:
                logger.error("round %d: no new version (%s); stopping", round_index, exc)
                self.record({"version": version, "round": round_index, "parent": best_version, "error": str(exc)})
                version -= 1
                break
            report = self.evaluate(version, self.split.dev)
            decision = gate.decide(best_report, report)
            self.record(
                {"version": version, "round": round_index, "parent": best_version, "plan": plan,
                 "accepted": decision.accept, "reason": decision.reason, "help_cap": self.caps[version],
                 "dev": report.to_dict()}
            )  # fmt: skip
            logger.info("round %d, v%03d: %s -> %s", round_index, version, report.headline(), decision.reason)
            if decision.accept:
                best_version, best_report, rejected = version, report, []
                self._promote(best_version)
            else:
                rejected.append(evolve.Attempt(version, plan, report, decision.reason))
            rounds_done = round_index

        summary: Dict[str, Any] = {
            **feedback_metadata(self.adapter, args.task, self.split),
            "model": self.llm_config.model,
            "dev_layouts": self.split.dev,
            "holdout_layouts": self.split.holdout,
            "rounds_done": rounds_done,
            "versions_written": version,
            "best_version": best_version,
            "best_dev": best_report.to_dict(),
            "help_caps": {str(v): cap for v, cap in self.caps.items()} if self.help_mode else None,
            "llm": self.tokens,
            "served_models": sorted(self.served),
            # layouts whose recorded episodes the program writer saw: results on them are not unseen-layout results
            "demo_layouts": {str(d.layout): {"success": d.success, "score": d.score} for d in self.demos},
        }
        still_helped = self.help_mode and best_report.max_help > 0
        if still_helped:
            # what the program is worth once the model is gone altogether
            alone = self.evaluate(best_version, self.split.dev, label="nohelp", cap=0)
            summary["best_dev_no_help"] = alone.to_dict()
            logger.info("v%03d on dev layouts without the model: %s", best_version, alone.headline())
        if self.split.holdout:
            if still_helped:
                alone = self.evaluate(best_version, self.split.holdout, label="holdout_nohelp", cap=0)
                summary["best_holdout_no_help"] = alone.to_dict()
                logger.info("v%03d on holdout layouts without the model: %s", best_version, alone.headline())
            holdout = self.evaluate(best_version, self.split.holdout, label="holdout")
            summary["best_holdout"] = holdout.to_dict()
            logger.info("v%03d on holdout layouts: %s", best_version, holdout.headline())
            if args.holdout_first and best_version != 1:
                # Same layouts for the first version: what the rounds bought on layouts the loop never saw.
                first = self.evaluate(1, self.split.holdout, label="holdout")
                summary["first_holdout"] = first.to_dict()
                logger.info("v001 on holdout layouts: %s", first.headline())
        summary["seconds"] = round(time.time() - started, 1)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        logger.info("done: best is v%03d (%s), %.0fs", best_version, best_report.headline(), summary["seconds"])
        return summary

    def _promote(self, version: int) -> None:
        shutil.copyfile(self.program_path(version), self.out / "best.py")


def build_parser() -> argparse.ArgumentParser:
    """CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, help="task name understood by the selected adapter")
    parser.add_argument("--adapter", default="robodojo", help="registered RSI task adapter")
    parser.add_argument("--suite", default="robodojo")
    parser.add_argument("--dev", default="0-2", help="layouts the loop learns from, e.g. 0-4")
    parser.add_argument("--holdout", default="", help="layouts that only score the final program, e.g. 5-9")
    parser.add_argument("--rounds", type=int, default=2, help="improvement rounds after the first version")
    parser.add_argument(
        "--holdout-first", action="store_true", help="also score version 1 on the holdout layouts, for comparison"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed-program", default=None, help="start from this program instead of a model-written v1")
    parser.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--no-images", action="store_true", help="do not send failure frames to the model")
    parser.add_argument(
        "--demos", default=None, help="output dir of direct-drive runs (run.py --mode pose) to distil version 1 from"
    )
    parser.add_argument("--max-demos", type=int, default=3, help="recorded episodes shown to the program writer")
    parser.add_argument(
        "--depth", action="store_true", help="give programs metric depth (not the benchmark's official RGB-only setting)"
    )
    parser.add_argument(
        "--max-asks", type=int, default=8, help="questions per episode a program may put to the model; 0 disables"
    )
    parser.add_argument("--ask-reasoning-effort", default="low", help="reasoning effort of run-time questions")
    parser.add_argument(
        "--max-help",
        type=int,
        default=0,
        help="model calls per episode version 1 may spend on api.assist hand-overs and api.ask together; later "
        "versions get less, down to none. 0: no hand-overs (only --max-asks questions); -1: as many as the "
        "recorded episodes of --demos needed",
    )
    parser.add_argument(
        "--help-shrink", type=float, default=0.5, help="budget of the next version = this x the most the best spent"
    )
    parser.add_argument(
        "--help-reasoning-effort", default=None, help="reasoning effort of hand-overs (default: the preset's)"
    )
    parser.add_argument(
        "--help-api-style",
        choices=("chat", "responses"),
        default=None,
        help="API surface of hand-overs (default: the preset's, the one direct drive uses)",
    )
    parser.add_argument(
        "--allow-model-substitution",
        action="store_true",
        help="accept replies produced by another model than the one requested (default: refuse them)",
    )
    parser.add_argument(
        "--substitution-wait",
        type=float,
        default=6 * 3600.0,
        help="seconds a call keeps waiting for the requested model to come back when the endpoint substitutes another",
    )
    parser.add_argument("--env-seed", type=int, default=0, help="RoboDojo layout seed directory")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--episode-timeout", type=float, default=600.0, help="wall-clock seconds per episode")
    parser.add_argument("--startup-timeout", type=float, default=900.0, help="seconds allowed for simulator start-up")
    return parser


def main(argv=None) -> None:
    """Run the loop."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Loop(args).run()


if __name__ == "__main__":
    main()

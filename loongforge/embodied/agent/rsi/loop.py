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
import tempfile
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Optional

from loongforge.embodied.agent.core.segmenter import SegmenterClient
from loongforge.embodied.agent.planners.llm import MODEL_PRESETS, LLMClient, LLMConfig, ModelSubstituted
from loongforge.embodied.agent.rsi import evolve, gate
from loongforge.embodied.agent.rsi.adapters import feedback_metadata, get_adapter
from loongforge.embodied.agent.rsi.attribute import VersionReport, collect
from loongforge.embodied.agent.rsi.split import format_layouts, make_split, parse_layouts

logger = logging.getLogger("loongforge.embodied.agent.rsi")


class AuditedLLMClient(LLMClient):
    """Record each RSI model request attempt, including gateway retries."""

    def __init__(self, config: LLMConfig, directory: Path) -> None:
        super().__init__(config)
        self.directory = directory

    def _call_with_retry(self, fn, request):
        def send(**payload):
            self.directory.mkdir(parents=True, exist_ok=True)
            attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=self.directory))
            (attempt / "request.json").write_text(json.dumps({
                "started_at": datetime.now(timezone.utc).isoformat(),
                "api_style": self.config.api_style,
                "payload": {key: value for key, value in payload.items() if key != "extra_body"},
            }, ensure_ascii=False), encoding="utf-8")
            started = time.monotonic()
            outcome = {"status": "interrupted"}
            self.served_model = None
            try:
                reply = fn(**payload)
                model = self.served_model if isinstance(reply, dict) else getattr(reply, "model", None)
                outcome.update(served_model=model, response_id=getattr(reply, "id", None))
                if not model:
                    raise ModelSubstituted("gateway response omitted the served model")
                self._check_served(model)
                outcome["status"] = "ok"
                return reply
            except ModelSubstituted as exc:
                outcome.update(status="model_rejected", served_model=self.served_model, reason=str(exc))
                raise
            except Exception as exc:
                outcome.update(status="error", error_type=type(exc).__name__,
                               status_code=getattr(exc, "status_code", None))
                raise
            finally:
                outcome["seconds"] = round(time.monotonic() - started, 3)
                (attempt / "outcome.json").write_text(json.dumps(outcome), encoding="utf-8")
                self._last_attempt = attempt

        return super()._call_with_retry(send, request)

    def chat(self, messages, tools=None):
        reply = super().chat(messages, tools)
        (self._last_attempt / "reply.json").write_text(json.dumps({
            "content": reply["content"], "tool_calls": reply["tool_calls"], "usage_cumulative": vars(self.usage),
        }, ensure_ascii=False), encoding="utf-8")
        return reply


class Loop:
    """State and steps of one RSI run."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.adapter = get_adapter(args.adapter)
        self.out = Path(args.out).resolve()
        self.split = make_split(args.dev, args.holdout)
        self.skill_library = None
        self.skill_cards: List[Dict[str, Any]] = []
        self.skill_uses: Dict[str, List[str]] = {}
        self.skill_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        self.skill_verify = parse_layouts(getattr(args, "skill_verify", ""))
        self.knowledge_verify = parse_layouts(getattr(args, "knowledge_verify", ""))
        self.until_knowledge = getattr(args, "until_knowledge", False)
        if self.until_knowledge:
            from loongforge.embodied.agent.rsi.knowledge import MIN_DEV_LAYOUTS

            if not self.knowledge_verify or len(self.split.dev) < MIN_DEV_LAYOUTS:
                raise SystemExit("--until-knowledge requires --knowledge-verify and at least ten development layouts")
            if not args.experience_dir:
                args.experience_dir = str(self.out / "experience")
        self.knowledge_target = getattr(args, "knowledge_transfer_task", None)
        self.knowledge_target_layouts = parse_layouts(getattr(args, "knowledge_transfer_layouts", ""))
        self.knowledge_min_rate = getattr(args, "knowledge_min_rate", 0.6)
        if not 0 < self.knowledge_min_rate <= 1:
            raise SystemExit("--knowledge-min-rate must be in (0, 1]")
        self.knowledge_transfer_rounds = getattr(args, "knowledge_transfer_rounds", 5)
        self.knowledge_transfer_rate = getattr(args, "knowledge_transfer_rate", 0.6)
        self.knowledge_reextract_from = getattr(args, "knowledge_reextract_from", None)
        self.knowledge_reverify_from = getattr(args, "knowledge_reverify_from", None)
        self.knowledge_verify_rounds = getattr(args, "knowledge_verify_rounds", 5)
        self.knowledge_verify_rate = getattr(args, "knowledge_verify_rate", 0.8)
        if self.knowledge_verify_rounds < 1 or not 0 < self.knowledge_verify_rate <= 1:
            raise SystemExit("--knowledge-verify-rounds must be >= 1 and --knowledge-verify-rate in (0, 1]")
        self.knowledge_history = None
        self.knowledge_prior_feedback = []
        if self.knowledge_transfer_rounds < 1 or not 0 < self.knowledge_transfer_rate <= 1:
            raise SystemExit("--knowledge-transfer-rounds must be >= 1 and --knowledge-transfer-rate in (0, 1]")
        self.knowledge_control = None  # learning curve of the knowledge-free target arm, shared by candidates
        if self.knowledge_verify and not self.knowledge_target:
            logger.warning("without --knowledge-transfer-task no knowledge can be published")
        if self.knowledge_target or self.knowledge_target_layouts:
            if (not self.knowledge_verify or not self.knowledge_target or self.knowledge_target == args.task
                    or len(self.knowledge_target_layouts) != 10):
                raise SystemExit("knowledge transfer requires --knowledge-verify, a different target and ten distinct target layouts")
        self.knowledge_library = None
        self.knowledge = []
        self.knowledge_uses = {}
        self.knowledge_usage = dict(self.skill_tokens)
        knowledge_dir = getattr(args, "knowledge_library", None)
        skill_dir = getattr(args, "skill_library", None)
        if self.skill_verify and (
            not skill_dir or len(self.skill_verify) != 5
            or set(self.skill_verify) & set(self.split.dev + self.split.holdout)
        ):
            raise SystemExit("error: --skill-verify requires --skill-library and exactly five independent layouts")
        if self.knowledge_verify and (not knowledge_dir or len(self.knowledge_verify) != 5 or
                set(self.knowledge_verify) & set(self.split.dev + self.split.holdout + self.skill_verify)):
            raise SystemExit("--knowledge-verify requires --knowledge-library and five fresh layouts")
        if knowledge_dir and (self.out / "knowledge_verification").exists():
            raise SystemExit("knowledge verification needs a fresh output directory")
        if (getattr(args, "experience_dir", None) or skill_dir or knowledge_dir or getattr(args, "audit_model_calls", False)) and any(
            (self.out / name).exists() for name in ("programs", "runs", "evolve", "best.py", "lineage.jsonl", "summary.json")
        ):
            raise SystemExit("error: runs using memory need a fresh --out; old results must not validate new source")
        if skill_dir:
            from loongforge.embodied.agent.rsi.skills import SkillLibrary, compatibility

            if args.skill_top_k < 0:
                raise SystemExit("error: --skill-top-k must be nonnegative")
            context = compatibility(self.adapter, args.depth, args.experience_context)
            self.skill_library = SkillLibrary(Path(skill_dir), context)
            self.skill_cards = self.skill_library.retrieve(
                f"{args.task}\n{self.adapter.recipe(args.task) or ''}", task=args.task,
                reserved=self.split.holdout + self.skill_verify + self.knowledge_verify, limit=args.skill_top_k,
            )
        if knowledge_dir:
            from loongforge.embodied.agent.rsi.knowledge import KnowledgeLibrary
            from loongforge.embodied.agent.rsi.skills import compatibility

            if args.knowledge_top_k < 0:
                raise SystemExit("error: --knowledge-top-k must be nonnegative")
            self.knowledge_library = KnowledgeLibrary(Path(knowledge_dir), compatibility(
                self.adapter, args.depth, args.experience_context,
            ))
            self.knowledge = self.knowledge_library.retrieve(
                f"{args.task}\n{self.adapter.recipe(args.task) or ''}", args.task,
                self.split.holdout + self.skill_verify + self.knowledge_verify, args.knowledge_top_k,
            )
        for name in ("programs", "runs", "evolve"):
            (self.out / name).mkdir(parents=True, exist_ok=True)
        if getattr(args, "audit_model_calls", False):
            manifest = vars(args).copy()
            manifest["task_recipe"] = self.adapter.recipe(args.task) is not None
            (self.out / "config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        preset = dict(MODEL_PRESETS.get(args.preset or "", {}))
        model = args.model or preset.get("model")
        if not model:
            raise SystemExit("error: --model is required unless --preset is specified")
        self.llm_config = LLMConfig(
            model=model,
            base_url=args.base_url,
            api_key=os.environ.get(args.api_key_env),
            api_style=getattr(args, "api_style", None) or preset.get("api_style", "chat"),
            reasoning_effort=args.reasoning_effort or preset.get("reasoning_effort"),
            stream=True,  # writing a program takes minutes; see LLMConfig.stream
            require_served_model=not args.allow_model_substitution,
            substitution_wait_s=args.substitution_wait,
        )
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        self.served: set = set()  # models that really answered (program writing and run-time help)
        self.experience = None
        self._experience_contract = None
        self._experience_sources: Dict[int, str] = {}
        self._experience_records: List[str] = []
        self._exposure: Dict[str, List[int]] = {}
        self._agent_root = Path(__file__).resolve().parents[1]
        if getattr(args, "experience_dir", None):
            # Optional and import-light: the normal RSI path never opens a memory store.
            from loongforge.embodied.agent.rsi.experience import ExperienceStore, contract_digest

            self._experience_contract = contract_digest(self._agent_root)
            context = {
                "embodiment": "robodojo",
                "suite": args.suite,
                "task": args.task,
                "depth": args.depth,
                "env_seed": args.env_seed,
                "episode_timeout": args.episode_timeout,
                "model": model,
                "help_mode": args.max_help != 0,
                "max_asks": args.max_asks,
                "deployment": getattr(args, "experience_context", "local-unversioned"),
                "robodojo_root": os.environ.get("ROBODOJO_ROOT", ""),
                "agent_contract_sha256": self._experience_contract,
            }
            self.experience = ExperienceStore(Path(args.experience_dir), context, self.split.dev, self.split.holdout)
            (self.out / "experience_context.json").write_text(json.dumps(context, indent=2))
        self.demos = []
        if args.demos:
            demos = self.adapter.load_demos(Path(args.demos), args.suite, args.task)
            if self.experience is not None or self.skill_library is not None or self.knowledge_library is not None:
                # Keep holdout layouts out of the program writer's demonstrations.
                demos = [demo for demo in demos if demo.layout in self.split.dev]
            self.demos = self.adapter.select_demos(demos, args.max_demos)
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
        if self.experience is not None:
            from loongforge.embodied.agent.rsi.experience import source_digest

            self._check_experience_contract()
            frozen_source = self.program_path(version).read_text()
            frozen_hash = source_digest(frozen_source)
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
        if self.experience is not None:
            self._check_experience_contract()
            if source_digest(self.program_path(version).read_text()) != frozen_hash:
                raise RuntimeError("program source changed during evaluation; evidence is invalid")
            self._experience_sources[version] = frozen_source
        return report

    def _run_episodes(
        self, program: Path, layouts: List[int], run_out: Path, attempt: int, cap: int = 0, *,
        no_help: bool = False, device_id: Optional[int] = None, task: Optional[str] = None,
    ) -> None:
        run_out.mkdir(parents=True, exist_ok=True)
        task = task or self.args.task
        execution = self.adapter.execution(task)
        command = [
            sys.executable, "-u", "-m", "loongforge.embodied.agent.run",
            "--mode", "program", "--program", str(program),
            "--embodiment", execution.embodiment, "--suite", self.args.suite, "--tasks", task,
            "--episodes", format_layouts(layouts), "--env-seed", str(self.args.env_seed),
            "--device-id", str(self.args.device_id if device_id is None else device_id),
            "--program-timeout", str(self.args.episode_timeout), "--out", str(run_out),
            *execution.extra_args,
        ]  # fmt: skip
        if self.args.depth:
            command.append("--depth")
        calls = 0 if no_help else (cap if self.help_mode else self.args.max_asks)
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
        env = os.environ.copy()
        if calls == 0:
            env.pop(self.args.api_key_env, None)
        with open(run_out / f"run{attempt}.log", "w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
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
        llm = self._model_client(f"program_v{version:03d}")
        best_source = self.program_path(best_version).read_text() if best_version else None
        optional = {}
        if self.experience is not None:
            from loongforge.embodied.agent.rsi.experience import entry_exposure, merge_exposure, prompt_context

            self._check_experience_contract()
            entries = self.experience.retrieve(
                limit=self.args.experience_top_k, exclude_source=best_source, reserved=self.skill_verify + self.knowledge_verify,
            )
            optional["experience_text"] = prompt_context(entries)
            self._exposure = merge_exposure(self._exposure, *(entry_exposure(entry) for entry in entries))
        if self.knowledge:
            from loongforge.embodied.agent.rsi.experience import merge_exposure
            from loongforge.embodied.agent.rsi.knowledge import review_feedback_context

            self._exposure = merge_exposure(self._exposure, *(entry["exposure"] for entry in self.knowledge))
            optional["knowledge"] = self.knowledge
            if best_version is not None:
                review_note = review_feedback_context(
                    self.knowledge_uses.get(str(best_version)), self.knowledge, best_version
                )
                if review_note:
                    optional["experience_text"] = optional.get("experience_text", "") + review_note
        if self.skill_cards:
            from loongforge.embodied.agent.rsi.experience import merge_exposure

            self._exposure = merge_exposure(self._exposure, *(entry["exposure"] for entry in self.skill_cards))
            optional["skill_cards"] = self.skill_cards
            if best_version is not None:
                driver = self.out / "evolve" / f"v{best_version:03d}_driver.py"
                if driver.exists():
                    best_source = driver.read_text()
        proposal = evolve.propose(
            llm, self.args.task, best_version, best_source, best_report, rejected,
            with_images=not self.args.no_images, depth=self.args.depth, max_asks=self.args.max_asks,
            demos=self.demos, help_mode=self.help_mode, max_help=self.caps.get(version, 0),
            best_cap=self.caps.get(best_version) if best_version else None, adapter=self.adapter, **optional,
        )  # fmt: skip
        self.program_path(version).write_text(proposal.source)
        if getattr(self.args, "audit_model_calls", False):
            stage = self.out / "model_calls" / f"program_v{version:03d}"
            stage.mkdir(parents=True, exist_ok=True)
            (stage / "injections.json").write_text(json.dumps({
                "experience_ids_shown": [entry["id"] for entry in entries if entry["id"] in optional["experience_text"]]
                if self.experience is not None else [],
                "skills_retrieved": [entry["id"] for entry in self.skill_cards],
                "skills_bundled": proposal.skill_ids,
                "knowledge_retrieved": [entry["id"] for entry in self.knowledge],
                "knowledge_shown": proposal.knowledge_ids,
            }, indent=2), encoding="utf-8")
        if proposal.knowledge_ids:
            self.knowledge_uses[str(version)] = {"shown": proposal.knowledge_ids}
        if proposal.driver is not None:
            (self.out / "evolve" / f"v{version:03d}_driver.py").write_text(proposal.driver)
            self.skill_uses[str(version)] = proposal.skill_ids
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

    def _model_client(self, stage: str) -> LLMClient:
        if getattr(self.args, "audit_model_calls", False):
            return AuditedLLMClient(self.llm_config, self.out / "model_calls" / stage)
        return LLMClient(self.llm_config)

    def _record_artifact(self, kind: str, path: Path, **metadata: Any) -> None:
        entry = {"kind": kind, "path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest(), **metadata}
        with (self.out / "artifacts.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _check_experience_contract(self) -> None:
        from loongforge.embodied.agent.rsi.experience import contract_digest

        if contract_digest(self._agent_root) != self._experience_contract:
            raise RuntimeError("agent policy/evaluator contract changed during the experience run")

    def _archive_experience(self, version: int, report: VersionReport, plan: str, decision: gate.Decision) -> None:
        if self.experience is None:
            return
        self._check_experience_contract()
        entry = self.experience.record(
            self._experience_sources[version],
            report,
            plan=plan,
            accepted=decision.accept,
            reason=decision.reason,
            help_cap=self.caps[version],
            exposure=self._exposure,
        )
        self._experience_records.append(entry["id"])
        self._record_artifact("experience", self.experience.directory / f"{entry['id']}.json",
                              id=entry["id"], version=version, status=entry["status"], accepted=decision.accept)

    def _proposal(self, stage, task, directory, **options):
        directory.mkdir(parents=True, exist_ok=True)
        client = self._model_client(stage)
        before = {key: getattr(client.usage, key) for key in self.skill_tokens}
        try:
            proposal = evolve.propose(
                client, task, adapter=self.adapter, depth=self.args.depth, max_llm_retries=1, retry_wait_s=0, **options,
            )
        finally:
            for key in self.skill_tokens:
                usage = self.knowledge_usage if stage.startswith("knowledge_") else self.skill_tokens
                usage[key] += getattr(client.usage, key) - before[key]
            if getattr(client, "served_model", None):
                self.served.add(client.served_model)
        (directory / "prompt.txt").write_text(proposal.prompt_text)
        (directory / "reply.txt").write_text(proposal.reply_text)
        return proposal

    def _knowledge_arm(self, out: Path, knowledge: Optional[List[Dict[str, Any]]] = None) -> tuple:
        """Develop the transfer target from scratch like a normal RSI run, optionally shown ``knowledge``.

        Both arms use the same target layouts, round budget and accept/rollback gate, with no runtime model
        help, no memory and no seed program. Returns the arm and its summary.
        """
        if out.exists():
            raise ValueError(f"target arm directory already exists: {out}")
        args = argparse.Namespace(**vars(self.args))
        vars(args).update(
            task=self.knowledge_target, out=str(out), dev=format_layouts(self.knowledge_target_layouts), holdout="",
            rounds=self.knowledge_transfer_rounds, stop_rate=None, stop_score=None, seed_program=None, demos=None, max_help=0, max_asks=0,
            holdout_first=False, until_knowledge=False, experience_dir=None, skill_library=None, skill_verify="",
            knowledge_library=None, knowledge_verify="", knowledge_transfer_task=None, knowledge_transfer_layouts="",
            knowledge_reextract_from=None, knowledge_reverify_from=None,
        )
        arm = Loop(args)
        arm.knowledge = [dict(entry, exposure={}) for entry in knowledge or []]
        try:
            summary = arm.run()
        except SystemExit as exc:
            raise ValueError(f"target development stopped: {exc}") from None
        finally:
            for key in self.knowledge_usage:
                self.knowledge_usage[key] += arm.tokens[key] + arm.knowledge_usage[key]
            self.served.update(arm.served)
        return arm, summary

    def _blind_eval(self, directory, task, layouts, source):
        directory.mkdir(parents=True, exist_ok=True)
        program = directory / "verify.py"
        program.write_text(source)
        for attempt in range(2):
            self._run_episodes(
                program, layouts, directory, attempt, no_help=True, **({"task": task} if task != self.args.task else {}),
                device_id=self.args.skill_verifier_device_id,
            )
            report = collect(directory, self.args.suite, task, layouts)
            if program.read_text() != source:
                raise ValueError("verification source changed during evaluation")
            for episode in report.valid:
                if (episode.help_calls or episode.record.get("program_sha") != sha256(source.encode()).hexdigest()[:12]
                        or (episode.directory / "program.py").read_text() != source):
                    raise ValueError("invalid model-free program evidence")
            if not report.invalid_layouts:
                break
        return report

    def _discover_skill(self, version: int, report: VersionReport) -> dict:
        from loongforge.embodied.agent.rsi import skills
        from loongforge.embodied.agent.rsi.experience import report_problem, source_digest

        args = self.args
        if report_problem(report, self.split.dev) or not report.successes:
            return {"status": "skipped", "reason": "insufficient development evidence"}
        source = self.program_path(version).read_text()
        if any(ep.record.get("program_sha") != source_digest(source)[:12] for ep in report.valid):
            return {"status": "skipped", "reason": "development program hash mismatch"}
        directory = self.out / "skill_verification"
        directory.mkdir()
        llm = self._model_client("skill_discovery")
        before = {key: getattr(llm.usage, key) for key in self.skill_tokens}
        try:
            card = skills.discover(llm, args.task, source, report, self.adapter.api_doc(
                depth=args.depth, max_asks=0, max_help=0,
            ))
            if card is None:
                return {"status": "skipped", "reason": "no portable subskill proposed"}
            proposal_path = directory / "proposal.json"
            proposal_path.write_text(json.dumps(card, ensure_ascii=False, indent=2))
            self._record_artifact("skill_candidate", proposal_path, id=card["id"], version=version)
        except (evolve.EvolveError, evolve.LLMError, ValueError, TypeError, KeyError, SyntaxError, OSError) as exc:
            logger.warning("skill proposal failed: %s", exc)
            return {"status": "proposal_failed", "reason": str(exc)}
        finally:
            for key in self.skill_tokens:
                self.skill_tokens[key] += getattr(llm.usage, key) - before[key]
            if getattr(llm, "served_model", None):
                self.served.add(llm.served_model)

        attempts = []
        feedback = {}
        for attempt in range(1, 3):
            evidence_dir = directory if attempt == 1 else directory / "attempt2"
            result = {"id": card["id"], "name": card["name"], "evidence_dir": str(evidence_dir)}
            try:
                verification = self._proposal(
                    f"skill_verifier_{attempt}", args.task, evidence_dir, skill_cards=[card], verify_skill=True,
                    with_images=attempt > 1 and not args.no_images, **feedback,
                )
                evidence = self._blind_eval(evidence_dir, args.task, self.skill_verify, verification.source)
                result["evidence"] = evidence.to_dict()
                assessment = skills.verification_assessment(evidence, self.skill_verify, verification.source, card["id"])
                result.update(status=assessment["verdict"], assessment=assessment, reason=assessment["reason"])
            except (evolve.EvolveError, evolve.LLMError) as exc:
                result.update(status="proposal_failed", reason=str(exc))
            except (OSError, ValueError, TypeError, KeyError, SyntaxError) as exc:
                result.update(status="void", reason=str(exc))
            attempt_report = evidence_dir / "attempt_report.json"
            attempt_report.write_text(json.dumps(result, indent=2, ensure_ascii=False))
            shutil.copyfile(attempt_report, evidence_dir / "verification_report.json")
            self._record_artifact("skill_verification", attempt_report, id=card["id"], attempt=attempt, status=result["status"])
            attempts.append({"attempt": attempt, **result})
            if result["status"] not in ("verified", "refuted"):
                break
            if result["status"] == "verified" and assessment["skill"]["disposition"] == "sound":
                break
            feedback = {
                "best_version": 1, "best_source": verification.driver, "best_report": evidence,
                "experience_text": "\n\n=== VERIFICATION FEEDBACK ===\n" + json.dumps({
                    "reason": result["reason"],
                    "layouts": [{"layout": ep.layout, "skill_calls": ep.record.get("skill_calls", []),
                                 "stdout": ep.stdout[-4000:]} for ep in evidence.episodes],
                }, ensure_ascii=False),
            }
        result["attempts"] = attempts
        if result["status"] != "verified":
            return result
        if result["assessment"]["skill"]["disposition"] != "sound":
            result["publication"] = "skipped"
            return result
        logger.info("skill %s verification: %s", card["name"], evidence.headline())
        exposure = {args.task: set(self.split.dev + self.skill_verify)}
        for task, layouts in self._exposure.items():
            exposure.setdefault(task, set()).update(layouts)
        for entry in self.skill_cards:
            for task, layouts in entry["exposure"].items():
                exposure.setdefault(task, set()).update(layouts)
        try:
            published = self.skill_library.publish(
                card, evidence, self.skill_verify, verification.source,
                origin={"task": args.task, "suite": args.suite, "env_seed": args.env_seed, "version": version,
                        "program_sha256": source_digest(source), "evidence_dir": str(evidence_dir)},
                exposure={task: sorted(layouts) for task, layouts in exposure.items()},
            )
        except (OSError, ValueError, TypeError, KeyError, SyntaxError) as exc:
            return {**result, "status": "void", "reason": f"skill publication failed: {exc}"}
        card_bytes = json.dumps(published, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        card_path = self.skill_library.directory / f"{sha256(card_bytes).hexdigest()}.json"
        self._record_artifact("skill", card_path, id=card["id"], version=version, evidence_dir=str(evidence_dir),
                              source_program_sha256=published["origin"]["program_sha256"])
        return {**result, "status": "published"}

    def _decide(self, best: Optional[VersionReport], candidate: VersionReport) -> gate.Decision:
        if self.experience is not None or self.skill_library is not None or self.knowledge_library is not None:
            from loongforge.embodied.agent.rsi.experience import report_problem

            problem = report_problem(candidate, self.split.dev)
            if problem:
                return gate.Decision(False, f"incomplete/invalid development evidence: {problem}")
        return gate.decide(best, candidate)

    def _review_knowledge(self, version, report):
        from loongforge.embodied.agent.rsi.knowledge import review

        entry = self.knowledge_uses.get(str(version))
        if entry:
            entries = [k for k in self.knowledge if k["id"] in entry["shown"]]
            entry.update(review(self, self.args.task, entries, self.program_path(version).read_text(),
                                report, self.out / "knowledge_reviews" / f"v{version:03d}"))
            (self.out / "knowledge_report.json").write_text(json.dumps(self.knowledge_uses, indent=2))

    def _discover_knowledge(self, version, report, cycle=None):
        from loongforge.embodied.agent.rsi.knowledge import discover

        root = self.out / "knowledge_verification"
        if cycle is not None:
            root = root / f"cycle_{cycle:04d}"
        try:
            results = discover(self, version, report, root=root)
        except (ValueError, TypeError, OSError, evolve.EvolveError, evolve.LLMError) as exc:
            results = [{"status": "void", "reason": str(exc)}]
        if cycle is not None:
            entry = {"cycle": cycle, "best_version": version, "directory": str(root), "results": results}
            with (self.out / "knowledge_cycles.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return results

    def _reached_stop(self, report) -> bool:
        """Whether every dev layout was judged without the model and --stop-rate or --stop-score is met."""
        rate, score = getattr(self.args, "stop_rate", None), getattr(self.args, "stop_score", None)
        if (rate is None and score is None) or len(report.valid) != len(self.split.dev) or report.max_help:
            return False
        return bool((rate is not None and report.successes / len(self.split.dev) >= rate)
                    or (score is not None and report.mean_score >= score))

    # ---- driver ----

    def _load_completed_source(self, source_arg: str):
        """Validate and load the best program and evidence of a completed source run."""
        source_out = Path(source_arg).expanduser().resolve()
        try:
            prior_summary = json.loads((source_out / "summary.json").read_text(encoding="utf-8"))
            source_history = (source_out / "lineage.jsonl").read_text(encoding="utf-8")
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot load completed source run: {exc}") from None
        if prior_summary.get("task") != self.args.task or prior_summary.get("dev_layouts") != self.split.dev:
            raise SystemExit("completed source run task and development layouts must match the current arguments")
        version = prior_summary.get("best_version")
        if not isinstance(version, int) or version < 1:
            raise SystemExit("completed source run has no valid best_version")
        source_program = source_out / "programs" / f"v{version:03d}.py"
        if not source_program.is_file():
            raise SystemExit(f"best program is missing: {source_program}")
        for line in source_history.splitlines():
            try:
                json.loads(line)
            except json.JSONDecodeError:
                raise SystemExit("completed source lineage contains a corrupt record") from None
        lineage_entry = next(
            (json.loads(line) for line in reversed(source_history.splitlines())
             if json.loads(line).get("version") == version),
            None,
        )
        if not lineage_entry or not lineage_entry.get("accepted"):
            raise SystemExit("best version is not accepted in source lineage")

        from loongforge.embodied.agent.rsi.knowledge import report_problem

        report = collect(source_out / "runs" / f"v{version:03d}", self.args.suite, self.args.task, self.split.dev, version)
        problem = report_problem(report, self.split.dev)
        if problem:
            raise SystemExit(f"best source evidence is incomplete: {problem}")
        source_text = source_program.read_text(encoding="utf-8")
        if any(
            episode.record.get("program_sha") != sha256(source_text.encode()).hexdigest()[:12]
            or not episode.directory
            or not (episode.directory / "program.py").is_file()
            or (episode.directory / "program.py").read_text(encoding="utf-8") != source_text
            for episode in report.valid
        ):
            raise SystemExit("best source evidence does not match its program")

        shutil.copyfile(source_program, self.program_path(version))
        (self.out / "best.py").write_text(source_text, encoding="utf-8")
        (self.out / "lineage.jsonl").write_text(source_history, encoding="utf-8")
        return source_out, version, source_text, report

    def _run_knowledge_reextract(self) -> Dict[str, Any]:
        source_out, version, source_text, report = self._load_completed_source(self.knowledge_reextract_from)
        prior_root = source_out / "knowledge_verification"
        self.knowledge_prior_feedback = []
        for report_path in sorted(prior_root.glob("candidate_*/verification_report.json")):
            try:
                item = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            attempts = []
            for attempt in item.get("attempts", []):
                evidence = attempt.get("report", {})
                attempts.append({
                    "grade": (attempt.get("feedback") or {}).get("grade"),
                    "reason": (attempt.get("feedback") or {}).get("reason", "")[:800],
                    "successes": evidence.get("successes"),
                    "judged": evidence.get("judged"),
                    "mean_score": evidence.get("mean_score"),
                })
            self.knowledge_prior_feedback.append({
                "candidate": report_path.parent.name,
                "status": item.get("status"),
                "reason": (item.get("reason") or "")[:800],
                "attempts": attempts,
            })

        discovery = self._discover_knowledge(version, report)
        summary = {
            **feedback_metadata(self.adapter, self.args.task, self.split),
            "model": self.llm_config.model,
            "api_style": self.llm_config.api_style,
            "dev_layouts": self.split.dev,
            "best_version": version,
            "best_dev": report.to_dict(),
            "source_run": str(source_out),
            "knowledge": {
                "discovery": discovery,
                "prior_candidate_feedback": self.knowledge_prior_feedback,
                "usage": self.knowledge_usage,
            },
            "llm": self.tokens,
            "served_models": sorted(self.served),
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("knowledge re-extraction done from %s v%03d", source_out, version)
        return summary

    def _run_knowledge_reverify(self) -> Dict[str, Any]:
        """Re-run candidate verification for a completed source run without repeating development or extraction."""
        from loongforge.embodied.agent.rsi import knowledge as knowledge_mod

        source_out, version, source_text, report = self._load_completed_source(self.knowledge_reverify_from)
        root = self.out / "knowledge_verification"
        root.mkdir(parents=True, exist_ok=True)
        prior_root = source_out / "knowledge_verification"
        prior_gate = prior_root / "extraction_gate.json"
        if prior_gate.is_file():
            shutil.copyfile(prior_gate, root / "extraction_gate.json")
        results = []
        for candidate_path in sorted(prior_root.glob("candidate_*/candidate.json")):
            try:
                item = json.loads(candidate_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("skip unreadable candidate %s: %s", candidate_path, exc)
                continue
            folder = root / candidate_path.parent.name
            folder.mkdir(parents=True, exist_ok=True)
            knowledge_mod._save(folder / "candidate.md", knowledge_mod.body(item))
            knowledge_mod._save(folder / "candidate.json", knowledge_mod._json(item))
            result = {"status": "void", "attempts": [], "id": item["id"]}
            results.append(result)
            mode = "process_score" if knowledge_mod.is_subskill(item) else "whole_task"
            knowledge_mod.verify_candidate(
                self,
                item,
                folder,
                result,
                task=self.args.task,
                layouts=self.knowledge_verify,
                source=source_text,
                version=version,
                report=report,
                mode=mode,
                milestone_score=item.get("milestone_score") if mode == "process_score" else None,
                index=len(results),
            )
            logger.info("re-verified %s: %s", candidate_path.parent.name, result.get("status"))
            if self.until_knowledge and result.get("status") == "published":
                break
        summary = {
            **feedback_metadata(self.adapter, self.args.task, self.split),
            "model": self.llm_config.model,
            "api_style": self.llm_config.api_style,
            "dev_layouts": self.split.dev,
            "best_version": version,
            "best_dev": report.to_dict(),
            "source_run": str(source_out),
            "knowledge": {
                "discovery": results,
                "usage": self.knowledge_usage,
            },
            "llm": self.tokens,
            "served_models": sorted(self.served),
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("knowledge re-verification done from %s v%03d", source_out, version)
        return summary

    def run(self) -> Dict[str, Any]:
        args = self.args
        if not SegmenterClient().healthy():
            raise SystemExit("error: the SAM3 service is not reachable; start services/sam3_server.py first")
        if self.knowledge_reextract_from:
            if not self.knowledge_verify or self.knowledge_library is None or self.knowledge_target is None:
                raise SystemExit("knowledge re-extraction requires --knowledge-verify, --knowledge-library, and --knowledge-transfer-task")
            return self._run_knowledge_reextract()
        if self.knowledge_reverify_from:
            if not self.knowledge_verify or self.knowledge_library is None or self.knowledge_target is None:
                raise SystemExit("knowledge re-verification requires --knowledge-verify, --knowledge-library, and --knowledge-transfer-task")
            return self._run_knowledge_reverify()
        started = time.time()

        version = 1
        self.caps[version] = self.first_cap if self.help_mode else 0
        if args.seed_program:
            shutil.copyfile(args.seed_program, self.program_path(version))
            plan = f"seed program {args.seed_program}"
        else:
            plan = self.write_version(version, None, None, [])
        best_report = self.evaluate(version, self.split.dev)
        self._review_knowledge(version, best_report)
        best_version = version
        if self.experience is not None or self.skill_library is not None or self.knowledge_library is not None:
            baseline = self._decide(None, best_report)
            self._archive_experience(version, best_report, plan, baseline)
            if not baseline.accept:
                self.record(
                    {
                        "version": version,
                        "round": 0,
                        "accepted": False,
                        "reason": baseline.reason,
                        "dev": best_report.to_dict(),
                    }
                )
                raise SystemExit(f"error: baseline cannot be promoted: {baseline.reason}")
        self._promote(best_version)
        self.record(
            {"version": version, "round": 0, "parent": None, "plan": plan, "accepted": True,
             "reason": "baseline", "help_cap": self.caps[version], "dev": best_report.to_dict()}
        )  # fmt: skip
        logger.info("v%03d baseline: %s", version, best_report.headline())

        rejected: List[evolve.Attempt] = []
        rounds_done = 0
        discovery = None
        while self.until_knowledge or rounds_done < args.rounds:
            round_index = rounds_done + 1
            if self.until_knowledge:
                discovery = self._discover_knowledge(best_version, best_report, cycle=round_index)
                if any(item["status"] == "published" for item in discovery):
                    break
                logger.info("knowledge cycle %d: %s; continuing development", round_index,
                            [item["status"] for item in discovery])
            elif best_report.valid and best_report.successes == len(self.split.dev) and best_report.max_help == 0:
                logger.info("every dev layout succeeds without the model; stopping before round %d", round_index)
                break
            elif self._reached_stop(best_report):
                logger.info("v%03d reached the stop target (%s); stopping before round %d",
                            best_version, best_report.headline(), round_index)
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
            except (evolve.EvolveError, evolve.LLMError) as exc:
                if not self.until_knowledge and not isinstance(exc, evolve.EvolveError):
                    raise
                logger.error("round %d: no new version (%s)", round_index, exc)
                self.record({"version": version, "round": round_index, "parent": best_version, "error": str(exc)})
                version -= 1
                if self.until_knowledge:
                    rounds_done = round_index
                    time.sleep(30)
                    continue
                break
            report = self.evaluate(version, self.split.dev)
            self._review_knowledge(version, report)
            decision = self._decide(best_report, report)
            self._archive_experience(version, report, plan, decision)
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
            "api_style": self.llm_config.api_style,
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
        if self.experience is not None:
            summary["experience"] = {
                "directory": str(self.experience.directory),
                "run_id": self.experience.run_id,
                "records": self._experience_records,
                "context": self.experience.context,
            }
        if self.skill_library is not None:
            summary["skills"] = {
                "retrieved": [{"id": card["id"], "name": card["name"], "origin": card["origin"]} for card in self.skill_cards],
                "bundled_by_version": self.skill_uses,
            }
            if self.skill_verify:
                summary["skills"]["discovery"] = self._discover_skill(best_version, best_report)
                summary["skills"]["llm"] = self.skill_tokens
                (self.out / "skill_verification").mkdir(exist_ok=True)
                (self.out / "skill_verification" / "verification_report.json").write_text(
                    json.dumps(summary["skills"]["discovery"], indent=2, ensure_ascii=False)
                )
                summary["served_models"] = sorted(self.served)
        if self.knowledge_library is not None:
            summary["knowledge"] = {
                "retrieved": [{key: entry[key] for key in ("id", "topic", "name", "origin")} for entry in self.knowledge],
                "reported_by_version": self.knowledge_uses,
                "usage": self.knowledge_usage,
            }
            if self.knowledge_verify:
                if discovery is None:
                    discovery = self._discover_knowledge(best_version, best_report)
                summary["knowledge"]["discovery"] = discovery
                summary["served_models"] = sorted(self.served)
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
    parser.add_argument("--stop-rate", type=float, default=None,
                        help="stop before --rounds once the best version succeeds on this fraction of dev layouts")
    parser.add_argument("--stop-score", type=float, default=None,
                        help="stop before --rounds once the best version reaches this mean dev score")
    parser.add_argument(
        "--holdout-first", action="store_true", help="also score version 1 on the holdout layouts, for comparison"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--skill-library", help="shared directory of verified program helpers")
    parser.add_argument("--skill-top-k", type=int, default=3, help="maximum related helpers per proposal, 0 disables retrieval")
    parser.add_argument(
        "--skill-verify", default="", help="five independent layouts for whole-task skill verification"
    )
    parser.add_argument("--until-knowledge", action="store_true",
                        help="override --rounds and continue development until a knowledge card is published")
    parser.add_argument("--knowledge-min-rate", type=float, default=0.6,
                        help="minimum success fraction over at least ten distinct development layouts")
    parser.add_argument("--knowledge-reextract-from", help="re-extract knowledge from a completed source run without repeating program development")
    parser.add_argument("--knowledge-transfer-task", help="related target task for paired knowledge evaluation")
    parser.add_argument("--knowledge-transfer-layouts", default="", help="ten fresh target layouts shared by both arms")
    parser.add_argument("--knowledge-transfer-rounds", type=int, default=5,
                        help="improvement rounds of each iterative target arm for whole-task knowledge")
    parser.add_argument("--knowledge-transfer-rate", type=float, default=0.6,
                        help="target success rate whole-task knowledge must help reach in fewer rounds")
    parser.add_argument("--knowledge-verify", default="", help="five independent source layouts for knowledge reproduction")
    parser.add_argument("--knowledge-verify-rounds", type=int, default=5,
                        help="iterative verification rounds allowed per knowledge candidate on the verify layouts")
    parser.add_argument("--knowledge-verify-rate", type=float, default=0.8,
                        help="success rate on the verify layouts a candidate must reach within those rounds")
    parser.add_argument("--knowledge-reverify-from",
                        help="re-verify the candidates of a completed source run with the current verification logic")
    parser.add_argument(
        "--skill-verifier-device-id", type=int, default=None,
        help="GPU/device for the independent verifier, separate from task evaluation when available",
    )
    parser.add_argument(
        "--experience-dir",
        default=None,
        help="opt in to persistent development-only experience; default: off (no memory IO)",
    )
    parser.add_argument("--experience-top-k", type=int, default=3, help="maximum archived programs shown per proposal")
    parser.add_argument(
        "--experience-context",
        default="local-unversioned",
        help="deployment/calibration label; change it after external simulator, robot or perception changes",
    )
    parser.add_argument("--knowledge-library", help="independent topic-based knowledge library")
    parser.add_argument("--knowledge-top-k", type=int, default=3, help="maximum knowledge shown per proposal")
    parser.add_argument("--seed-program", default=None, help="start from this program instead of a model-written v1")
    parser.add_argument("--preset", choices=sorted(MODEL_PRESETS), default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-style", choices=("chat", "responses"), default=None,
                        help="API surface for program, skill and knowledge generation (default: the preset's)")
    parser.add_argument("--audit-model-calls", action="store_true",
                        help="save model request payloads and outcomes by RSI stage under --out/model_calls")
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

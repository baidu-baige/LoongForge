# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ask a model for the next version of a task program, given the best one and how it failed."""

from __future__ import annotations

import ast
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from loongforge.embodied.agent.planners.llm import LLMClient, LLMError, image_part, text_part
from loongforge.embodied.agent.rsi.adapters import TaskAdapter, get_adapter
from loongforge.embodied.agent.rsi.demos import Demo, demos_text
from loongforge.embodied.agent.rsi.attribute import VersionReport, failure_frames, feedback_text

logger = logging.getLogger("loongforge.embodied.agent.rsi")

ALLOWED_IMPORTS = ("math", "numpy", "time")
ENVIRONMENT_FILE = Path(__file__).resolve().parents[1] / "embodiments" / "robodojo" / "environment.md"

SYSTEM_PROMPT = """You write and improve a Python program that controls a dual-arm robot to complete one manipulation task.

The program runs by itself, no model plans its motions: it looks at the scene through the API, decides and moves by itself{ask_clause}. It is run on several layouts of the task (object positions, sizes and colours differ between layouts) and must also work on layouts nobody has seen, so never hard-code object positions; measure them with the API at run time.

## PROGRAM API

{api_doc}
Per-dimension bounds of `api.move`: {bounds}.

## ENVIRONMENT

{environment}

## TASK `{task}`

{task_text}

## REFUSED MOVES

The planner refuses a target it cannot reach in one move, and the robot stays where it is. A refused `api.move` costs no env steps, so the program can afford to try alternatives: a shorter step towards the target, another height, travelling first and turning the tool afterwards, a waypoint nearer to the arm's own side, the other arm. Which of these work differs from task to task: read it off the recorded episodes and the logs (what was refused, and what was accepted right after it) and build that into the program's motion helpers. Count the refusals of each sub-goal and print them, and decide per sub-goal how many alternatives are worth trying before {refusal_fallback}. When the logs show many refusals at the same place, change how the program gets there instead of retrying more.

## HOW A VERSION IS JUDGED

{judging} You only see the program's printed output, its error if it raised, and a few camera frames, so make the program print what it measures, what it decides and the result of each motion.

## REPLY FORMAT

First a section starting with `PLAN:` of at most 6 short lines: what went wrong and what this version changes. Then the complete program file in a single ```python fenced block. The file must define `def run(api):`, may import only {imports}, and must be complete (no placeholders, no references to earlier versions)."""


class EvolveError(RuntimeError):
    """No usable program came back from the model."""


@dataclass
class Attempt:
    """A candidate that was rolled back since the current best was accepted."""

    version: int
    plan: str
    report: VersionReport
    reason: str


@dataclass
class Proposal:
    """A new program version and how it was produced."""

    source: str
    plan: str
    prompt_text: str
    reply_text: str
    usage: Dict[str, int] = field(default_factory=dict)
    driver: Optional[str] = None
    skill_ids: List[str] = field(default_factory=list)
    knowledge_ids: List[str] = field(default_factory=list)
    knowledge_feedback: Dict[str, Any] = field(default_factory=dict)


JUDGING = (
    "Each version is run once on every development layout. It replaces the current best program only if it is "
    "measurably better (more layouts succeed, or as many with a higher score); otherwise, ties included, it is "
    "rolled back and you are shown what happened."
)
JUDGING_WITH_HELP = (
    "Each version is run once on every development layout. It replaces the current best program only if it is "
    "measurably better, in this order: more layouts succeed; or as many succeed with a higher score; or the same "
    "result with clearly fewer model calls at run time; or all of that equal with clearly fewer refused moves. "
    "Otherwise, ties included, it is rolled back and you are shown what happened. A version that saves model "
    "calls but loses a layout is rolled back too."
)
HELP_CLAUSE = (
    ", and where it cannot do so yet it may call a vision-language model at run time: `api.ask` for a question "
    "and `api.assist` to hand the robot over for one sub-goal. That help is being taken away step by step: this "
    "version may spend {max_help} model calls per episode, every accepted version lowers the budget of the next "
    "one, and the last version gets none. So each version has to do by itself more of what the model did for the "
    "previous one, and hand over only what it cannot do yet"
)
NO_HELP_CLAUSE = (
    ". Earlier versions could hand sub-goals to a vision-language model at run time; this version gets no model "
    "at all (`api.ask` and `api.assist` are gone), so everything the model did must now be program code"
)
ASK_CLAUSE = (
    ", and may put up to {max_asks} questions per episode to a vision-language model (`api.ask`) at the few "
    "points where it needs eyes"
)
OBSERVATION_NOTE = {
    False: "Observation is RGB only (the benchmark's official setting): three colour cameras and the arm state, "
    "no depth image.",
    True: "Observation is RGB-D: three colour cameras with metric depth, and the arm state.",
}


def system_prompt(
    task: str,
    instruction: Optional[str] = None,
    *,
    adapter: Optional[TaskAdapter] = None,
    depth: bool = False,
    max_asks: int = 0,
    help_mode: bool = False,
    max_help: int = 0,
) -> str:
    """Static part of the prompt: API reference, environment facts, task description.

    ``help_mode``: the loop takes run-time model help away step by step and
    ``max_help`` is the budget of the version being written (0: none left).
    """
    adapter = adapter or get_adapter("robodojo")
    parts = []
    if instruction:
        parts.append(f"Instruction given at run time (also available as `api.instruction`): {instruction}")
    recipe = adapter.recipe(task)
    if recipe:
        parts.append(recipe)
    if help_mode:
        max_asks = 0  # questions come out of the same budget as hand-overs
        clause = HELP_CLAUSE.format(max_help=max_help) if max_help > 0 else NO_HELP_CLAUSE
    else:
        max_help = 0
        clause = ASK_CLAUSE.format(max_asks=max_asks) if max_asks > 0 else ""
    fallback = "handing that sub-goal to the model with `api.assist`" if max_help > 0 else "going on without it"
    doc = adapter.api_doc(depth=depth, max_asks=max_asks, max_help=max_help)
    return (
        SYSTEM_PROMPT.replace("{ask_clause}", clause)
        .replace("{refusal_fallback}", fallback)
        .replace("{judging}", JUDGING_WITH_HELP if help_mode else JUDGING)
        .replace("{api_doc}", f"{OBSERVATION_NOTE[bool(depth)]}\n\n{doc}")
        .replace("{bounds}", adapter.bounds_summary())
        .replace("{environment}", ENVIRONMENT_FILE.read_text(encoding="utf-8").strip())
        .replace("{task}", task)
        .replace("{task_text}", "\n\n".join(parts) or "(no description available)")
        .replace("{imports}", ", ".join(f"`{name}`" for name in ALLOWED_IMPORTS))
    )


FIRST_VERSION_FROM_DEMOS = (
    "No program exists yet. Write version 1 by turning what worked in the recorded episodes into a program: keep "
    "their strategy, order of sub-goals, arm assignment, tool orientations, heights, gripper values and the way "
    "long or refused motions were split, and replace the object positions of those layouts by measurements made "
    "at run time. Where the episodes relied on looking at the cameras between moves (alignment before a grasp, "
    "checking a grasp or a placement), do the same with `api.locate` / `api.locate_two_views`{ask_hint}. Print "
    "generously: the output of this run is what the next version will be based on."
)
FIRST_VERSION_WITH_HELP = (
    "No program exists yet. Write version 1 from the recorded episodes. It may lean on the model: {max_help} "
    "model calls per episode (in the recorded episodes the model drove the whole task and spent {demo_calls} "
    "calls). Let the program do what the episodes show to be the same every time (turning the tool down, opening "
    "the grippers, measuring the objects with `api.locate`, travelling to a point above an object, lifting, "
    "carrying, returning home), with positions measured at run time, and hand over with `api.assist`, one "
    "sub-goal per call, what the model needed its eyes for (the final alignment and grasp, a precise placement, "
    "anything its notes show it correcting). Print the measured positions before a hand-over; after it read "
    "`api.state()` and the returned outcome. When the program's own attempt at a sub-goal fails (refused moves, "
    "an object not where expected), hand that sub-goal over instead of dropping it. Whatever is left undone when "
    "the program returns is handed to the model automatically while calls are left. Print generously: the "
    "output of this run, with every motion the model made, is what the next version will be based on."
)
NEXT_VERSION_WITH_HELP = (
    "Write the next version. It may spend {max_help} model calls per episode (the current best was allowed "
    "{best_cap} and spent up to {best_used}). The `[assist n]` lines in the output above are the motions the "
    "model made after a hand-over: what it did the same way on every layout is routine, so turn it into program "
    "code driven by measured positions, and keep handing over only what still differs between layouts or needs "
    "its eyes. A `[harness]` line means the program stopped short (returned or raised) and the model finished "
    "the task for it: make the program get that far by itself. Do not lose a layout to save calls."
)
NEXT_VERSION_NO_HELP = (
    "Write the next version. It gets NO model calls: `api.ask` and `api.assist` are not available any more (a "
    "leftover call returns an error / \"unavailable\"). The current best was allowed {best_cap} and spent up to "
    "{best_used}; everything the `[assist n]` lines above show the model doing must now be program code driven "
    "by measured positions."
)
FIRST_VERSION_BLIND = (
    "No program exists yet. Write version 1. Nothing is known about how motions behave here beyond the "
    "environment notes, so keep it simple and print generously: the output of this run is what the next "
    "version will be based on."
)


def user_text(
    best_version: Optional[int],
    best_source: Optional[str],
    best_report: Optional[VersionReport],
    rejected: List[Attempt],
    demos: Optional[List[Demo]] = None,
    max_asks: int = 0,
    help_mode: bool = False,
    max_help: int = 0,
    best_cap: Optional[int] = None,
) -> str:
    """Round-specific part of the prompt: recorded episodes, the best program, its results, rolled-back attempts.

    In ``help_mode`` the text also names the model-call budget of the version
    to write (``max_help``) next to what the best was allowed (``best_cap``)
    and spent.
    """
    lines: List[str] = []
    if demos:
        lines.append("## Recorded episodes of this task (driven step by step by a model)\n\n" + demos_text(demos))
    if best_source is None or best_report is None:
        if demos and help_mode and max_help > 0:
            turns = sorted(d.turns for d in demos)
            spent = f"{turns[0]}-{turns[-1]}" if turns[0] != turns[-1] else f"{turns[0]}"
            lines.append(FIRST_VERSION_WITH_HELP.format(max_help=max_help, demo_calls=spent))
        elif demos:
            hint = " or, where geometry cannot decide, `api.ask`" if max_asks > 0 else ""
            lines.append(FIRST_VERSION_FROM_DEMOS.replace("{ask_hint}", hint))
        else:
            lines.append(FIRST_VERSION_BLIND)
        return "\n\n".join(lines)
    lines += [
        f"## Current best program (version {best_version})",
        "```python\n" + best_source.rstrip() + "\n```",
        "## Its results on the development layouts\n"
        + feedback_text(best_report, stdout_chars=9000 if best_report.max_help else 4000),
    ]
    if rejected:
        lines.append("## Attempts after it that were rolled back (do not repeat them)")
        for attempt in rejected[-3:]:
            lines.append(
                f"### Version {attempt.version}: {attempt.reason}\n{attempt.plan.strip()}\n"
                f"{feedback_text(attempt.report, max_detailed=1, stdout_chars=1500)}"
            )
    tail = "Write the next version."
    if help_mode and (max_help > 0 or best_report.max_help > 0):
        template = NEXT_VERSION_WITH_HELP if max_help > 0 else NEXT_VERSION_NO_HELP
        cap = best_cap if best_cap is not None else best_report.max_help
        tail = template.format(max_help=max_help, best_cap=cap, best_used=best_report.max_help)
    if demos:
        tail += " Where the program fails at something the recorded episodes got right, do it their way."
    lines.append(tail)
    return "\n\n".join(lines)


def check_program(source: str) -> Optional[str]:
    """Why ``source`` is not an acceptable program, or None when it is."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc}"
    entry = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if not entry or len(entry[0].args.args) != 1:
        return "the file must define `def run(api):` at top level with exactly one parameter"
    for node in ast.walk(tree):
        names: List[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            if name.split(".")[0] not in ALLOWED_IMPORTS:
                return f"import of `{name}` is not allowed (only {', '.join(ALLOWED_IMPORTS)})"
    return None


def parse_reply(text: str) -> tuple[str, str]:
    """(plan, program source) of a model reply; raises ValueError when there is no python block."""
    blocks = re.findall(r"```python\s*\n(.*?)```", text or "", flags=re.DOTALL)
    if not blocks:
        raise ValueError("the reply has no ```python fenced block")
    source = max(blocks, key=len).rstrip() + "\n"
    plan = (text.split("```", 1)[0]).strip()
    return plan, source


def _load_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def propose(
    llm: LLMClient,
    task: str,
    best_version: Optional[int] = None,
    best_source: Optional[str] = None,
    best_report: Optional[VersionReport] = None,
    rejected: Optional[List[Attempt]] = None,
    *,
    with_images: bool = True,
    depth: bool = False,
    max_asks: int = 0,
    demos: Optional[List[Demo]] = None,
    help_mode: bool = False,
    max_help: int = 0,
    best_cap: Optional[int] = None,
    experience_text: str = "",
    skill_cards: Optional[List[Dict[str, Any]]] = None,
    knowledge: Optional[List[Dict[str, Any]]] = None,
    verify_skill: bool = False,
    adapter: Optional[TaskAdapter] = None,
    max_repairs: int = 2,
    max_llm_retries: int = 5,
    retry_wait_s: float = 60.0,
) -> Proposal:
    """One new program version; invalid replies are sent back for repair up to ``max_repairs`` times."""
    instruction = None
    if best_report is not None:
        instruction = next((e.record.get("instruction") for e in best_report.valid if e.record.get("instruction")), None)
    adapter = adapter or get_adapter("robodojo")
    system = system_prompt(
        task, instruction, adapter=adapter, depth=depth, max_asks=max_asks, help_mode=help_mode, max_help=max_help
    )
    text = user_text(
        best_version, best_source, best_report, rejected or [], demos, max_asks,
        help_mode=help_mode, max_help=max_help, best_cap=best_cap,
    )  # fmt: skip
    if experience_text:
        text += experience_text
    shown_knowledge = []
    if knowledge:
        from loongforge.embodied.agent.rsi.knowledge import grades, render_prompt

        appendix, shown_knowledge = render_prompt(knowledge)
        if shown_knowledge:
            text += appendix
            system += ("\nBefore the Python block report each consultation as a separate line: "
                       "KNOWLEDGE: <full-id> <useful|misleading|wrong|not-applicable> <reason>. "
                       "Mark useful only when you applied the pattern. Snippets are not installed functions.")
    if skill_cards:
        from loongforge.embodied.agent.rsi.skills import compose, prompt_context

        text += prompt_context(skill_cards, verification=verify_skill)
        system += "\nThe available program helpers are supplied by the runner. Call them without redefining them."
    content: List[Dict[str, Any]] = [text_part(text)]
    if with_images and demos and best_report is None:
        # what the scene of each recorded episode looked like, to read its coordinates against
        for caption, path in adapter.demo_frames(demos):
            content.append(text_part(f"[{caption}]"))
            content.append(image_part(_load_rgb(path), str(path)))
    if with_images and best_report is not None:
        for caption, path in failure_frames(best_report):
            content.append(text_part(f"[{caption}]"))
            content.append(image_part(_load_rgb(path), str(path)))
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": content}]

    reply_text = ""
    for _ in range(max_repairs + 1):
        reply_text = _chat(llm, messages, max_llm_retries, retry_wait_s)
        try:
            plan, source = parse_reply(reply_text)
            driver, skill_ids = None, []
            if skill_cards:
                driver = source
                source, skill_ids = compose(driver, skill_cards)
            if verify_skill and not skill_ids:
                raise ValueError("the verification driver must call the proposed helper")
            problem = check_program(source)
        except (ValueError, SyntaxError) as exc:
            problem = str(exc)
        if problem is None:
            feedback = grades(reply_text, shown_knowledge) if shown_knowledge else {}
            return Proposal(
                source=source,
                plan=plan,
                prompt_text=f"{system}\n\n=== USER ===\n\n{text}",
                reply_text=reply_text,
                usage={
                    "prompt_tokens": llm.usage.prompt_tokens,
                    "completion_tokens": llm.usage.completion_tokens,
                    "calls": llm.usage.calls,
                },
                driver=driver,
                skill_ids=skill_ids,
                knowledge_ids=[key for key, row in feedback.items() if row["grade"] == "useful"],
                knowledge_feedback={"shown": shown_knowledge, "grades": feedback} if shown_knowledge else {},
            )
        logger.warning("model reply rejected: %s", problem)
        messages.append({"role": "assistant", "content": reply_text})
        messages.append({"role": "user", "content": f"That reply cannot be used: {problem}. Send the full reply again."})
    raise EvolveError(f"no usable program after {max_repairs + 1} replies; last problem: {problem}")


def _chat(llm: LLMClient, messages: List[Dict[str, Any]], retries: int, wait_s: float) -> str:
    """Chat with extra patience for a busy gateway (on top of the client's own retries)."""
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            return llm.chat(messages)["content"] or ""
        except LLMError as exc:
            last = exc
            logger.warning("model call failed (%d/%d): %s", attempt + 1, retries, str(exc)[:200])
            time.sleep(wait_s)
    raise EvolveError(f"model endpoint failed {retries} times: {last}")

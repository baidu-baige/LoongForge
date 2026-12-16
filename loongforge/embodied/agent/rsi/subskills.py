# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Observable tabletop grasp-and-lift evidence, independent of whole-task reward."""

import ast
import json
import math

from loongforge.embodied.agent.rsi.experience import report_problem, source_digest

MIN_DEMOS = 3
TRIALS = 10
PASSES = 8
ACTION = "grasp_lift"
INSTRUCTION = (
    "Extract only a tabletop grasp-and-lift. Close the open gripper on the object, "
    "lift it by at least 5 cm with measured retained grip, and return while holding it. "
    "Leave transport, release and parking to the caller. Use the real api directly."
)


def measured_lift(moves: list[dict]) -> dict | None:
    """Require an open-to-close transition, retained obstruction and measured vertical travel."""
    for arm in ("left", "right"):
        gap_key, z_key = f"{arm}_gripper", f"{arm}_z"
        opened = bool(moves) and moves[0].get("before", {}).get(gap_key, 0) >= 0.8
        closure = None
        for move in moves:
            state = move.get("measured", {})
            gap, z = state.get(gap_key), state.get(z_key)
            if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in (gap, z)):
                closure = None
                opened = False
                continue
            if gap >= 0.8:
                opened = True
                closure = None
                continue
            if not 0.05 <= gap <= 0.7:
                closure = None
                opened = False
                continue
            result = move["result"]
            if result.get("executed_steps", 0) <= 0 or result.get("outcome") == "refused":
                continue
            if opened and move["targets"].get(gap_key, 1) <= 0.02:
                closure = (z, gap, move["steps"])
                opened = False
            if closure and (move["targets"].get(gap_key, 0) > 0.02 or abs(gap - closure[1]) > 0.08):
                closure = None
            if closure and move["steps"] > closure[2] and z >= closure[0] + 0.05:
                return {"arm": arm, "close_step": closure[2], "lift_step": move["steps"],
                        "z_before": closure[0], "z_after": z, "grip_before": closure[1], "grip_after": gap}
    return None


def observe(episode, source: str, skill_id: str | None = None) -> dict | None:
    if not episode.valid or episode.help_calls or episode.directory is None:
        return None
    digest = source_digest(source)
    if episode.record.get("program_sha") != digest[:12] or (episode.directory / "program.py").read_text() != source:
        raise ValueError("subskill evidence has a different program snapshot")
    trace = episode.directory / "trace.jsonl"
    if not trace.exists():
        return None
    rows = [json.loads(line) for line in trace.read_text().splitlines() if line]
    moves = [row for row in rows if row.get("api") == "move"]
    if skill_id is not None:
        # A layout is one trial. Repeated calls cannot rescue the first invocation.
        calls = episode.record.get("skill_calls", [])
        index = next((i for i, call in enumerate(calls, 1) if call.get("id") == skill_id), None)
        if index is None or calls[index - 1].get("outcome") != "success":
            return None
        moves = [move for move in moves if move.get("skill") == {"id": skill_id, "call": index}]
    evidence = measured_lift(moves)
    if not evidence:
        return None
    if skill_id is not None:
        final = moves[-1]["measured"]
        arm = evidence["arm"]
        if not (final[f"{arm}_z"] >= evidence["z_before"] + 0.05
                and 0.05 <= final[f"{arm}_gripper"] <= 0.7
                and abs(final[f"{arm}_gripper"] - evidence["grip_before"]) <= 0.08):
            return None
    return {"layout": episode.layout, "program_sha256": digest, "trace": str(trace), **evidence}


def assessment(report, layouts, source, skill_id):
    if len(layouts) != TRIALS or len(set(layouts)) != TRIALS:
        raise ValueError("grasp_lift requires ten distinct layouts")
    problem = report_problem(report, layouts)
    if problem or any(ep.help_calls for ep in report.episodes):
        raise ValueError(problem or "runtime help in subskill verification")
    evidence = []
    called = []
    calls = 0
    for episode in report.episodes:
        matching = [c for c in episode.record.get("skill_calls", []) if c.get("id") == skill_id]
        calls += len(matching)
        if matching:
            called.append(episode.layout)
        observation = observe(episode, source, skill_id)
        if observation:
            evidence.append(observation)
    passed = sorted(row["layout"] for row in evidence)
    ok = len(passed) >= PASSES
    return {
        "action": ACTION, "trials": TRIALS, "passes": len(passed), "passed_layouts": passed,
        "observations": evidence, "task_successes": report.successes,
        "verdict": "verified" if ok else "refuted",
        "reason": "" if ok else f"measured grasp_lift passed {len(passed)}/10 layouts, requires 8/10",
        "skill": {"id": skill_id, "calls": calls, "called_layouts": sorted(called),
                  "successful_calls": len(passed),
                  "disposition": "sound" if ok else ("defective" if called else "untested")},
    }


def validate_card(card):
    assessment = card["assessment"]
    report = card["verification"]
    layouts = {int(i) for i in report["layouts"]}
    demos = card["origin"]["demonstrations"]
    dev = {row["layout"] for row in demos}
    passed = [row["layout"] for row in assessment["observations"]]
    exposed = set(card["exposure"][card["origin"]["task"]])
    if (len(dev) < MIN_DEMOS or dev & layouts or not (dev | layouts) <= exposed
            or len(layouts) != TRIALS or report["judged"] != TRIALS or report["not_judged"]
            or assessment["action"] != ACTION or assessment["trials"] != TRIALS
            or assessment["verdict"] != "verified" or assessment["skill"]["disposition"] != "sound"
            or assessment["skill"]["id"] != card["id"] or assessment["passes"] != len(passed)
            or len(set(passed)) != len(passed) or not PASSES <= len(passed) <= TRIALS
            or sorted(passed) != assessment["passed_layouts"] or not set(passed) <= layouts
            or any(row["program_sha256"] != card["driver_sha256"] for row in assessment["observations"])
            or any(case["help_calls"] != 0 for case in report["layouts"].values())):
        raise ValueError("invalid grasp_lift verification evidence")
    for row in demos + assessment["observations"]:
        if not (row["lift_step"] > row["close_step"] and row["z_after"] >= row["z_before"] + 0.05
                and 0.05 <= row["grip_before"] <= 0.7 and 0.05 <= row["grip_after"] <= 0.7
                and abs(row["grip_after"] - row["grip_before"]) <= 0.08):
            raise ValueError("invalid grasp_lift measurement")
    return sorted(layouts)


def paired(control, treatment):
    left = {ep.layout: ep.success for ep in control.valid}
    right = {ep.layout: ep.success for ep in treatment.valid}
    shared = sorted(left.keys() & right.keys())
    return {"control": control.to_dict(), "treatment": treatment.to_dict(), "paired_layouts": shared,
            "gained": [i for i in shared if right[i] and not left[i]],
            "lost": [i for i in shared if left[i] and not right[i]]}


def control_instruction(card):
    helper = ast.parse(card["source"]).body[0]
    return (
        "\nImplement your own top-level function with exactly the following signature and use it "
        "for the actual pickup. Keep the function self-contained with no external dependencies. "
        "Pass api directly. Return success while holding the object. "
        "Handle placement separately in run(api). Do not provide any other implementation of pickup.\n"
        f"def {helper.name}({ast.unparse(helper.args)}):\n"
    )


def replace_helper(control, card):
    from loongforge.embodied.agent.rsi import evolve, skills

    tree = ast.parse(control)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == card["name"]]
    helper = ast.parse(card["source"]).body[0]
    if len(functions) != 1 or ast.dump(functions[0].args) != ast.dump(helper.args):
        raise ValueError("control does not implement the common subskill interface")
    tree.body.remove(functions[0])
    driver = ast.unparse(tree)
    baseline = skills._card({**card, "source": ast.unparse(functions[0])})
    control_source, control_used = skills.compose(driver, [baseline])
    source, used = skills.compose(driver, [card])
    if (used != [card["id"]] or control_used != [baseline["id"]]
            or evolve.check_program(source) or evolve.check_program(control_source)):
        raise ValueError("invalid skill replacement")
    return control_source, baseline["id"], source


def transfer_passed(transfer, skill_id, source_task):
    if not transfer or transfer.get("skill_id") != skill_id or transfer.get("task") in (None, "", source_task):
        return False
    layouts = set(transfer["paired_layouts"])
    hits = set(transfer["measured_layouts"])
    control, treatment = transfer["control"], transfer["treatment"]
    return (len(layouts) == 5 and len(hits) >= 4 and hits <= layouts
            and all(arm["judged"] == 5 and not arm["not_judged"]
                    and {int(i) for i in arm["layouts"]} == layouts for arm in (control, treatment))
            and not any(control["layouts"][str(i)]["success"] and not treatment["layouts"][str(i)]["success"]
                        for i in layouts))

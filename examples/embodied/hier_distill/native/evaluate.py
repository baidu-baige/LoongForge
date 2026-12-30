# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run a closed-loop RoboDojo evaluation, then compare exactly matching completed runs."""

import argparse
import json
import math
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace


def infer(client, **kwargs):
    response = client.request("infer", kwargs, timeout=240)
    if not response["ok"]:
        raise RuntimeError(response["error"])
    return response["data"]


class Pair:
    """Planner and VLA interfaces for ToolCallPlanner, with separate inference processes."""

    model_type = "pi05"

    def __init__(self, sys1, sys2):
        from loongforge.embodied.agent.planners.llm import Usage

        self.sys1, self.sys2 = sys1, sys2
        self.config = SimpleNamespace(model=sys2.metadata["model"])
        self.usage = Usage()

    def chat(self, messages, tools):
        # Keep the first observation and the last three complete blocks, as in Stage 3.
        starts = [i for i, m in enumerate(messages) if m["role"] == "user"]
        if len(starts) > 4:
            messages = messages[: starts[1]] + messages[starts[-3] :]
        data = infer(self.sys2, messages=messages, tools=tools)
        self.usage.prompt_tokens += data["prompt_tokens"]
        self.usage.completion_tokens += data["completion_tokens"]
        self.usage.calls += 1
        return data["reply"]

    def predict(self, obs, instruction, episode_id):
        from loongforge.embodied.agent.vla.obs_adapter import observation_to_eval

        x = observation_to_eval(obs, instruction)
        return infer(
            self.sys1,
            images=[x["images"][k] for k in ("head", "left", "right")],
            state=x["state_raw"]["joint"],
            instruction=instruction,
        )["actions"]

    def note_env_action(self, applied):
        """Native OpenPI consumes a fresh observation on every replan."""


def validate(row):
    score, success, end = row["score"], row["success"], row["end_reason"]
    if (
        type(score) not in (float, int)
        or not 0 <= score <= 1
        or type(success) is not bool
        or success != (score == 1)
        or success != (end == "success")
        or end not in {"max_turns", "budget", "finish", "success"}
        or row["error"] is not None
        or any(type(row[k]) is not int for k in ("step_limit", "steps", "llm_turns"))
        or row["step_limit"] < 1
        or not 0 <= row["steps"] <= row["step_limit"]
        or row["llm_turns"] < 1
        or not isinstance(row["instruction"], str)
        or not row["instruction"].strip()
    ):
        raise ValueError(f"Invalid evaluation result for {row['task']}/{row['init_idx']}: {end}")


def validate_trace(row, calls):
    """Count policy mistakes, but never silently turn unavailable inference into a loss."""
    start = 0
    for call in calls:
        result = call["result"]
        # An unknown policy is rejected by vla_act before it contacts the inference server.
        invalid_policy_name = (
            call["tool"] == "vla_act"
            and result.get("rpc_calls") == 0
            and result.get("executed_steps") == 0
            and str(result.get("message", "")).startswith("Unknown policy ")
        )
        if (
            "traceback" in result
            or (result.get("outcome") == "policy_error" and not invalid_policy_name)
            or str(result.get("error", "")).startswith("segmentation service unavailable:")
        ):
            raise RuntimeError(f"Inference failure in {row['task']}/{row['init_idx']}")
        if call["steps_before"] != start or call["steps_after"] < start:
            raise ValueError("Non-contiguous control steps")
        start = call["steps_after"]
    if len(calls) != row["tool_calls"] or start != row["steps"]:
        raise ValueError("Incomplete tool trace")
    return sum(c["tool"] == "vla_act" for c in calls)


def run(args):
    from loongforge.embodied.agent.core.recorder import Recorder
    from loongforge.embodied.agent.core.types import EpisodeSpec
    from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoEmbodiment
    from loongforge.embodied.agent.embodiments.robodojo.tasks import ALL_RUNNABLE_TASKS, task_dimension
    from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner
    from loongforge.embodied.agent.toolsets.hier import HierBimanualToolset
    from loongforge.embodied.eval.transport.client import PolicyClient

    tasks = [task.strip() for task in args.tasks.split(",")]
    if len(set(tasks)) != len(tasks) or set(tasks) - set(ALL_RUNNABLE_TASKS) or args.episodes < 1:
        raise ValueError("Expected unique RoboDojo task names and a positive episode count")
    options = {}
    if args.sam3_url:
        from loongforge.embodied.agent.core.segmenter import SegmenterClient

        options["segmenter"] = SegmenterClient(args.sam3_url)
        if not options["segmenter"].healthy():
            raise RuntimeError("SAM3 is unavailable")
    with ExitStack() as stack:
        sys1 = stack.enter_context(closing(PolicyClient(port=args.sys1_port)))
        sys2 = stack.enter_context(closing(PolicyClient(port=args.sys2_port)))
        if sys1.metadata.get("side") != "sys1" or sys2.metadata.get("side") != "sys2":
            raise ValueError("Wrong endpoints. Start each side using eval_server.py")
        spec = dict(
            tasks=tasks,
            episodes=args.episodes,
            seed=0,
            max_turns=100,
            replan_every=10,
            sam3=bool(args.sam3_url),
            sys1_config=sys1.metadata["config"],
            max_pixels=sys2.metadata["max_pixels"],
        )
        args.out.mkdir(parents=True, exist_ok=False)
        config = dict(spec=spec, sys1=sys1.metadata, sys2=sys2.metadata)
        (args.out / "config.json").write_text(json.dumps(config, indent=2))
        env = stack.enter_context(
            closing(
                RoboDojoEmbodiment(
                    robodojo_root=args.robodojo_root,
                    device_id=args.device_id,
                    seed=spec["seed"],
                )
            )
        )
        with (args.out / "results.jsonl").open("x") as log:
            for task in tasks:
                for idx in range(args.episodes):
                    case = EpisodeSpec(task_dimension(task), task, idx)
                    recorder = Recorder(args.out / case.tag)
                    pair = Pair(sys1, sys2)
                    planner = ToolCallPlanner(
                        pair,
                        max_turns=spec["max_turns"],
                        vla_policies=pair,
                        toolset_factory=partial(HierBimanualToolset, replan_every=spec["replan_every"]),
                        **options,
                    )
                    row = planner.run(env, case, recorder).to_dict()
                    meta = json.loads((recorder.dir / "meta.json").read_text())
                    row.update(instruction=meta["instruction"], step_limit=meta["step_limit"])
                    validate(row)
                    trace = args.out / case.tag / "trace.jsonl"
                    calls = [json.loads(x) for x in trace.read_text().splitlines()] if trace.exists() else []
                    row["vla_calls"] = validate_trace(row, calls)
                    recorder.result(row)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    print(case.tag, row["success"], row["score"], flush=True)


def compare(paths):
    reference = None
    report = []
    for path in paths:
        config = json.loads((path / "config.json").read_text())
        spec = config["spec"]
        expected = {(t, i) for t in spec["tasks"] for i in range(spec["episodes"])}
        cases, wins, scores = {}, set(), []
        for line in (path / "results.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = row["task"], row["init_idx"]
            if type(key[1]) is not int or key in cases or key not in expected:
                raise ValueError(f"Duplicate or unexpected case {key} in {path}")
            validate(row)
            cases[key] = row["suite"], row["instruction"], row["step_limit"]
            if row["success"]:
                wins.add(key)
            scores.append(row["score"])
        if not cases or cases.keys() != expected or len(cases) != len(spec["tasks"]) * spec["episodes"]:
            raise ValueError(f"Incomplete evaluation in {path}")
        if reference is None:
            reference = spec, cases
            baseline = wins
        elif (spec, cases) != reference:
            raise ValueError(f"Different cases, instructions or evaluation settings in {path}")
        report.append(
            dict(
                run=str(path),
                episodes=len(cases),
                wins=len(wins),
                success_pct=100 * len(wins) / len(cases),
                mean_score=100 * math.fsum(scores) / len(cases),
                gained=len(wins - baseline),
                lost=len(baseline - wins),
            )
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sim = commands.add_parser("run")
    sim.add_argument("--tasks", required=True, help="Comma-separated task names")
    sim.add_argument("--episodes", type=int, default=10, help="Number of layouts per task, starting at 0")
    sim.add_argument("--out", type=Path, required=True)
    sim.add_argument("--sys1-port", type=int, default=18001)
    sim.add_argument("--sys2-port", type=int, default=18002)
    sim.add_argument("--robodojo-root", help="Defaults to ROBODOJO_ROOT")
    sim.add_argument("--device-id", type=int, default=0)
    sim.add_argument("--sam3-url", help="Requires the SAM3-enabled agent runtime")
    commands.add_parser("compare").add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        print(json.dumps(compare(args.runs), indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
# Existing LF coordinator: one model/GPU, global FIFO of full 50-episode tasks.
# CONFIG and BENCHMARK_PYTHON are overridable; --dry-run needs only numpy/PyYAML.
# --loongforge-root overrides server/env execution roots; --output-dir moves logs too.
# REPO_ROOT controls Python imports, independently of YAML execution paths.
# Fill checkpoint/stats/Wan, server.python and LIBERO runtime paths in YAML first.
# Do not launch these strict configs directly through orchestrator.run: its
# generic partial-unit resume and episode repair change sequential env-reset RNG.
set -euo pipefail

SCRIPT_DIR=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
export REPO_ROOT=${REPO_ROOT:-$(realpath "${SCRIPT_DIR}/../../..")}
CONFIG=${CONFIG:-${SCRIPT_DIR}/configs/libero/libero_standard_parallel.yaml}
if [[ "${CONFIG}" != /* ]]; then
  CONFIG=${REPO_ROOT}/${CONFIG}
fi
export PYTHONPATH=${REPO_ROOT}:${PYTHONPATH:-}
# Do not pin CUDA_VISIBLE_DEVICES: the coordinator assigns physical GPUs itself.
export LOONGFORGE_COORD_PORT_BASE=${LOONGFORGE_COORD_PORT_BASE:-63400}
# benchmark.sim_cpu_threads is not mapped by the shared LIBERO runner; enforce
# real thread limits here before Python/numpy/robosuite imports in every worker.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
# Official packaged LIBERO init states are trusted NumPy pickles; model loaders
# still pass weights_only=True explicitly. Applies to this launcher's workers.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}
BENCHMARK_PYTHON=${BENCHMARK_PYTHON:-python3}

"${BENCHMARK_PYTHON}" - "${CONFIG}" "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import subprocess

from loongforge.evaluation.embodied.orchestrator.config import load_config
from loongforge.evaluation.embodied.orchestrator.planning import plan_shards


def require(condition, message):
    if not condition:
        raise SystemExit(f"original2000 contract: {message}")


def validate_contract(config):
    b, m, s, r = (config[k] for k in ("benchmark", "model", "server", "run"))
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    require(b["name"] == "libero" and b["suites"] == suites, "four official standard suites required")
    require(b["task_ids"] == list(range(10)), "task IDs must be 0..9 in every suite")
    for key, value in {
        "episodes_per_task": 50, "episodes_per_chunk": 50, "episode_offset": 0,
        "env_seed_mode": "per_task", "num_steps_wait": 30, "render_resolution": 256,
        "continuous_gripper": True, "prefer_controller_ee": False,
        "controller_force_update": False, "return_action_chunk": True,
        "skip_intra_chunk_obs": True, "control_mode": "delta", "sim_cpu_threads": 1,
        "plan_order": "task", "max_steps": 400, "max_tasks": 0,
    }.items():
        require(b.get(key) == value, f"benchmark.{key} must be {value!r}")
    require(not b.get("scene_snapshot_dir"), "no episode RNG snapshots")
    require(b.get("suite_overrides") == {
        suite: {"max_steps": 700 if suite == "libero_10" else 400} for suite in suites
    }, "suite horizons must be 400/400/400/700 without seed/reset overrides")
    for key, value in {
        "model_type": "vpp2", "dtype": "bfloat16", "action_dim": 7, "proprio_dim": 8,
        "action_horizon": 32, "seed": 42,
        "num_inference_steps": 10, "sigma_shift": 5.0, "chunk_execute_steps": 10,
        "tokenizer_max_len": 128, "load_text_encoder": True, "load_clip_encoder": True,
        "skip_dit_load_from_pretrain": True, "action_dit_pretrained_path": None,
        "redirect_common_files": False, "sampler": "euler",
        "video_seed": 43, "num_video_frames": 17, "protocol": "original2000",
        "text_cfg_scale": 1.0, "negative_prompt": "",
        "rand_device": "cpu", "tiled": False,
    }.items():
        require(m.get(key) == value, f"model.{key} must be {value!r}")
    require(m.get("backend") == "loongforge", "VPP2 requires model.backend=loongforge (never mock)")
    require(b.get("disable_action_cache") is not True and s.get("disable_action_cache") is not True,
            "disable_action_cache would change the official 10-step replan cadence")
    require(s.get("chunk_execute_steps") == 10 and s.get("use_bf16") is True, "server chunk10/bf16 required")
    require(s.get("batching") == {"enabled": False}, "server batching must be explicitly disabled")
    require(not s.get("external_url") and not s.get("random_init"), "launcher must own official-weight servers")
    require(not (set(m) & {"ckpt_path", "wan_model_dir", "dataset_stats_path", "replan_steps",
                          "video_seed_offset", "camera_preprocess_mode", "binarize_gripper",
                          "action_encoding"}), "use declared infercfg fields, not aliases/undeclared model knobs")
    require(m.get("dataset_statistics_path") == s.get("dataset_statistics_path"), "model/server stats mismatch")
    require(m.get("tokenizer_model_id") == str(Path(m["model_id"]) / "google/umt5-xxl"),
            "tokenizer must be provisioned under the selected Wan release")
    if s.get("tokenizer_path"):
        require(Path(s["tokenizer_path"]).expanduser().resolve()
                == Path(m["tokenizer_model_id"]).expanduser().resolve(),
                "server.tokenizer_path must resolve to model.tokenizer_model_id")
    require(r.get("seed") == 42 and r.get("max_retries") == 0, "seed42, no episode retries")
    require(not r.get("resume") and not r.get("restart"), "fresh full-task runs only; no partial resume")
    require(r.get("min_episodes_per_task") == 50, "50-episode coverage floor required")
    require(r.get("timestamped_output") is False, "use an explicit fresh output directory")
    require(not r.get("save_replay"), "save_replay would disable intra-chunk camera skipping")
    require(not config.get("sweep"), "strict protocol does not accept sweeps")
    require(os.environ.get("LIBERO_CONTROLLER_FORCE_UPDATE") != "1", "forced controller update is forbidden")
    groups = config.get("servers") or []
    require(len(groups) == 1, "use one servers entry containing physical GPU IDs")
    gpus = groups[0].get("gpus") or []
    require(gpus and all(type(g) is int and g >= 0 for g in gpus) and len(set(gpus)) == len(gpus),
            "unique non-negative physical GPU IDs required")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    require(visible is None or visible == ",".join(map(str, range(len(visible.split(","))))),
            "unset CUDA_VISIBLE_DEVICES or expose the identity-mapped physical GPU list")
    if visible is not None:
        require(max(gpus) < len(visible.split(",")), "a selected GPU is hidden by CUDA_VISIBLE_DEVICES")
    pools = config.get("pools") or {}
    require(set(pools) == {"cpu_sim"}, "LIBERO requires the CPU sim pool only")
    n = pools["cpu_sim"].get("n_sims_per_server")
    require(type(n) is int and n >= 1, "positive N sims per server required")
    base = int(os.environ["LOONGFORGE_COORD_PORT_BASE"])
    require(63400 <= base and base + 10 * (len(gpus) - 1) + 1 <= 63499,
            "all server/health ports must remain in 634xx")
    ephemeral = Path("/proc/sys/net/ipv4/ip_local_port_range")
    if ephemeral.is_file():
        low, high = map(int, ephemeral.read_text().split())
        require(all(not low <= base + 10 * i + offset <= high
                    for i in range(len(gpus)) for offset in (0, 1)),
                "634xx service ports overlap this host's ephemeral range")
    plan = plan_shards(config, len(gpus) * n)
    require(len(plan) == 40 and sum(u["expected"] for u in plan) == 2000, "40 task units / 2000 episodes required")
    for unit in plan:
        patch = unit["overrides"]["benchmark"]
        require(unit["expected"] == 50 and patch["episode_offset"] == 0
                and patch["episodes_per_task"] == 50 and len(patch["task_ids"]) == 1,
                "a task cannot be split across episode processes")
    return plan


def bind_and_verify_runtime(runtime, benchmark_python):
    """Bind the audited LIBERO checkout to worker imports and verify it.

    Args:
        runtime: official LIBERO runtime config mapping.
        benchmark_python: interpreter used for simulation workers.

    Raises:
        SystemExit: imports resolve outside the audited checkout or mujoco differs.
    """
    root = Path(runtime["benchmark_root"])
    import_root = root.parents[1]
    # Top-level ``libero`` is a namespace package here; the code lives in libero.libero.
    require((import_root / "libero" / "libero" / "__init__.py").is_file(),
            f"audited LIBERO import root missing: {import_root}")
    pythonpath = [str(import_root)] + [
        item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath)
    probe = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "import libero, libero.libero.benchmark, robosuite, mujoco\n"
        "root=Path(sys.argv[1]).resolve(); package=Path(libero.libero.__file__).resolve()\n"
        "assert package.is_relative_to(root), (package, root)\n"
        "assert robosuite.__version__=='1.4.0', robosuite.__version__\n"
        "assert mujoco.__version__=='3.3.2', mujoco.__version__\n"
        "print(json.dumps({'libero':str(package),'robosuite':robosuite.__version__,\n"
        "                  'mujoco':mujoco.__version__}))\n"
    )
    out = subprocess.check_output([benchmark_python, "-c", probe, str(import_root)], text=True)
    return json.loads(out.strip().splitlines()[-1])


def build_typed_model_config(config):
    """Real structured merge, without aliases or silent filtering of infer fields.

    Run on the execution pod, not in dependency-light --dry-run. backend/name
    are explicitly LF routing metadata, not parameters of VPP2InferConfig.
    """
    from dataclasses import fields
    from omegaconf import OmegaConf
    from loongforge.models.embodied.vpp2.modeling_vpp2_infer import VPP2InferConfig

    model = {k: v for k, v in config["model"].items() if k not in {"backend", "name"}}
    unknown = set(model) - {f.name for f in fields(VPP2InferConfig)}
    require(not unknown, f"undeclared typed model fields: {sorted(unknown)}")
    typed = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(VPP2InferConfig), model))
    for key, value in model.items():
        require(getattr(typed, key) == value, f"typed merge did not preserve model.{key}")
    return typed


def validate_result(result):
    v = result.get("validation") or {}
    require(v.get("ok") is True and not v.get("infra_failed"), "incomplete/infra-failed run is not a strict score")
    require(not result.get("failed_units") and not result.get("servers_given_up")
            and not result.get("server_restarts"), "failed/restarted workers invalidate sequential protocol")
    require(result.get("repair_rounds") == 0 and result.get("n_units_launched") == 40,
            "repair/resume launches are forbidden")
    require((result.get("summary") or {}).get("n_episodes") == 2000, "2000 episodes must actually be recorded")


def validate_records(output, plan):
    # Generic coverage validation permits some replacements/deduplication. Strict
    # original2000 additionally checks actual ordered episode IDs and seed42.
    for index, unit in enumerate(plan):
        path = Path(output) / f"worker_{index}" / "results.jsonl"
        require(path.is_file(), f"missing full-task results: {path}")
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        b = unit["overrides"]["benchmark"]
        require(len(records) == 50, f"task unit {index} must record exactly 50 episodes")
        require([r.get("episode_idx") for r in records] == list(range(50)),
                f"task unit {index} changed sequential episode/initial-state order")
        for record in records:
            require(record.get("task_suite") == b["suite"] and record.get("task_id") == b["task_ids"][0]
                    and record.get("seed") == 42 and record.get("attempt") == 0
                    and not record.get("scene_snapshot")
                    and record.get("episode_id") == (
                        f"libero/{b['suite']}/task={b['task_ids'][0]}/episode={record['episode_idx']}"
                    ),
                    f"task unit {index} used a different task, seed, retry or RNG snapshot")


def main():
    parser = argparse.ArgumentParser(description="VPP2 original2000 via the existing LF coordinator")
    parser.add_argument("config")
    parser.add_argument("--dry-run", action="store_true", help="validate config/40 task units; no weights or simulator")
    parser.add_argument("--loongforge-root", help="override server.loongforge_root and env.eval_root")
    parser.add_argument("--output-dir", help="override run.output_dir and move server.log to that run")
    args = parser.parse_args()
    path = str(Path(args.config).resolve())
    config = load_config(path)
    if args.loongforge_root:
        root = str(Path(args.loongforge_root).resolve())
        config["server"]["loongforge_root"] = root
        config["env"]["eval_root"] = str(Path(root) / "loongforge/evaluation/embodied")
        config["env"]["loongforge_root"] = root
    if args.output_dir:
        output_dir = str(Path(args.output_dir).resolve())
        config["run"]["output_dir"] = output_dir
        config["server"]["log"] = str(Path(output_dir) / "policy_server.log")
    plan = validate_contract(config)
    if args.dry_run:
        print(json.dumps({"protocol": "original2000", "task_units": len(plan),
                          "episodes": 2000, "plan": plan,
                          "loongforge_root": config["server"]["loongforge_root"],
                          "eval_root": config["env"]["eval_root"],
                          "output_dir": config["run"]["output_dir"],
                          "server_log": config["server"]["log"],
                          "typed_merge_verified": False}, indent=2))
        return
    build_typed_model_config(config)
    output = Path(config["run"]["output_dir"])
    require(not output.exists() or not any(output.iterdir()), "choose a fresh empty output_dir")
    require(Path(config["server"]["ckpt_path"]).is_file(), "provision server.ckpt_path (Action30k)")
    for key in ("video_checkpoint_path", "dataset_statistics_path"):
        require(Path(config["model"][key]).is_file(), f"provision model.{key}: {config['model'][key]}")
    require(Path(config["model"]["model_id"]).is_dir(), "provision the offline Wan2.1-I2V-14B-480P directory")
    runtime_file = Path(config["env"]["libero_config_path"]) / "config.yaml"
    require(runtime_file.is_file(), "provision official LIBERO runtime config.yaml; do not auto-generate legacy paths")
    runtime = load_config(str(runtime_file))
    for key in ("benchmark_root", "bddl_files", "init_states", "assets"):
        require(Path(runtime.get(key, "/missing")).is_dir(), f"provision LIBERO runtime {key}")
    # Match the official standard checkout, not LIBERO-OOD/Pro or another revision.
    revision = subprocess.check_output(
        ["git", "-C", runtime["benchmark_root"], "rev-parse", "HEAD"], text=True
    ).strip()
    require(revision == "8f1084e3132a39270c3a13ebe37270a43ece2a01", "wrong official standard LIBERO revision")
    runtime_probe = bind_and_verify_runtime(runtime, os.environ.get("BENCHMARK_PYTHON", "python3"))
    print(json.dumps({"runtime_imports": runtime_probe}, indent=2), flush=True)
    from loongforge.evaluation.embodied.orchestrator import coordinator
    # Process-local policy only: no source edits, no registry monkeypatching.
    # repair_episodes_per_chunk=50 alone is NOT enough: slots_missing still
    # generates one-episode repair units. Disable both resume and repair paths.
    coordinator.MAX_ATTEMPTS = 1
    coordinator.MAX_REPAIR_ROUNDS = 0
    # Existing default stride is 20; stride10 keeps eight GPU servers + health
    # endpoints in 63400..63471, without changing the coordinator implementation.
    coordinator.PORT_STRIDE = 10
    result = coordinator.run(config, path)
    print(json.dumps(result, indent=2))
    validate_result(result)
    validate_records(output, plan)


if __name__ == "__main__":
    main()
PY

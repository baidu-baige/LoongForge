#!/usr/bin/env python3
# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0
"""Serial eight-GPU FP8 regression, with explicitly audited controls-only reuse.

Run on the provisioned GPU host/container, not through SSH. --dry-run prints the
commands without querying GPUs, importing torch, creating outputs or training.
Fresh runs require a new root. --controls-only reuses only independently verified
current-command PASS mains in an existing root; controls must always be fresh.
"""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

COUNTS = {"fastwam": 120, "pi05": 218, "xvla": 72, "gr00t_n1_7": 192}
SCENES = ("s1_bf16", "s2_online", "s3_loadbf16_fp8",
          "s4_loadfp8_nonresume", "s5_resume")
CONTROLS = ("c3_bf16_from_s1", "c4_bf16_from_s3")
SCRIPTS = {
    "fastwam": "run_fastwam_sft_ddp_finetune.sh",
    "pi05": "run_pi05_ddp_finetune.sh",
    "xvla": "run_xvla_ddp_finetune.sh",
    "gr00t_n1_7": "run_gr00t_n1_7_ddp_finetune.sh",
}
OPTIMIZERS = {"fastwam": "TorchFusedAdamW", "pi05": "AdamW",
              "xvla": "AdamW", "gr00t_n1_7": "TEFusedAdamW"}
FFN_PATTERNS = "core.video_expert.blocks.*.ffn,core.action_expert.blocks.*.ffn"
GROOT_FFN_PATTERNS = (
    "model.action_head.model.transformer_blocks.*.ff,"
    "model.action_head.vl_self_attention.transformer_blocks.*.ff"
)
GIB = 1024 ** 3
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)"
ITERATION = re.compile(r"iteration\s+(\d+)\s*/\s*(\d+)\s*\|")


def atomic_json(path, value):
    """Commit complete JSON, including directory fsync, never partial matrices."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_ipc_tmp_path(path):
    """Reserve room for multiprocessing's pymp-*/listener-* Unix sockets."""
    # Linux sockaddr_un.sun_path includes a terminating NUL (107 usable bytes).
    # Leave 40 bytes for generated directory and listener names.
    if len(os.fsencode(str(path))) + 40 > 107:
        raise ValueError(
            f"TMPDIR too long for multiprocessing Unix sockets: {path}. "
            "Use a short --output-root, e.g. /dev/shm/lf125_run."
        )


def safetensors_header(path):
    with Path(path).open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 128 * 1024 * 1024:
            raise ValueError("Invalid safetensors header size")
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("Truncated safetensors header")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def checkpoint_evidence(checkpoint, root, step, packed_count, require_training_state=True):
    checkpoint = Path(checkpoint).resolve()
    if not checkpoint.is_relative_to(root):
        raise ValueError(f"Checkpoint outside this run: {checkpoint}")
    meta = json.loads((checkpoint / "resume_meta.json").read_text())
    for key, expected in (("completed_steps", step), ("world_size", 8),
                          ("ckpt_format", "safetensors")):
        if meta.get(key) != expected:
            raise ValueError(f"Wrong resume metadata {key}: {meta.get(key)!r}")
    header, digest = safetensors_header(checkpoint / "model.safetensors")
    packed = {k.removesuffix(".fp8_data") for k in header if k.endswith(".fp8_data")}
    scales = {k.removesuffix(".fp8_scale_inv") for k in header
              if k.endswith(".fp8_scale_inv")}
    if len(packed) != packed_count or scales != packed:
        raise ValueError(f"Wrong packed data/scale coverage: {len(packed)}, expected {packed_count}")
    for key in packed:
        if header[key + ".fp8_scale_inv"]["dtype"] != "F32":
            raise ValueError(f"Wrong scale dtype: {key}")
        if key in header:
            raise ValueError(f"Dense/packed collision: {key}")
    if require_training_state and not (checkpoint / "training_state.pt").is_file():
        raise ValueError("Own non-ZeRO optimizer resumable training_state.pt missing")
    files = [{"path": str(p), "bytes": p.stat().st_size}
             for p in sorted(checkpoint.rglob("*")) if p.is_file()]
    return {"checkpoint": str(checkpoint), "resume_meta": meta,
            "fp8_tensor_count": len(packed), "header_sha256": digest,
            "header_metadata": header.get("__metadata__", {}), "files": files,
            "bytes": sum(f["bytes"] for f in files)}


def parse_metrics(log, jsonl=None, start=1, end=None):
    """Merge rank-zero console/JSONL; preserve all model-specific loss names."""
    records = {}
    text = Path(log).read_text(errors="replace")
    for line in text.splitlines():
        match = ITERATION.search(line)
        if not match:
            continue
        step, total = map(int, match.groups())
        record = {"iteration": step, "total": total}
        for field in line[match.end():].split("|"):
            field_match = re.fullmatch(r"\s*(.+?):\s*(" + NUMBER + r")\s*", field, re.I)
            if not field_match:
                continue
            key, value = field_match.groups()
            key = key.strip().replace(" ", "_")
            key = {
                "elapsed_time_per_iteration_(ms)": "elapsed_time_ms",
                "throughput_(samples/sec/per_device)": "throughput",
                "number_of_skipped_iterations": "skipped_iterations",
                "number_of_nan_iterations": "nan_iterations",
            }.get(key, key)
            record[key] = float(value)
        if step in records:
            raise ValueError(f"Duplicate iteration log {step}; fresh run required")
        records[step] = record
    if jsonl and Path(jsonl).is_file():
        seen = set()
        for line in Path(jsonl).read_text().splitlines():
            raw = json.loads(line)
            step = int(raw["step"])
            if step in seen:
                raise ValueError(f"Duplicate metrics.jsonl step {step}")
            seen.add(step)
            record = records.setdefault(step, {"iteration": step})
            for key, value in raw.items():
                if key == "step" or isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if key == "step_time":
                    record["elapsed_time_ms"] = value * 1000
                else:
                    record[{"lr": "learning_rate", "samples_per_sec": "throughput"}.get(key, key)] = value
    return [records[k] for k in sorted(records) if k >= start and (end is None or k <= end)]


def validate_run(row, model, scene, steps, root):
    """Fail closed on iterations, native masters, load coverage and strict resume."""
    start = steps + 1 if scene == SCENES[4] else 1
    end = steps * 2 if scene == SCENES[4] else steps
    log = Path(row["log"])
    text = log.read_text(errors="replace")
    metrics = parse_metrics(log, Path(row["output"]) / "metrics.jsonl", start, end)
    expected = list(range(start, end + 1))
    log_steps = [(int(m[1]), int(m[2])) for m in ITERATION.finditer(text)]
    if log_steps != [(k, end) for k in expected]:
        raise ValueError(f"Expected exactly new steps {start}..{end}; log has {log_steps}")
    if [r["iteration"] for r in metrics] != expected:
        raise ValueError("Incomplete new iteration metrics")
    # JSONL may have more precision, but must never mask nonfinite/skipped console evidence.
    console = parse_metrics(log, start=start, end=end)
    for record in console:
        if any(not math.isfinite(v) for v in record.values() if isinstance(v, (int, float))):
            raise ValueError("Nonfinite console iteration metric")
        if record.get("skipped_iterations", 0) or record.get("nan_iterations", 0):
            raise ValueError("Console reports skipped/NaN iterations")
    for record in metrics:
        if record.get("global_batch_size") != 64:
            raise ValueError("Global batch must be 8 GPUs x batch 8 x accumulation 1")
        for key, value in record.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"Nonfinite metric: step {record['iteration']} {key}")
        if record.get("skipped_iterations", 0) or record.get("nan_iterations", 0):
            raise ValueError("Nonzero skipped/NaN iterations")
        if not any(k == "loss" or k.endswith("_loss") or
                   (k.startswith("loss_") and k != "loss_scale") for k in record):
            raise ValueError("Missing model loss")
        if "grad_norm" not in record or record.get("elapsed_time_ms", 0) <= 0:
            raise ValueError("Missing gradient norm or positive iteration duration")
    primary = scene in SCENES[2:]
    conversion_counts = [int(v) for v in re.findall(
        r"FP8 Linear replacement summary: backend=te original_linear=\d+\s+fp8_linear=(\d+)\b",
        text)]
    if scene in SCENES[1:]:
        if not conversion_counts or set(conversion_counts) != {COUNTS[model]}:
            raise ValueError(f"Wrong/missing TE FP8 conversion count: {conversion_counts}")
        row["fp8_linear_count"] = COUNTS[model]
    elif conversion_counts:
        raise ValueError("BF16 case unexpectedly converted FP8 modules")
    if primary and "fp8_weight_master_dtype=native; training_dtype=bfloat16; coverage=FP8-only" not in text:
        raise ValueError("Missing native BF16 master optimizer evidence")
    if row.get("source_checkpoint"):
        if re.search(r"missing keys \([1-9]\d*\)|unexpected keys \([1-9]\d*\)|"
                     r"Skipped [1-9]\d* (?:GR00T-N1.7 tensors|shape-mismatched checkpoint keys)", text):
            raise ValueError("Checkpoint tensors missing, unexpected or skipped")
        for line in text.splitlines():
            if "Loaded GR00T-N1.7 checkpoint from " in line and re.search(
                    r"\b[1-9]\d* (?:skipped|missing|unexpected)\b", line):
                raise ValueError("Incomplete GR00T checkpoint loader coverage")
        if scene != SCENES[4]:
            command = row["command"]
            source_arg = command[command.index("--pretrained-checkpoint") + 1]
            if f"loading pretrained: {source_arg}" not in text:
                raise ValueError("Missing exact model-only pretrained source log")
            if "--resume" in command or "optimizer/scheduler/RNG state restored" in text:
                raise ValueError("Model-only case restored training state")
    if scene in (SCENES[3], CONTROLS[1]):
        marker = f"FP8 load verified: {COUNTS[model]} packed weights mapped and equal to checkpoint"
        if marker not in text:
            raise ValueError("Missing exact FP8 checkpoint loader verification")
        if "--resume" in row["command"]:
            raise ValueError("Model-only load unexpectedly resumed training")
    if scene == CONTROLS[1]:
        if "--no-fp8" not in row["command"] or row["command"][row["command"].index("--fp8-param") + 1] != "0":
            raise ValueError("BF16 codec control must disable FP8 and FP8 parameters")
    if scene == SCENES[4]:
        for marker in ("Resume model load verified:", "optimizer resumed successfully",
                       "scheduler resumed successfully", "optimizer/scheduler/RNG state restored",
                       "RNG state resumed successfully", row["resume_checkpoint"]):
            if marker not in text:
                raise ValueError("Missing strict resume evidence: " + marker)
        row["resume_scope"] = "strict model and optimizer/scheduler/RNG restore; not uninterrupted equivalence"
        row["dataloader_restore_warning"] = bool(re.search(
            r"dataloader state.*(?:ignored|not.*saved)|does not support load_state_dict", text, re.I))
    evidence = checkpoint_evidence(
        Path(row["output"]) / "checkpoints" / f"steps_{end}",
        root, end, COUNTS[model] if primary else 0,
        require_training_state=scene not in CONTROLS)
    if scene == CONTROLS[1]:
        row["bf16_codec_verified"] = True  # exact unpack/load marker + no packed output
    return metrics, evidence


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15)


def wait_idle(timeout):
    """Never kill jobs. Require the entire host's eight GPUs to be unused."""
    indices = smi("--query-gpu=index", "--format=csv,noheader").strip().splitlines()
    if [int(k.strip()) for k in indices] != list(range(8)):
        raise RuntimeError("Expected exactly GPUs 0..7 on this host")
    begin, last_report, consecutive = time.monotonic(), 0, 0
    while consecutive < 3:
        compute = smi("--query-compute-apps=pid,process_name,used_memory",
                      "--format=csv,noheader").strip()
        # pmon also catches graphics/other active processes missed by compute-apps.
        pmon = smi("pmon", "-c", "1", "-s", "m")
        active = [line for line in pmon.splitlines()
                  if line.strip() and not line.lstrip().startswith("#")
                  and len(line.split()) > 1 and line.split()[1].isdigit()]
        free_memory = [
            float(line.strip()) for line in
            smi("--query-gpu=memory.free", "--format=csv,noheader,nounits").splitlines()
            if line.strip()
        ]
        capacity_ready = len(free_memory) == 8 and min(free_memory) >= 30 * 1024
        if not compute and not active and capacity_ready:
            consecutive += 1
        else:
            consecutive = 0
            if time.monotonic() - last_report > 20:
                print("BLOCKED_GPU: waiting; no jobs will be killed:\n" +
                      compute + "\n" + "\n".join(active) +
                      f"\nfree_mib={free_memory}", flush=True)
                last_report = time.monotonic()
        if timeout and time.monotonic() - begin >= timeout:
            raise TimeoutError("BLOCKED_GPU: idle wait timeout")
        time.sleep(2)
    hardware = smi("--query-gpu=index,name,uuid,driver_version,memory.total,memory.used",
                   "--format=csv,noheader")
    return {"eight_cards_idle": True, "observed_at": time.time(), "hardware": hardware,
            "checks": "compute-apps and pmon, three consecutive empty checks; >=30 GiB free per GPU"}


def proc_session(pid):
    # /proc stat comm may contain spaces and parentheses.
    data = Path(f"/proc/{pid}/stat").read_text()
    return int(data[data.rfind(")") + 2:].split()[3])


def sample_worker(session, parent, stop, destination, interval):
    """Separate CPU observer process; never creates or substitutes a CPU model."""
    with Path(destination).open("x", buffering=1) as stream:
        while not Path(stop).exists() and Path(f"/proc/{parent}").exists():
            sample = {"time": time.time(), "gpu": [], "host": {}, "foreign_gpu_pids": []}
            try:
                rows = smi("--query-gpu=index,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits")
                for line in rows.strip().splitlines():
                    index, memory, utilization = [s.strip() for s in line.split(",")]
                    sample["gpu"].append({"index": int(index), "used_mib": float(memory),
                                          "utilization_percent": float(utilization)})
                if len(sample["gpu"]) != 8:
                    raise ValueError("Sampler did not observe eight GPUs")
                pmon = smi("pmon", "-c", "1", "-s", "m")
                pids = set()
                for line in pmon.splitlines():
                    fields = line.split()
                    if fields and not line.lstrip().startswith("#") and len(fields) > 1 and fields[1].isdigit():
                        pids.add(int(fields[1]))
                for pid in pids:
                    try:
                        if proc_session(pid) != session:
                            sample["foreign_gpu_pids"].append(pid)
                    except FileNotFoundError:
                        pass  # process ended between pmon and /proc
                    except (OSError, ValueError):
                        sample["foreign_gpu_pids"].append(pid)
                for line in Path("/proc/meminfo").read_text().splitlines():
                    key, value = line.split(":", 1)
                    if key in ("MemTotal", "MemAvailable", "SwapFree"):
                        sample["host"][key + "_kib"] = int(value.split()[0])
                rss = 0
                for entry in Path("/proc").iterdir():
                    if not entry.name.isdigit():
                        continue
                    try:
                        if proc_session(int(entry.name)) == session:
                            for line in (entry / "status").read_text().splitlines():
                                if line.startswith("VmRSS:"):
                                    rss += int(line.split()[1])
                    except (OSError, ValueError):
                        pass
                sample["host"]["training_session_rss_sum_kib"] = rss
            except Exception as exc:
                sample["error"] = str(exc)
            stream.write(json.dumps(sample, allow_nan=False) + "\n")
            time.sleep(interval)


def sampler_summary(path):
    samples = [json.loads(s) for s in Path(path).read_text().splitlines()]
    peaks = {}
    for sample in samples:
        for gpu in sample["gpu"]:
            key = str(gpu["index"])
            peaks[key] = max(peaks.get(key, 0), gpu["used_mib"])
    foreign = sorted({pid for s in samples for pid in s["foreign_gpu_pids"]})
    errors = [s["error"] for s in samples if "error" in s]
    return {
        "samples": len(samples), "per_gpu_peak_whole_memory_mib": peaks,
        "max_gpu_peak_whole_memory_mib": max(peaks.values()) if peaks else None,
        "host_peak_training_session_rss_sum_kib": max(
            (s["host"].get("training_session_rss_sum_kib", 0) for s in samples), default=0),
        "foreign_gpu_pids": foreign, "errors": errors,
        "exclusive_verified": bool(samples) and len(peaks) == 8 and not foreign and not errors,
        "scope": "sampled whole-device memory over launch/load/train/save; not allocator/rank peaks; "
                 "RSS sum double-counts shared pages; polling cannot exclude between-sample jobs",
    }


def selected_models(state):
    """Legacy matrices retain the full four-model scope."""
    models = state.get("selected_models", list(COUNTS))
    if (not isinstance(models, list) or not models or
            any(m not in COUNTS for m in models) or len(set(models)) != len(models)):
        raise ValueError("selected_models must be a nonempty list of unique known models")
    return models


def verify_case_artifacts(row, model, scene, steps, root, canonical=None):
    """Read-only audit; never repair rows or substitute freshly parsed evidence."""
    if row.get("status") != "PASS" or row.get("exitcode") != 0:
        raise ValueError("Reuse/audit requires PASS and successful process exit")
    expected_out = root / model / scene
    for key, expected in (("output", expected_out), ("log", expected_out / "train.log"),
                          ("samples_log", expected_out / "host_gpu_samples.jsonl")):
        if Path(row[key]).resolve() != expected or str(expected) != row[key]:
            raise ValueError(f"Wrong original root/case {key}")
    if canonical is not None:
        for key, value in canonical.items():
            if key not in ("status", "rng_pairing") and row.get(key) != value:
                raise ValueError(f"Not the current canonical case: {key}")
    end = steps * 2 if scene == SCENES[4] else steps
    checkpoint = expected_out / "checkpoints" / f"steps_{end}"
    if checkpoint.resolve() != checkpoint:
        raise ValueError("Checkpoint is not at the original case path")
    checked = copy.deepcopy(row)
    metrics, evidence = validate_run(checked, model, scene, steps, root)
    if metrics != row["metrics"] or evidence != row["evidence"]:
        raise ValueError("Stored evidence/metrics differ from artifacts")
    # validate_run also derives semantic flags; stored claims must agree.
    for key in ("fp8_linear_count", "resume_scope", "dataloader_restore_warning",
                "bf16_codec_verified"):
        if checked.get(key) != row.get(key):
            raise ValueError(f"Stored validation flag differs: {key}")
    sampling = sampler_summary(Path(row["samples_log"]))
    if sampling != row["sampling"]:
        raise ValueError("Stored GPU/host sampling differs from artifacts")
    if not sampling["exclusive_verified"]:
        raise ValueError("GPU/host sampling does not verify exclusivity")
    if row["performance_comparable"] != sampling["exclusive_verified"]:
        raise ValueError("Incorrect performance exclusivity flag")
    source_scene = (SCENES[0] if scene in (SCENES[2], CONTROLS[0]) else
                    SCENES[2] if scene in (SCENES[3], SCENES[4], CONTROLS[1]) else None)
    source = root / model / source_scene / "checkpoints" / f"steps_{steps}" if source_scene else None
    if row.get("source_scene") != source_scene or row.get("source_checkpoint") != (
            str(source) if source else None):
        raise ValueError("Wrong per-model checkpoint dependency")
    if source:
        if source.resolve() != source:
            raise ValueError("Source is not at the original dependency path")
        packed = COUNTS[model] if source_scene == SCENES[2] else 0
        source_evidence = checkpoint_evidence(source, root, steps, packed)
        if source_evidence != row["source_evidence"]:
            raise ValueError("Source evidence changed")
        if scene == SCENES[4]:
            resume = expected_out / "checkpoints" / f"steps_{steps}"
            if row["resume_checkpoint"] != str(resume) or resume.resolve() != resume:
                raise ValueError("Wrong resume checkpoint")
            copied = checkpoint_evidence(resume, root, steps, packed)
            if copied != row["resume_copy_evidence"]:
                raise ValueError("Resume copy evidence changed")
            sizes = lambda e, base: {
                str(Path(f["path"]).relative_to(base)): f["bytes"] for f in e["files"]}
            if (copied["header_sha256"] != source_evidence["header_sha256"] or
                    copied["resume_meta"] != source_evidence["resume_meta"] or
                    sizes(copied, resume) != sizes(source_evidence, source)):
                raise ValueError("Resume copy incomplete")
        else:
            command = row["command"]
            expected = source / "model.safetensors" if model == "fastwam" else source
            if command[command.index("--pretrained-checkpoint") + 1] != str(expected):
                raise ValueError("Wrong model-only command source")


def scope_fields(models, steps, controls, controls_only=False):
    mains, companions = len(SCENES) * len(models), len(CONTROLS) * len(models) if controls else 0
    return {"selected_models": list(models),
            "run_scope": "controls_only_verified_current_code" if controls_only else "fresh",
            "expected_main_cases": mains, "expected_main_new_steps": mains * steps,
            "expected_control_cases": companions, "expected_control_new_steps": companions * steps}


def prepare_controls_only(args, jobs):
    """Must be called under the framework lock, before any result modification."""
    path = args.output_root / "matrix.json"
    raw = path.read_bytes()
    state = json.loads(raw)
    if state.get("schema_version") != 1:
        raise ValueError("Unsupported matrix schema")
    for key, expected in (("framework_tree", str(args.framework_tree)),
                          ("output_root", str(args.output_root)), ("steps", args.steps)):
        if state.get(key) != expected:
            raise ValueError(f"Existing matrix mismatch: {key}")
    # Reject all partial/complete control reuse, including dangling symlinks.
    for model, scene, row, _ in jobs:
        out = Path(row["output"])
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Control output already exists: {out}")
        previous = state.get("controls", {}).get(model, {}).get(scene)
        # A full-run planner may have recorded untouched PENDING controls before
        # an unrelated main failed. These are plans, not reusable executions.
        if previous is not None and previous != row:
            raise ValueError(f"Control row is not an untouched current plan: {model}/{scene}")
    reused = []
    for model in args.models:
        for ordinal, scene in enumerate(SCENES):
            canonical, _ = build_case(args, model, scene, ordinal)
            row = state["matrix"][model][scene]
            verify_case_artifacts(row, model, scene, args.steps, args.output_root, canonical)
            reused.append({"model": model, "scene": scene, "output": row["output"],
                           "log": row["log"], "checkpoint": row["evidence"]["checkpoint"]})
    state.update(scope_fields(args.models, args.steps, True, True))
    state["reused_maincases"] = {
        "independently_verified": True, "source_matrix": str(path),
        "source_matrix_sha256": hashlib.sha256(raw).hexdigest(),
        "source_output_root": str(args.output_root),
        "scope": "existing current-command/assets/runtime PASS cases; artifacts re-read under framework lock",
        "cases": reused,
    }
    for model, scene, row, _ in jobs:
        state.setdefault("controls", {}).setdefault(model, {})[scene] = row
    return state


def asset_environment(args, model):
    assets = args.assets_root
    common = {"LOCAL_VLA_ARTIFACTS_ROOT": str(assets),
              "HF_HOME": os.environ.get("HF_HOME", "/ssd3/xiaojunping/hf_home"),
              "HF_DATASETS_CACHE": os.environ.get("HF_DATASETS_CACHE", "/ssd3/xiaojunping/hf_dcache")}
    locations = {
        "fastwam": {
            "DIFFSYNTH_MODEL_BASE_PATH": str(assets / "fastwam/models"),
            "DATASET_PATH": "/ssd3/xiaojunping/fastwam_data/libero_10_no_noops_lerobot",
            "TOKENIZER_PATH": str(assets / "fastwam/models/Wan-AI/Wan2.1-T2V-1.3B"),
            "ACTION_DIT_PRETRAINED_PATH": str(assets / "fastwam/models/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt"),
            "TEXT_EMBEDDING_CACHE_DIR": str(assets / "fastwam/datasets/text_embeds"),
        },
        "pi05": {"DATA_PATH": str(assets / "pi05/datasets/libero"),
                 "TOKENIZER_PATH": str(assets / "pi05/tokenizers/paligemma-3b-pt-224"),
                 "CHECKPOINT_PATH": str(assets / "pi05/models/pi05_base")},
        "xvla": {"DATA_PATH": "/ssd3/xiaojunping/xvla_data/0928_10am_new",
                 "TOKENIZER_PATH": str(assets / "xvla/models/X-VLA-WidowX"),
                 "CHECKPOINT_PATH": str(assets / "xvla/models/X-VLA-WidowX")},
        "gr00t_n1_7": {
            "DATA_PATH": "/ssd2/yexiaochuan/IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot",
            "CHECKPOINT_PATH": str(assets / "groot_n1_7/models/GR00T-N1.7-3B"),
            "COSMOS_LOCAL_PATH": str(assets / "groot_n1_7/models/Cosmos-Reason2-2B"),
            "TOKENIZER_PATH": str(assets / "groot_n1_7/models/Cosmos-Reason2-2B")},
    }
    common.update(locations[model])
    if args.asset_config:
        config = json.loads(args.asset_config.read_text())
        for section in ("common", model):
            for key, value in config.get(section, {}).items():
                if key not in common or not isinstance(value, str):
                    raise ValueError(f"Only known asset path environment keys allowed: {section}/{key}")
                if not Path(value).is_absolute():
                    raise ValueError(f"Asset path must be absolute: {value}")
                common[key] = value
    return common


def build_case(args, model, scene, ordinal):
    root, steps = args.output_root, args.steps
    out = root / model / scene
    primary = scene in SCENES[2:]
    fp8 = scene in SCENES[1:]
    end = 2 * steps if scene == SCENES[4] else steps
    source_scene = None
    if scene in (SCENES[2], CONTROLS[0]):
        source_scene = SCENES[0]
    elif scene in (SCENES[3], SCENES[4], CONTROLS[1]):
        source_scene = SCENES[2]
    source = root / model / source_scene / "checkpoints" / f"steps_{steps}" if source_scene else None
    flags = [
        "--train-iters", str(end), "--save-interval", str(steps),
        "--save-format", "safetensors", "--cuda-graph-impl", "none",
        "--log-interval", "1", "--loss-log-rank", "-1",
        "--per-device-batch-size", "8", "--gradient-accumulation-steps", "1",
        "--seed", str(args.seed), "--dtype", "bfloat16",
        "--optimizer", OPTIMIZERS[model], "--no-zero-optimizer",
        "--fp8-backend", "te", "--fp8-recipe", "blockwise",
        "--fp8-param", "1" if primary else "0",
        "--fp8-weight-master-dtype", "native",
        "--fp8" if fp8 else "--no-fp8",
    ]
    if scene in CONTROLS:
        # Controls are model-only comparisons, never resume dependencies.
        # Keep model checkpoints but avoid duplicating unused optimizer/RNG.
        flags += ["--no-save-training-state"]
    # Disable compile via documented CLI/dotlist, not environment feature switches.
    if model == "fastwam":
        flags += ["model.compile_vae_encode=false", "model.mot_compile_blocks=none"]
        if fp8:
            flags += ["--fp8-module-patterns", FFN_PATTERNS]
    elif model == "pi05":
        flags += ["model.compile_model=false", "model.compile_fullgraph=false"]
    elif model == "xvla":
        flags += ["model.enable_torch_compile=false"]
    elif model == "gr00t_n1_7":
        # Match the previously aligned run: convert the frozen backbone and
        # leave the trainable action head in BF16.
        flags += ["model.tune_llm=false", "model.tune_visual=false",
                  "model.tune_top_llm_layers=0"]
    if source:
        flags += ["--no-ddp-init-sync"]
        if scene == SCENES[4]:
            flags += ["--resume"]
        else:
            preload = source / "model.safetensors" if model == "fastwam" else source
            flags += ["--pretrained-checkpoint", str(preload)]
    command = ["bash", str(args.framework_tree / "examples/embodied" / model / SCRIPTS[model])] + flags
    assets = asset_environment(args, model)
    env = os.environ.copy()
    # Do not inherit a previous run's feature controls, outputs or model paths.
    for key in list(env):
        if key.startswith(("FP8_", "COAT_")) or key in (
            "PRETRAINED_CHECKPOINT", "MODEL_NAME", "TENSORBOARD_DIR", "XVLA_PROFILE",
            "TORCH_COMPILE_DISABLE", "TEXT_EMBEDDING_CACHE_DIR", "ACTION_DIT_PRETRAINED_PATH",
            "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
            "DATA_PATH", "DATASET_PATH", "TOKENIZER_PATH", "CHECKPOINT_PATH",
            "DIFFSYNTH_MODEL_BASE_PATH", "COSMOS_LOCAL_PATH"):
            env.pop(key)
    env.update(assets)
    # GR00T's launcher forces NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and deterministic
    # mode, which makes cuBLASLt reject FP8 wgrad GEMMs on the trainable action-head
    # FFN shapes. Allow nondeterministic TE algos for GR00T FP8 so a valid kernel
    # exists; the launcher keeps an already-set value instead of clobbering to 0.
    if model == "gr00t_n1_7" and fp8:
        env["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "1"
        env["NVTE_FP8_DUMMY_BIAS_GRAD"] = "1"
    env.update(
        LOONGFORGE_PATH=str(args.framework_tree),
        PYTHONPATH=str(args.framework_tree), PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        OUTPUT_DIR=str(out), TENSORBOARD_DIR=str(out / "tensorboard"),
        TMPDIR=str(out / "tmp"), TMP=str(out / "tmp"), TEMP=str(out / "tmp"),
        TORCHINDUCTOR_CACHE_DIR=str(out / "compile_cache/inductor"),
        TRITON_CACHE_DIR=str(out / "compile_cache/triton"),
        TORCH_EXTENSIONS_DIR=str(out / "compile_cache/extensions"),
        CUDA_CACHE_PATH=str(out / "compile_cache/cuda"),
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        GPUS_PER_NODE="8", NNODES="1", NODE_RANK="0",
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(args.master_port + ordinal),
        TRAIN_ITERS=str(end), SAVE_INTERVAL=str(steps), SEED=str(args.seed),
        PER_DEVICE_BATCH_SIZE="8", GRADIENT_ACCUMULATION_STEPS="1",
        NUM_WORKERS="0" if model == "fastwam" else "4",
    )
    row = {"status": "PENDING", "command": command, "output": str(out),
           "log": str(out / "train.log"), "samples_log": str(out / "host_gpu_samples.jsonl"),
           "source_scene": source_scene, "source_checkpoint": str(source) if source else None,
           "new_step_start": steps + 1 if scene == SCENES[4] else 1,
           "new_step_end": end, "seed": args.seed, "optimizer": OPTIMIZERS[model],
           "rng_pairing": "rng_unverified", "asset_environment": assets,
           "runtime_environment": {k: env[k] for k in (
               "LOONGFORGE_PATH", "TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
               "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "CUDA_VISIBLE_DEVICES")}}
    if scene == SCENES[4]:
        row["resume_checkpoint"] = str(out / "checkpoints" / f"steps_{steps}")
    return row, env


def capacity_guard(root, dependency_bytes, resume):
    # 60 GiB floor is an estimate, not a reservation. Budget a full copy for
    # resume plus output state and a 10 GiB safety margin when source is known.
    required = max(60 * GIB, dependency_bytes * (2 if resume else 1) + 10 * GIB)
    free = shutil.disk_usage(root).free
    result = {"free_bytes": free, "required_bytes": required,
              "estimate": "max(60 GiB, source-state bytes * (2 if resume else 1) + 10 GiB)"}
    if free < required:
        raise RuntimeError(f"BLOCKED_CAPACITY: {free/GIB:.1f} GiB free < {required/GIB:.1f} GiB estimated")
    return result


def run_case(args, model, scene, row, env, state, save):
    source = Path(row["source_checkpoint"]) if row["source_checkpoint"] else None
    if source:
        dep = state["matrix"][model][row["source_scene"]]
        if dep["status"] != "PASS":
            row.update(status="BLOCKED_DEPENDENCY", error=f"{model}/{row['source_scene']} not PASS")
            save()
            return
        expected = args.output_root / model / row["source_scene"] / "checkpoints" / f"steps_{args.steps}"
        if source.resolve() != expected:
            raise ValueError("Wrong checkpoint dependency")
        source_evidence = checkpoint_evidence(
            source, args.output_root, args.steps,
            COUNTS[model] if row["source_scene"] == SCENES[2] else 0)
        if source_evidence != dep["evidence"]:
            raise ValueError("Source checkpoint changed since validation")
        row["source_evidence"] = source_evidence
    row["capacity"] = capacity_guard(args.output_root, row.get("source_evidence", {}).get("bytes", 0),
                                     scene == SCENES[4])
    row["idle_evidence"] = wait_idle(args.idle_timeout)
    # Idle waiting can be long: re-check capacity immediately before allocation.
    row["capacity"] = capacity_guard(args.output_root, row.get("source_evidence", {}).get("bytes", 0),
                                     scene == SCENES[4])
    out = Path(row["output"])
    out.mkdir(parents=True, exist_ok=False)
    for key in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "TENSORBOARD_DIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    if scene == SCENES[4]:
        # Ordinary checkpoint copy into a fresh resume run; no edits to metadata,
        # optimizer, RNG or scheduler. Keep the original step-20 reference intact.
        shutil.copytree(source, row["resume_checkpoint"])
        copy_evidence = checkpoint_evidence(Path(row["resume_checkpoint"]), args.output_root,
                                             args.steps, COUNTS[model])
        if copy_evidence["header_sha256"] != row["source_evidence"]["header_sha256"]:
            raise ValueError("Resume copy header mismatch")
        original_sizes = {str(Path(f["path"]).relative_to(source)): f["bytes"]
                          for f in row["source_evidence"]["files"]}
        copied_sizes = {str(Path(f["path"]).relative_to(row["resume_checkpoint"])): f["bytes"]
                        for f in copy_evidence["files"]}
        if original_sizes != copied_sizes or copy_evidence["resume_meta"] != row["source_evidence"]["resume_meta"]:
            raise ValueError("Resume copy incomplete")
        row["resume_copy_evidence"] = copy_evidence
    row.update(status="RUNNING", started=time.time())
    save()
    sampler = None
    stop = out / "sampler.stop"
    with Path(row["log"]).open("x") as log:
        process = subprocess.Popen(row["command"], env=env, cwd=args.framework_tree,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        row["pid"] = process.pid
        save()
        try:
            sampler = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--sample-worker",
                 str(process.pid), str(os.getpid()), str(stop), row["samples_log"],
                 str(args.sample_interval)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            row["exitcode"] = process.wait()
        finally:
            # Never signal any training process or another user's jobs.
            stop.touch()
            if sampler is not None:
                try:
                    sampler.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    sampler.terminate()  # only our observer, never the training group
                    sampler.wait(timeout=10)
            row["finished"] = time.time()
    row["wall_seconds_including_startup_load_save"] = row["finished"] - row["started"]
    row["sampling"] = sampler_summary(Path(row["samples_log"]))
    if row["exitcode"] != 0:
        row["exception_tail"] = Path(row["log"]).read_text(errors="replace")[-16000:]
        raise RuntimeError(f"Training exit {row['exitcode']}; inspect {row['log']}")
    metrics, evidence = validate_run(row, model, scene, args.steps, args.output_root)
    row.update(metrics=metrics, evidence=evidence, status="PASS",
               performance_comparable=row["sampling"]["exclusive_verified"])
    atomic_json(out / "case_metrics.json", {"metrics": metrics, "sampling": row["sampling"]})
    save()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--framework-tree", type=Path, required=True)
    cli.add_argument("--output-root", type=Path, required=True)
    cli.add_argument("--steps", type=int, default=20, help="New steps per case; resume runs steps+1..2*steps")
    cli.add_argument("--models", nargs="+", choices=list(COUNTS), default=list(COUNTS))
    cli.add_argument("--companion-controls", action="store_true", help="Two extra BF16 controls per selected model AFTER its five main cases")
    cli.add_argument("--controls-only", action="store_true", help="Audit/reuse selected PASS mains in existing root; run only fresh BF16 controls")
    cli.add_argument("--assets-root", type=Path, default=Path(os.environ.get(
        "LOCAL_VLA_ARTIFACTS_ROOT", "/ssd2/loongforge_embodied_ci/vla_artifacts")))
    cli.add_argument("--asset-config", type=Path, help="JSON common/model mappings of known asset environment paths")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--idle-timeout", type=float, default=0, help="Seconds, 0 waits indefinitely without killing jobs")
    cli.add_argument("--sample-interval", type=float, default=1)
    cli.add_argument("--master-port", type=int, default=29700)
    cli.add_argument("--dry-run", action="store_true")
    return cli


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--sample-worker":
        session, parent, stop, destination, interval = sys.argv[2:]
        sample_worker(int(session), int(parent), stop, destination, float(interval))
        return 0
    args = parser().parse_args()
    args.framework_tree = args.framework_tree.resolve()
    args.output_root = args.output_root.resolve()
    args.assets_root = args.assets_root.resolve()
    if len(set(args.models)) != len(args.models):
        raise ValueError("--models must not contain duplicates")
    if args.controls_only:
        args.companion_controls = True
    if args.steps <= 0 or args.sample_interval <= 0 or args.idle_timeout < 0:
        raise ValueError("steps/sample-interval must be positive; idle-timeout nonnegative")
    if not 1024 <= args.master_port <= 65535 - 28:
        raise ValueError("master-port range must accommodate 28 cases")
    if args.output_root.is_relative_to(args.framework_tree):
        raise ValueError("Output must be outside the framework tree")
    cases = [] if args.controls_only else [(m, s) for m in args.models for s in SCENES]
    if args.companion_controls:
        cases += [(m, s) for m in args.models for s in CONTROLS]
    state = {"schema_version": 1, "framework_tree": str(args.framework_tree),
             "output_root": str(args.output_root), "steps": args.steps,
             **scope_fields(args.models, args.steps, args.companion_controls, args.controls_only),
             "precision_scope": "Training-loss curves, not task accuracy; seed requested but RNG/input/noise pairing unverified",
             "matrix": {m: {} for m in args.models}, "controls": {m: {} for m in args.models}}
    jobs = []
    for i, (model, scene) in enumerate(cases):
        script = args.framework_tree / "examples/embodied" / model / SCRIPTS[model]
        if not script.is_file():
            raise FileNotFoundError(script)
        row, env = build_case(args, model, scene, i)
        state["controls" if scene in CONTROLS else "matrix"][model][scene] = row
        jobs.append((model, scene, row, env))
    if args.dry_run:
        if args.controls_only:
            state["reused_maincases"] = {"independently_verified": False,
                                        "scope": "dry-run plan only; audit required under lock before reuse"}
        print(json.dumps(state, indent=2))
        return 0
    for _, _, _, env in jobs:
        validate_ipc_tmp_path(env["TMPDIR"])
    if args.output_root.exists() and not args.controls_only:
        raise FileExistsError("Non-adopting harness requires a NEW output root")
    # One coordinator per deployed tree, even when result directories differ.
    with (args.framework_tree / ".fp8_regression.lock").open("a+") as lock_stream:
        try:
            fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another FP8 regression coordinator owns this framework tree") from exc
        return execute_jobs(args, state, jobs, lock_stream)


def execute_jobs(args, state, jobs, lock_stream):
    """The caller holds the framework lock for this entire execution."""
    lock_stream.seek(0)
    lock_stream.truncate()
    lock_stream.write(f"{os.getpid()}\n")
    lock_stream.flush()
    if args.controls_only:
        state = prepare_controls_only(args, jobs)
    # Fail rather than allow the GR00T wrapper to build/edit production sources.
    if "gr00t_n1_7" in args.models:
        subprocess.run([sys.executable, "-c", "import gr00t_n1_7_op"], check=True,
                       cwd=args.framework_tree)
    if not args.controls_only:
        args.output_root.mkdir(parents=True, exist_ok=False)
    save = lambda: atomic_json(args.output_root / "matrix.json", state)
    save()
    for model, scene, row, env in jobs:
        try:
            run_case(args, model, scene, row, env, state, save)
        except (Exception, KeyboardInterrupt) as exc:
            message = str(exc) or "Interrupted; training jobs were NOT killed"
            row.update(status="BLOCKED_CAPACITY" if "BLOCKED_CAPACITY" in message else
                       "BLOCKED_GPU" if "BLOCKED_GPU" in message else "FAIL", error=message)
            save()
            if isinstance(exc, KeyboardInterrupt):
                raise
        print(model, scene, row["status"], row.get("error", ""), flush=True)
        save()
        if row["status"] != "PASS":
            # Stop after a failed case instead of repeatedly launching into
            # resource contention or continuing a known-invalid matrix.
            return 1
    passed = sum(state["matrix"][m][s]["status"] == "PASS" for m in args.models for s in SCENES)
    expected = state["expected_main_cases"]
    print(f"{state['run_scope']} selected main cases: {passed}/{expected}; "
          f"{args.output_root / 'matrix.json'}", flush=True)
    controls_ok = not args.companion_controls or all(
        state["controls"][m][s]["status"] == "PASS" for m in args.models for s in CONTROLS)
    return 0 if passed == expected and controls_ok else 1


if __name__ == "__main__":
    sys.exit(main())

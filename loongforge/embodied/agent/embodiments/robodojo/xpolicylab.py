# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""XPolicyLab bridge so LoongForge's direct-drive agent runs inside RoboDojo's official ``robodojo.sh eval``.

RoboDojo's ``src/eval_client/eval_env.py`` imports ``XPolicyLab.policy.<POLICY>.deploy``
and invokes ``eval_one_episode(TASK_ENV=self, model_client=self.model_client)``.
This module provides:

- :func:`eval_one_episode` / :func:`eval_one_episode_batch` wrapping ``TASK_ENV``
  with :class:`RoboDojoTaskEnvAdapter` and driving it through :class:`ToolCallPlanner`.
- :func:`install_xpolicylab_policy` to scaffold the minimal ``XPolicyLab/policy/<name>/``
  directory expected by ``scripts/robodojo.sh`` (``deploy.py``, ``deploy.yml``,
  ``model.py``, ``eval.sh``, ``setup_eval_policy_server.sh``, ``setup_eval_env_client.sh``).

Runtime configuration is read from environment variables:

- ``LOONGFORGE_AGENT_PRESET``: optional preset (``gpt-6-astra`` or ``deepseek-v4.1-flash``)
- ``LOONGFORGE_AGENT_MODEL``: model ID (overrides preset)
- ``LOONGFORGE_AGENT_API_STYLE``: ``chat`` or ``responses`` (overrides preset)
- ``LOONGFORGE_AGENT_BASE_URL``: OpenAI-compatible base URL (falls back to ``OPENAI_BASE_URL``)
- ``LOONGFORGE_AGENT_API_KEY_ENV``: env var name holding the API key (default ``OPENAI_API_KEY``)
- ``LOONGFORGE_AGENT_REASONING_EFFORT``: e.g. ``low`` / ``medium`` / ``high``
- ``LOONGFORGE_AGENT_MAX_TURNS``: max LLM turns per episode (default ``100``)
- ``LOONGFORGE_AGENT_MAX_IMAGE_MESSAGES``: image history window (default from preset or ``2``)
- ``LOONGFORGE_AGENT_DEPTH``: ``1`` / ``true`` to enable depth tools (default ``0`` = RGB-only)
- ``LOONGFORGE_AGENT_OUT``: directory for LoongForge episode artifacts & ``results.jsonl``
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Mapping, Optional

from loongforge.embodied.agent.core.recorder import Recorder
from loongforge.embodied.agent.core.segmenter import SegmenterClient
from loongforge.embodied.agent.core.types import EpisodeResult, EpisodeSpec
from loongforge.embodied.agent.embodiments.robodojo.env import RoboDojoTaskEnvAdapter
from loongforge.embodied.agent.planners.llm import MODEL_PRESETS, LLMClient, LLMConfig
from loongforge.embodied.agent.planners.tool_call import ToolCallPlanner


def config_from_env(env: Optional[Mapping[str, str]] = None) -> tuple[LLMConfig, int, bool, Path]:
    """Resolve ``(LLMConfig, max_turns, enable_depth, out_dir)`` from environment variables."""
    mapping = os.environ if env is None else env
    preset_name = (mapping.get("LOONGFORGE_AGENT_PRESET") or "").strip().lower()
    preset = dict(MODEL_PRESETS.get(preset_name, {}))
    if preset_name and not preset:
        raise ValueError(f"unknown LOONGFORGE_AGENT_PRESET {preset_name!r}; choose from {sorted(MODEL_PRESETS)}")

    model = mapping.get("LOONGFORGE_AGENT_MODEL") or preset.get("model")
    if not model:
        raise ValueError("set LOONGFORGE_AGENT_MODEL or LOONGFORGE_AGENT_PRESET")

    api_style = mapping.get("LOONGFORGE_AGENT_API_STYLE") or preset.get("api_style", "chat")
    reasoning_effort = mapping.get("LOONGFORGE_AGENT_REASONING_EFFORT")
    if reasoning_effort is None:
        reasoning_effort = preset.get("reasoning_effort")
    elif reasoning_effort == "":
        reasoning_effort = None

    api_key_env = mapping.get("LOONGFORGE_AGENT_API_KEY_ENV") or "OPENAI_API_KEY"
    base_url = mapping.get("LOONGFORGE_AGENT_BASE_URL") or mapping.get("OPENAI_BASE_URL")
    max_img_raw = mapping.get("LOONGFORGE_AGENT_MAX_IMAGE_MESSAGES")
    max_image_messages = int(max_img_raw) if max_img_raw else int(preset.get("max_image_messages", 0))
    temp_raw = mapping.get("LOONGFORGE_AGENT_TEMPERATURE")
    temperature = float(temp_raw) if temp_raw else None
    max_tok_raw = mapping.get("LOONGFORGE_AGENT_MAX_TOKENS")
    max_tokens = int(max_tok_raw) if max_tok_raw else None

    max_turns = int(mapping.get("LOONGFORGE_AGENT_MAX_TURNS") or 100)
    depth_flag = (mapping.get("LOONGFORGE_AGENT_DEPTH") or "0").strip().lower()
    enable_depth = depth_flag in ("1", "true", "yes", "on")
    out_dir = Path(mapping.get("LOONGFORGE_AGENT_OUT") or "runs/robodojo_xpolicylab")

    cfg = LLMConfig(
        model=model,
        base_url=base_url,
        api_key=mapping.get(api_key_env),
        api_style=api_style,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        max_tokens=max_tokens,
        max_image_messages=max_image_messages,
    )
    return cfg, max_turns, enable_depth, out_dir


def eval_one_episode(
    TASK_ENV: Any,
    model_client: Any = None,
    *,
    llm: Optional[Any] = None,
    max_turns: Optional[int] = None,
    enable_depth: Optional[bool] = None,
    out_dir: Optional[os.PathLike | str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> EpisodeResult:
    """XPolicyLab ``eval_one_episode`` entry point backed by LoongForge's direct-drive agent."""
    del model_client  # policy server is a no-op; the LLM runs directly in the agent loop
    if llm is None:
        cfg, env_max_turns, env_depth, env_out = config_from_env(env)
        llm = LLMClient(cfg)
        turns_limit = env_max_turns if max_turns is None else max_turns
        use_depth = env_depth if enable_depth is None else enable_depth
        root_out = Path(out_dir) if out_dir is not None else env_out
    else:
        turns_limit = 100 if max_turns is None else max_turns
        use_depth = False if enable_depth is None else enable_depth
        root_out = Path(out_dir or "runs/robodojo_xpolicylab")

    task_name = str(getattr(TASK_ENV, "task_name", "unknown_task"))
    env_seeds = getattr(TASK_ENV, "env_seeds", None)
    layout_id = int(env_seeds[0]) if env_seeds else 0
    spec = EpisodeSpec("robodojo", task_name, layout_id)

    root_out.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(root_out / spec.tag)
    adapter = RoboDojoTaskEnvAdapter(TASK_ENV, env_idx=0, enable_depth=use_depth)
    sam3_url = (os.environ if env is None else env).get("LOONGFORGE_AGENT_SAM3_ENDPOINT", "").strip()
    perception_options = {"segmenter": SegmenterClient(sam3_url)} if sam3_url else {}
    planner = ToolCallPlanner(llm, max_turns=turns_limit, **perception_options)
    result = planner.run(adapter, spec, recorder)

    record = result.to_dict()
    recorder.result(record)
    with open(root_out / "results.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return result


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any = None) -> EpisodeResult:
    """Batch entry point required by RoboDojo; enforces ``num_envs == 1``."""
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(
            f"LoongForge agent requires eval_batch=false (num_envs=1), got num_envs={num_envs}"
        )
    return eval_one_episode(TASK_ENV, model_client)


def install_xpolicylab_policy(
    xpolicylab_root: os.PathLike | str,
    policy_name: str = "LoongForge_Agent",
    *,
    loongforge_root: Optional[os.PathLike | str] = None,
) -> Path:
    """Scaffold ``XPolicyLab/policy/<policy_name>/`` for ``bash scripts/robodojo.sh eval``."""
    policy_dir = Path(xpolicylab_root).resolve() / "policy" / policy_name
    policy_dir.mkdir(parents=True, exist_ok=True)
    lf_root = Path(loongforge_root).resolve() if loongforge_root else Path(__file__).resolve().parents[5]

    (policy_dir / "__init__.py").write_text("", encoding="utf-8")
    (policy_dir / "deploy.py").write_text(
        '"""LoongForge direct-drive agent bridge for RoboDojo / XPolicyLab."""\n\n'
        "from loongforge.embodied.agent.embodiments.robodojo.xpolicylab import (\n"
        "    eval_one_episode,\n"
        "    eval_one_episode_batch,\n"
        ")\n\n"
        '__all__ = ["eval_one_episode", "eval_one_episode_batch"]\n',
        encoding="utf-8",
    )
    (policy_dir / "model.py").write_text(
        '"""No-op policy-server model; the LLM agent runs inside eval_one_episode."""\n\n'
        "class Model:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        pass\n\n"
        "    def reset(self):\n"
        "        return None\n\n"
        "    def eval(self, *args, **kwargs):\n"
        "        return {}\n",
        encoding="utf-8",
    )
    (policy_dir / "deploy.yml").write_text(
        f"policy_name: {policy_name}\n"
        "protocol: ws\n"
        "host: localhost\n"
        "port: 6000\n"
        "bench_name: null\n"
        "task_name: null\n"
        "ckpt_name: null\n"
        "env_cfg_type: null\n"
        "seed: null\n"
        "action_type: joint\n"
        "gpu_id: null\n"
        "eval_batch: false\n",
        encoding="utf-8",
    )

    server_sh = policy_dir / "setup_eval_policy_server.sh"
    server_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "port=${9:-6000}\n"
        "host=${10:-localhost}\n"
        f'export PYTHONPATH="{lf_root}:${{PYTHONPATH:-}}"\n'
        f'python -m client_server.ws.model_server --policy_name "{policy_name}" --host "${{host}}" --port "${{port}}"\n',
        encoding="utf-8",
    )
    client_sh = policy_dir / "setup_eval_env_client.sh"
    client_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "task_name=$2\n"
        "env_cfg_type=$4\n"
        "seed=$6\n"
        "env_gpu_id=$7\n"
        "additional_info=$9\n"
        "port=${10}\n"
        "host=${11:-localhost}\n"
        f'export PYTHONPATH="{lf_root}:${{PYTHONPATH:-}}"\n'
        'ROBODOJO_ROOT="${ROBODOJO_ROOT:-$(cd ../.. && pwd)}"\n'
        'bash "${ROBODOJO_ROOT}/scripts/eval_policy.sh" \\\n'
        f'  "${{task_name}}" "${{env_cfg_type}}" "${{env_gpu_id}}" "{policy_name}" \\\n'
        '  "${port}" "${host}" "${additional_info}" "${seed}"\n',
        encoding="utf-8",
    )
    eval_sh = policy_dir / "eval.sh"
    eval_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'bash "${SCRIPT_DIR}/setup_eval_policy_server.sh" "$@" &\n'
        "SERVER_PID=$!\n"
        'trap "kill ${SERVER_PID} 2>/dev/null || true" EXIT\n'
        "sleep 2\n"
        'bash "${SCRIPT_DIR}/setup_eval_env_client.sh" "$@"\n',
        encoding="utf-8",
    )
    for script in (server_sh, client_sh, eval_sh):
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return policy_dir

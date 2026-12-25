# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Agent backends: how a skill prompt is executed.

A backend is intentionally small — it runs one skill prompt in the transplant
tree and tees everything to a per-skill log.  ``claude`` and ``codex`` are
convenience wrappers; ``command`` lets a host plug in any runner (including a
deterministic fake agent in tests).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .skills import SkillPrompt

__all__ = [
    "AgentBackend",
    "AgentResult",
    "BuiltinAgent",
    "ClaudeBackend",
    "CodexBackend",
    "CommandBackend",
    "ManualBackend",
    "NullBackend",
    "resolve_backend",
]


@dataclass(frozen=True)
class AgentResult:
    backend: str
    returncode: int
    log_path: Path
    duration_s: float
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "returncode": self.returncode,
            "log_path": str(self.log_path),
            "duration_s": round(self.duration_s, 3),
            "error": self.error,
        }


class AgentBackend(Protocol):
    name: str

    def run(self, prompt: SkillPrompt, cwd: Path, timeout_s: int) -> AgentResult:
        ...


class NullBackend:
    """No agent available: record a ready-to-run prompt and fail clearly."""

    def __init__(self, reason: str = "no agent backend configured") -> None:
        self.name = "none"
        self.reason = reason

    def run(self, prompt: SkillPrompt, cwd: Path, timeout_s: int) -> AgentResult:
        log_path = _log_path(prompt)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            f"[rsi] {self.reason}\n"
            f"[rsi] prompt: {prompt.md_path}\n"
            f"[rsi] structured payload: {prompt.json_path}\n",
            encoding="utf-8",
        )
        return AgentResult(self.name, 127, log_path, 0.0, self.reason)


class ManualBackend:
    """The current IDE agent executes the prompt out-of-band.

    Use this when the RSI runs inside an agent session that has the Skill tool
    (or is already following the skill card): the scheduler still owns intake,
    preflight, dataset flattening, gates and reporting, while the prompt is the
    hand-off artifact.  It returns success; the gates decide whether the work
    actually landed.
    """

    def __init__(self) -> None:
        self.name = "manual"

    def run(self, prompt: SkillPrompt, cwd: Path, timeout_s: int) -> AgentResult:
        log_path = _log_path(prompt)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "[rsi] execution is out-of-band (current IDE agent).\n"
            f"[rsi] prompt: {prompt.md_path}\n"
            f"[rsi] structured payload: {prompt.json_path}\n"
            "[rsi] the scheduler validates the landing and the artifact after this point.\n",
            encoding="utf-8",
        )
        return AgentResult(self.name, 0, log_path, 0.0)


class CommandBackend:
    """Run an arbitrary command template.

    Placeholders: ``{prompt_file}``, ``{prompt_json}``, ``{skill}``, ``{cwd}``.
    When the template has no prompt placeholder, the markdown prompt path is
    appended; with ``stdin_prompt=True`` the prompt is fed on stdin instead.
    """

    def __init__(
        self,
        command: Sequence[str] | str,
        *,
        name: str = "command",
        stdin_prompt: bool = False,
    ) -> None:
        self.command = shlex.split(command) if isinstance(command, str) else list(command)
        if not self.command:
            raise ValueError("empty agent command")
        self.name = name
        self.stdin_prompt = stdin_prompt

    def run(self, prompt: SkillPrompt, cwd: Path, timeout_s: int) -> AgentResult:
        log_path = _log_path(prompt)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = [self._substitute(part, prompt, cwd) for part in self.command]

        uses_placeholder = any(
            placeholder in part
            for part in self.command
            for placeholder in ("{prompt_file}", "{prompt_json}", "{prompt}", "{skill}", "{cwd}")
        )
        if not uses_placeholder and not self.stdin_prompt:
            argv.append(str(prompt.md_path))

        env = os.environ.copy()
        env.update(
            {
                "RSI_SKILL": prompt.skill,
                "RSI_PROMPT_JSON": str(prompt.json_path),
                "RSI_PROMPT_MD": str(prompt.md_path),
                "RSI_RUN_DIR": str(prompt.payload["run_dir"]),
            }
        )

        started = time.monotonic()
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                log.write(f"[rsi] backend={self.name}\n[rsi] argv={argv!r}\n[rsi] cwd={cwd}\n\n")
                log.flush()
                completed = subprocess.run(
                    argv,
                    cwd=str(cwd),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    input=prompt.text if self.stdin_prompt else None,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                )
            return AgentResult(self.name, completed.returncode, log_path, time.monotonic() - started)
        except subprocess.TimeoutExpired:
            return AgentResult(
                self.name, 124, log_path, time.monotonic() - started, f"timed out after {timeout_s}s"
            )
        except FileNotFoundError as exc:
            return AgentResult(self.name, 127, log_path, time.monotonic() - started, str(exc))
        except OSError as exc:
            return AgentResult(self.name, 126, log_path, time.monotonic() - started, str(exc))

    def _substitute(self, part: str, prompt: SkillPrompt, cwd: Path) -> str:
        return (
            part.replace("{prompt_file}", str(prompt.md_path))
            .replace("{prompt_json}", str(prompt.json_path))
            .replace("{prompt}", str(prompt.md_path))
            .replace("{skill}", prompt.skill)
            .replace("{cwd}", str(cwd))
        )


class ClaudeBackend(CommandBackend):
    def __init__(self, extra_args: Sequence[str] = ()) -> None:
        super().__init__(
            ["claude", "-p", "--permission-mode", "bypassPermissions", *extra_args],
            name="claude",
            stdin_prompt=True,
        )


class CodexBackend(CommandBackend):
    def __init__(self, extra_args: Sequence[str] = ()) -> None:
        super().__init__(
            ["codex", "exec", "--full-auto", "-", *extra_args],
            name="codex",
            stdin_prompt=True,
        )


def resolve_backend(name: str = "auto", command: str | Sequence[str] | None = None) -> AgentBackend:
    normalized = (name or "auto").strip().lower()

    if normalized == "none":
        return NullBackend()
    if normalized == "manual":
        return ManualBackend()
    if normalized == "builtin":
        from .builtin import BuiltinAgent
        return BuiltinAgent()
    if normalized == "command":
        if not command:
            return NullBackend("--agent command requires --agent-cmd")
        return CommandBackend(command)
    if normalized == "claude":
        if shutil.which("claude"):
            return ClaudeBackend()
        return NullBackend("claude CLI not found on PATH")
    if normalized == "codex":
        if shutil.which("codex"):
            return CodexBackend()
        return NullBackend("codex CLI not found on PATH")

    # auto
    if shutil.which("claude"):
        return ClaudeBackend()
    if shutil.which("codex"):
        return CodexBackend()
    return NullBackend("neither claude nor codex is on PATH; pass --agent-cmd")


def _log_path(prompt: SkillPrompt) -> Path:
    return Path(prompt.payload["run_dir"]) / "logs" / f"{prompt.skill}.agent.log"

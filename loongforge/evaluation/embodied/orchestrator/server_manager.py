# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Utilities for the LoongForge VLA evaluation module."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen


class ManagedServer:
    """Provide ManagedServer behavior.

    In *external* mode (``server.external_url`` set) the orchestrator does not own
    a server: it connects to a shared, already-running one. So start/ensure/stop
    become no-ops -- in particular ``ensure_running`` must NOT restart, otherwise a
    health blip on one sim would kill the server the other sims are using.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        """Run __init__."""
        self.args = args
        self.process: subprocess.Popen | None = None
        self.external = bool(getattr(args, "external_url", ""))

    @property
    def health_url(self) -> str:
        """Run health_url."""
        return f"http://{self.args.host}:{self.args.health_port}/healthz"

    def start(self) -> None:
        """Start the policy server, retrying transient port-bind failures.

        Consecutive ``sweep`` entries stop one server and immediately start the
        next one on the same port. The listening socket occasionally survives
        the old process long enough to make the new bind fail with
        ``EADDRINUSE``; retrying is safe because the server never became
        healthy. Other startup failures are raised immediately.

        In external mode the orchestrator does not own a server, so there is
        nothing to start.
        """
        if self.external:
            return
        attempts = 3
        for attempt in range(attempts):
            self.process = start_server(self.args)
            try:
                wait_healthz(self.health_url, self.args.server_start_timeout_sec, self.process)
                return
            except RuntimeError:
                self.stop()
                if attempt + 1 >= attempts or not self._bind_failed():
                    raise
                time.sleep(2.0 * (attempt + 1))

    def _bind_failed(self) -> bool:
        """Return True when the server log shows a transient port-bind error."""
        log_path = Path(self.args.server_log)
        try:
            with log_path.open("rb") as file:
                file.seek(0, os.SEEK_END)
                file.seek(max(0, file.tell() - 8192))
                tail = file.read().decode("utf-8", errors="replace").lower()
        except OSError:
            return False
        return "address already in use" in tail or "eaddrinuse" in tail

    def ensure_running(self) -> None:
        """Run ensure_running."""
        if self.external:
            return
        if self.process is None or self.process.poll() is not None:
            self.stop()
            self.start()
            return
        try:
            with urlopen(self.health_url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        self.stop()
        self.start()

    def stop(self) -> None:
        """Run stop."""
        if self.external or self.process is None:
            return
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=15)
        self.process = None


def wait_healthz(url: str, timeout_sec: float, process: subprocess.Popen | None) -> None:
    """Run wait_healthz."""
    deadline = time.time() + timeout_sec
    last_error = None
    while time.time() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Policy server exited before healthy: {process.returncode}")
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception as exc:
            last_error = exc
        time.sleep(1)
    raise TimeoutError(f"Policy server did not become healthy at {url}: {last_error}")


def ensure_libero_config(args: argparse.Namespace) -> None:
    """Run ensure_libero_config."""
    if not args.libero_config_path:
        return
    config_dir = Path(args.libero_config_path)
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "config.yaml"
    if not config_file.exists():
        root = Path(os.environ.get("LIBERO_ROOT", "/workspace/LIBERO")) / "libero" / "libero"
        config_file.write_text(
            f"benchmark_root: {root}\n"
            f"bddl_files: {root}/bddl_files\n"
            f"init_states: {root}/init_files\n"
            f"datasets: {root}/../datasets\n"
            f"assets: {root}/assets\n",
            encoding="utf-8",
        )
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)


def _prepend_library_path(env: dict[str, str], path: str, prepend: bool = True) -> None:
    """Insert ``path`` into LD_LIBRARY_PATH without leaving empty entries."""
    if not path:
        return
    parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    if path in parts:
        parts.remove(path)
    (parts.insert(0, path) if prepend else parts.append(path))
    env["LD_LIBRARY_PATH"] = ":".join(parts)


def _driver_stub_dir(path: str) -> bool:
    """True when ``path`` contains a zero-byte libcuda.so.1 stub.

    Some base images ship empty ``/usr/lib64/libcuda.so.1`` placeholders; putting
    that directory first makes CUDA init fail and models silently fall back to
    CPU. Never prioritise such a directory over the real driver path.
    """
    stub = Path(path) / "libcuda.so.1"
    return stub.is_file() and stub.stat().st_size == 0


def apply_runtime_env(args: argparse.Namespace, env: dict[str, str]) -> None:
    """Run apply_runtime_env."""
    if args.ld_library_path:
        _prepend_library_path(env, args.ld_library_path)
    # Keep /usr/lib64 reachable, but do not shadow the real driver when this
    # image only has empty libcuda stubs there (observed on a shared A800 image).
    _prepend_library_path(env, "/usr/lib64", prepend=not _driver_stub_dir("/usr/lib64"))
    if args.mujoco_gl:
        env["MUJOCO_GL"] = args.mujoco_gl
    if args.pyopengl_platform:
        env["PYOPENGL_PLATFORM"] = args.pyopengl_platform
    if args.libero_config_path:
        env["LIBERO_CONFIG_PATH"] = args.libero_config_path


def start_server(args: argparse.Namespace, env_overrides: dict[str, str] | None = None) -> subprocess.Popen:
    """Run start_server."""
    eval_root = Path(args.eval_root).resolve()
    loongforge_root = Path(args.loongforge_root).resolve() if args.loongforge_root else eval_root.parent
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    env["PYTHONPATH"] = f"{loongforge_root}:{eval_root}:{env.get('PYTHONPATH', '')}"
    apply_runtime_env(args, env)
    ensure_libero_config(args)

    if args.server_kind in {"loongforge", "pi05", "loongforge_pi05"}:
        command = [
            args.server_python,
            "-m",
            "loongforge.evaluation.embodied.servers.loongforge_server",
            "--config",
            args.config,
        ]
    elif args.server_kind == "duort":
        command = [
            args.server_python,
            "-m",
            "loongforge.evaluation.embodied.servers.duort_server",
            "--config",
            args.config,
        ]
    elif args.server_kind == "mock":
        command = [
            args.server_python,
            "-m",
            "loongforge.evaluation.embodied.servers.mock_server",
            "--port",
            str(args.port),
            "--health-port",
            str(args.health_port),
            "--action-dim",
            str(args.action_dim),
        ]
    else:
        raise ValueError(f"Unsupported model backend for LoongForge eval: {args.server_kind!r}")
    Path(args.server_log).parent.mkdir(parents=True, exist_ok=True)
    log = open(args.server_log, "a", buffering=1)
    return subprocess.Popen(
        command,
        cwd=str(eval_root),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def build_argparser() -> argparse.ArgumentParser:
    """Run build_argparser."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="")
    parser.add_argument("--server-kind", default="mock")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--health-port", type=int, default=10094)
    parser.add_argument("--server-start-timeout-sec", type=float, default=180.0)
    parser.add_argument(
        "--external-url",
        default="",
        help="ws://host:port of a shared policy server; when set, do not start one",
    )
    parser.add_argument(
        "--server-log",
        default="/workspace/LoongForge/loongforge/evaluation/embodied/reports/manual/policy_server.log",
    )
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--server-python", default="/path/to/conda/envs/loongforge/bin/python")
    parser.add_argument("--loongforge-root", default="/workspace/LoongForge")
    parser.add_argument("--eval-root", default="/workspace/LoongForge/loongforge/evaluation/embodied")
    parser.add_argument("--libero-config-path", default="")
    parser.add_argument("--mujoco-gl", default="")
    parser.add_argument("--pyopengl-platform", default="")
    parser.add_argument("--ld-library-path", default="")
    return parser

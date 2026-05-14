"""Subprocess sandbox.

Runs model-written Python in a child interpreter with:

* a fresh scratch directory that is deleted afterwards
* a stripped environment (no API keys reach the child)
* ``-I`` isolated mode, so the child ignores PYTHONPATH and the user site dir
* wall clock, CPU, memory and process-count limits (rlimits on POSIX)
* output caps, so a ``while True: print(1)`` cannot eat your RAM
* a best-effort network block

On timeout the whole process *group* is killed, not just the direct child.
A script that spawns a helper and exits should not leave the helper running.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..errors import SandboxError
from .base import ExecResult
from .policy import SandboxPolicy, build_env

__all__ = ["SubprocessSandbox"]

IS_WINDOWS = sys.platform == "win32"
IS_POSIX = not IS_WINDOWS

# Injected ahead of the model's code when policy.network is False. This is a
# speed bump for accidental network use, not a security control - the child
# can re-import _socket. Use the docker backend if that matters.
_NETWORK_BLOCK = """\
import socket as _socket

class _Blocked(OSError):
    pass

def _deny(*_a, **_kw):
    raise _Blocked("network access is disabled by the sandbox policy")

_socket.socket = _deny
_socket.create_connection = _deny
_socket.getaddrinfo = _deny
del _socket, _deny
"""


def _resource_limiter(policy: SandboxPolicy):
    """Build a preexec_fn applying rlimits. POSIX only."""
    import resource

    def apply() -> None:
        os.setsid()
        if policy.memory_mb is not None:
            nbytes = policy.memory_mb * 1024 * 1024
            for which in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
                try:
                    resource.setrlimit(which, (nbytes, nbytes))
                except (ValueError, OSError):
                    pass
        if policy.cpu_time_s is not None:
            secs = int(policy.cpu_time_s) + 1
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (secs, secs))
            except (ValueError, OSError):
                pass
        if policy.max_processes is not None:
            try:
                resource.setrlimit(
                    resource.RLIMIT_NPROC, (policy.max_processes, policy.max_processes)
                )
            except (ValueError, OSError):
                pass
        # No core dumps from a crashed eval.
        try:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        except (ValueError, OSError):
            pass

    return apply


def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the child and anything it spawned, on either platform."""
    if proc.returncode is not None:
        return
    if IS_WINDOWS:
        # taskkill is the only reliable way to get the tree on Windows.
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _cap(data: bytes, limit: int) -> tuple[str, bool]:
    truncated = len(data) > limit
    if truncated:
        data = data[:limit]
    return data.decode("utf-8", errors="replace"), truncated


class SubprocessSandbox:
    """Run Python in a locked-down child process."""

    name = "subprocess"

    def __init__(self, policy: SandboxPolicy | None = None):
        self.policy = policy or SandboxPolicy()

    async def run(
        self,
        code: str,
        *,
        files: Mapping[str, str] | None = None,
        stdin: str = "",
        argv: Sequence[str] = (),
        policy: SandboxPolicy | None = None,
    ) -> ExecResult:
        policy = policy or self.policy
        workdir = Path(tempfile.mkdtemp(prefix="evalith-sbx-"))
        try:
            return await self._run_in(workdir, code, files, stdin, argv, policy)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    async def _run_in(
        self,
        workdir: Path,
        code: str,
        files: Mapping[str, str] | None,
        stdin: str,
        argv: Sequence[str],
        policy: SandboxPolicy,
    ) -> ExecResult:
        for relpath, content in (files or {}).items():
            dest = (workdir / relpath).resolve()
            if not str(dest).startswith(str(workdir.resolve())):
                raise SandboxError(f"file path escapes the sandbox dir: {relpath}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        prelude = "" if policy.network else _NETWORK_BLOCK
        entry = workdir / "__evalith_main__.py"
        entry.write_text(prelude + code, encoding="utf-8")

        cmd = [policy.python, "-I", "-B", *policy.extra_args, str(entry), *argv]
        kwargs: dict[str, object] = {
            "cwd": str(workdir),
            "env": build_env(policy, cwd=str(workdir)),
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if IS_POSIX:
            kwargs["preexec_fn"] = _resource_limiter(policy)
        else:
            # No rlimits on Windows; the timeout and output caps still apply.
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        started = time.perf_counter()
        try:
            proc = await asyncio.create_subprocess_exec(*cmd, **kwargs)  # type: ignore[arg-type]
        except OSError as exc:
            raise SandboxError(f"could not start sandbox process: {exc}") from exc

        timed_out = False
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(stdin.encode("utf-8")), timeout=policy.timeout_s
            )
        except TimeoutError:
            timed_out = True
            _kill_tree(proc)
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            except (TimeoutError, ValueError):
                out, err = b"", b""
        except asyncio.CancelledError:
            _kill_tree(proc)
            raise

        duration_ms = (time.perf_counter() - started) * 1000
        stdout, cut_out = _cap(out, policy.max_output_bytes)
        stderr, cut_err = _cap(err, policy.max_output_bytes)

        return ExecResult(
            exit_code=None if timed_out else proc.returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            truncated=cut_out or cut_err,
            backend=self.name,
        )

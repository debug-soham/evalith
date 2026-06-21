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
from contextlib import suppress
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
        # Each limit is best effort: a hardened kernel or an existing lower
        # hard limit can refuse any of them, and that is not a reason to
        # abandon the run - we just get a weaker sandbox than we asked for.
        os.setsid()
        if policy.memory_mb is not None:
            nbytes = policy.memory_mb * 1024 * 1024
            for which in (resource.RLIMIT_AS, resource.RLIMIT_DATA):
                with suppress(ValueError, OSError):
                    resource.setrlimit(which, (nbytes, nbytes))
        if policy.cpu_time_s is not None:
            secs = int(policy.cpu_time_s) + 1
            with suppress(ValueError, OSError):
                resource.setrlimit(resource.RLIMIT_CPU, (secs, secs))
        if policy.max_processes is not None:
            with suppress(ValueError, OSError):
                resource.setrlimit(
                    resource.RLIMIT_NPROC, (policy.max_processes, policy.max_processes)
                )
        # No core dumps from a crashed eval.
        with suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the child and anything it spawned, on either platform."""
    if proc.returncode is not None:
        return
    if IS_WINDOWS:
        # taskkill is the only reliable way to get the tree on Windows.
        try:
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
        finally:
            with suppress(ProcessLookupError):
                proc.kill()
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # No process group (or not ours): settle for the direct child.
        with suppress(ProcessLookupError):
            proc.kill()


async def _drain(stream: asyncio.StreamReader | None, limit: int) -> tuple[bytes, bool]:
    """Read a stream, keeping at most ``limit`` bytes.

    We keep reading past the limit and throw the excess away rather than
    closing the pipe: a child that gets EPIPE dies with a confusing error
    instead of the one its code actually hit. But we never hold more than
    ``limit`` bytes, so an infinite print loop costs CPU, not memory.
    """
    if stream is None:
        return b"", False
    kept = bytearray()
    truncated = False
    while True:
        chunk = await stream.read(64 * 1024)
        if not chunk:
            return bytes(kept), truncated
        room = limit - len(kept)
        if room > 0:
            kept += chunk[:room]
        if len(chunk) > max(room, 0):
            truncated = True


async def _feed(stream: asyncio.StreamWriter | None, data: bytes) -> None:
    if stream is None:
        return
    try:
        stream.write(data)
        await stream.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass  # child exited without reading stdin; that's its business
    finally:
        with suppress(BrokenPipeError, OSError):
            stream.close()


def _write_inputs(
    workdir: Path,
    entry: Path,
    program: str,
    files: Mapping[str, str] | None,
) -> None:
    """Lay out the scratch directory. Synchronous; call it in a thread."""
    root = workdir.resolve()
    for relpath, content in (files or {}).items():
        dest = (workdir / relpath).resolve()
        if not dest.is_relative_to(root):
            raise SandboxError(f"file path escapes the sandbox dir: {relpath}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        _readable(dest)
    entry.write_text(program, encoding="utf-8")
    _readable(entry)


def _readable(path: Path) -> None:
    """Make sure a different uid (the docker backend's) can read the file,
    whatever the host umask is."""
    with suppress(OSError):
        path.chmod(path.stat().st_mode | 0o444)


def _decode(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


def _drained(task: asyncio.Future[tuple[bytes, bool]]) -> tuple[bytes, bool]:
    """Whatever a reader task managed to collect, even if it was cut short."""
    if not task.done() or task.cancelled():
        return b"", True
    if task.exception() is not None:
        return b"", True
    return task.result()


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
        prelude = "" if policy.network else _NETWORK_BLOCK
        entry = workdir / "__evalith_main__.py"
        # Off the event loop: with high concurrency these writes are the one
        # synchronous thing between us and starting N subprocesses.
        await asyncio.to_thread(
            _write_inputs, workdir, entry, prelude + code, files
        )

        # -I isolates (no PYTHONPATH, no user site dir) but it also implies
        # -E, so every PYTHON* variable in the env is ignored. Anything we
        # actually need has to be a flag: -B for no bytecode, -u so output
        # reaches us line by line instead of sitting in a buffer that gets
        # discarded when we kill a hung child.
        cmd = [policy.python, "-I", "-B", "-u", *policy.extra_args, str(entry), *argv]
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

        limit = policy.max_output_bytes
        out_task = asyncio.ensure_future(_drain(proc.stdout, limit))
        err_task = asyncio.ensure_future(_drain(proc.stderr, limit))
        in_task = asyncio.ensure_future(_feed(proc.stdin, stdin.encode("utf-8")))
        pending = [out_task, err_task, in_task, asyncio.ensure_future(proc.wait())]

        # asyncio.wait rather than wait_for+gather: on timeout we must NOT
        # cancel the reader tasks, or we throw away the output the child
        # produced before it hung, which is the output you most want to see.
        try:
            _, unfinished = await asyncio.wait(pending, timeout=policy.timeout_s)
        except asyncio.CancelledError:
            _kill_tree(proc)
            for t in pending:
                t.cancel()
            raise

        timed_out = bool(unfinished)
        if timed_out:
            # Killing the tree closes the pipes, which lets the readers finish
            # with whatever the child managed to emit before it died.
            _kill_tree(proc)
            _, still_stuck = await asyncio.wait(unfinished, timeout=5.0)
            for t in still_stuck:
                t.cancel()

        duration_ms = (time.perf_counter() - started) * 1000
        out, cut_out = _drained(out_task)
        err, cut_err = _drained(err_task)

        return ExecResult(
            exit_code=None if timed_out else proc.returncode,
            stdout=_decode(out),
            stderr=_decode(err),
            timed_out=timed_out,
            duration_ms=duration_ms,
            truncated=cut_out or cut_err,
            backend=self.name,
        )

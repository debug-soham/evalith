"""Docker sandbox backend.

The subprocess backend bounds *resources*. This one bounds *reach*: a
container with no network, a read-only root filesystem, no privileges and a
non-root user. Use it when the code you're running came from somewhere you
don't control, or when a model might write files you'd rather not have on
the host.

    from evalith.sandbox import DockerSandbox
    from evalith.validators import code_passes_tests

    box = DockerSandbox(image="python:3.12-slim")
    validators = [code_passes_tests(sandbox=box)]

Slower than the subprocess backend - a container start is tens to hundreds
of milliseconds - so raise ``concurrency`` rather than lowering timeouts if
a run feels slow.

Notes:

* The image must already have the interpreter. We do not install anything
  into the container; if your eval needs numpy, build an image with numpy.
* ``policy.python`` is ignored here; the image decides. ``policy.memory_mb``,
  ``cpu_time_s``, ``max_processes``, ``network`` and ``timeout_s`` all map
  onto container flags.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from ..errors import SandboxError
from .base import ExecResult
from .policy import SandboxPolicy
from .subprocess import _decode, _drain, _drained, _feed, _write_inputs

__all__ = ["DockerSandbox"]

ENTRY = "__evalith_main__.py"

_NETWORK_BLOCK = """\
import socket as _socket

def _deny(*_a, **_kw):
    raise OSError("network access is disabled by the sandbox policy")

_socket.socket = _deny
_socket.create_connection = _deny
_socket.getaddrinfo = _deny
del _socket, _deny
"""


def _host_path(path: Path) -> str:
    """A bind-mount source docker will accept.

    Docker Desktop on Windows takes native paths (``C:\\Users\\...``) and
    translates them, so the resolved path is right on every platform.
    """
    return str(path.resolve())


class DockerSandbox:
    """Run Python inside a throwaway container."""

    name = "docker"

    def __init__(
        self,
        image: str = "python:3.12-slim",
        *,
        policy: SandboxPolicy | None = None,
        docker_bin: str = "docker",
        user: str | None = "65534:65534",
        workdir: str = "/work",
        extra_args: Sequence[str] = (),
    ):
        self.image = image
        self.policy = policy or SandboxPolicy()
        self.docker_bin = docker_bin
        self.user = user
        self.workdir = workdir
        self.extra_args = tuple(extra_args)

    # -- availability --------------------------------------------------

    @classmethod
    def is_available(cls, docker_bin: str = "docker") -> bool:
        """True if a docker daemon that runs *Linux* containers is reachable.

        Use it to pick a backend at startup rather than discovering at
        sample 400 that docker isn't running. A daemon in Windows-containers
        mode counts as unavailable: it can't run Linux images and rejects
        flags this backend depends on (``--read-only``, numeric ``--user``).
        """
        if shutil.which(docker_bin) is None:
            return False
        try:
            done = subprocess.run(
                [docker_bin, "version", "--format", "{{.Server.Os}}"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return done.returncode == 0 and done.stdout.strip().lower() == "linux"

    # -- command construction -------------------------------------------

    def build_command(
        self,
        host_dir: Path,
        policy: SandboxPolicy,
        container_name: str,
        argv: Sequence[str] = (),
    ) -> list[str]:
        """The full ``docker run`` argv. Separated out so it can be tested."""
        cmd = [
            self.docker_bin,
            "run",
            "--rm",
            "-i",
            "--name",
            container_name,
            # A container that cannot gain privileges, even via setuid files.
            "--security-opt",
            "no-new-privileges",
            "--cap-drop",
            "ALL",
            # Writes go to the bind mount and /tmp, nowhere else.
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m,mode=1777",
            "-v",
            f"{_host_path(host_dir)}:{self.workdir}:rw",
            "-w",
            self.workdir,
        ]

        if not policy.network:
            cmd += ["--network", "none"]
        if self.user:
            cmd += ["--user", self.user]
        if policy.memory_mb is not None:
            # memory-swap equal to memory disables swap, so the limit is real
            # rather than something the kernel pages around.
            cmd += [
                "--memory",
                f"{policy.memory_mb}m",
                "--memory-swap",
                f"{policy.memory_mb}m",
            ]
        if policy.cpu_time_s is not None:
            cmd += ["--ulimit", f"cpu={int(policy.cpu_time_s) + 1}"]
        if policy.max_processes is not None:
            cmd += ["--pids-limit", str(policy.max_processes)]

        cmd += [*self.extra_args, self.image]
        cmd += ["python", "-I", "-B", "-u", ENTRY, *argv]
        return cmd

    # -- running ---------------------------------------------------------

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
        host_dir = Path(tempfile.mkdtemp(prefix="evalith-docker-"))
        # mkdtemp makes the dir 0700, but the container runs as an unrelated
        # uid (nobody by default) and could not even read the script. World
        # rwx is fine: it's a throwaway dir with a random name, gone after.
        os.chmod(host_dir, 0o777)
        container = f"evalith-{uuid.uuid4().hex[:12]}"
        try:
            return await self._run_in(host_dir, container, code, files, stdin, argv, policy)
        finally:
            await asyncio.to_thread(shutil.rmtree, host_dir, True)

    async def _run_in(
        self,
        host_dir: Path,
        container: str,
        code: str,
        files: Mapping[str, str] | None,
        stdin: str,
        argv: Sequence[str],
        policy: SandboxPolicy,
    ) -> ExecResult:
        prelude = "" if policy.network else _NETWORK_BLOCK
        await asyncio.to_thread(
            _write_inputs, host_dir, host_dir / ENTRY, prelude + code, files
        )

        cmd = self.build_command(host_dir, policy, container, argv)
        started = time.perf_counter()
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise SandboxError(
                f"could not run {self.docker_bin!r}: {exc}. "
                "Is docker installed and on PATH?"
            ) from exc

        limit = policy.max_output_bytes
        out_task = asyncio.ensure_future(_drain(proc.stdout, limit))
        err_task = asyncio.ensure_future(_drain(proc.stderr, limit))
        in_task = asyncio.ensure_future(_feed(proc.stdin, stdin.encode("utf-8")))
        pending = [out_task, err_task, in_task, asyncio.ensure_future(proc.wait())]

        try:
            _, unfinished = await asyncio.wait(pending, timeout=policy.timeout_s)
        except asyncio.CancelledError:
            await self._kill(container)
            for t in pending:
                t.cancel()
            raise

        timed_out = bool(unfinished)
        if timed_out:
            # `docker kill` rather than killing the client: killing the CLI
            # leaves the container running, which is how you end up with
            # forty orphaned containers after a bad eval.
            await self._kill(container)
            _, stuck = await asyncio.wait(unfinished, timeout=10.0)
            for t in stuck:
                t.cancel()
            with suppress(ProcessLookupError):
                if proc.returncode is None:
                    proc.kill()

        duration_ms = (time.perf_counter() - started) * 1000
        out, cut_out = _drained(out_task)
        err, cut_err = _drained(err_task)

        exit_code = None if timed_out else proc.returncode
        stderr = _decode(err)
        # 125 means docker itself refused (bad flag, missing image). That is
        # our problem, not the graded code's, so say so loudly.
        if exit_code == 125:
            raise SandboxError(f"docker could not start the container: {stderr.strip()}")

        return ExecResult(
            exit_code=exit_code,
            stdout=_decode(out),
            stderr=stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            truncated=cut_out or cut_err,
            backend=self.name,
        )

    async def _kill(self, container: str) -> None:
        with suppress(OSError, asyncio.TimeoutError):
            killer = await asyncio.create_subprocess_exec(
                self.docker_bin,
                "kill",
                container,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=15)

    def __repr__(self) -> str:
        return f"DockerSandbox(image={self.image!r})"

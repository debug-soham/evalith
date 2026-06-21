"""Tests for the docker backend.

The flag-building tests run everywhere. The execution tests use a stub
`docker` script that behaves enough like the real client to exercise the
plumbing (argv parsing, bind mount, stdin, output capture, timeout kill)
without needing a daemon. The tests marked `docker` need a real one and
skip when it isn't reachable.
"""

import stat
import sys
import textwrap
from pathlib import Path

import pytest

from evalith.errors import SandboxError
from evalith.sandbox import DockerSandbox, SandboxPolicy

IS_WINDOWS = sys.platform == "win32"

needs_docker = pytest.mark.skipif(
    not DockerSandbox.is_available(), reason="no docker daemon reachable"
)


# --- command construction (no docker needed) -------------------------------


def build(policy=None, **kwargs):
    box = DockerSandbox(**kwargs)
    return box.build_command(Path("/tmp/work"), policy or SandboxPolicy(), "cname")


def test_command_starts_a_disposable_named_container():
    cmd = build()
    assert cmd[:4] == ["docker", "run", "--rm", "-i"]
    assert "--name" in cmd and "cname" in cmd


def test_command_drops_privileges_and_capabilities():
    cmd = build()
    assert "no-new-privileges" in cmd
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert cmd[cmd.index("--user") + 1] == "65534:65534"


def test_root_filesystem_is_read_only_with_a_writable_tmp():
    cmd = build()
    assert "--read-only" in cmd
    assert any(arg.startswith("/tmp:rw") for arg in cmd)


def test_network_is_disabled_by_default_and_can_be_enabled():
    assert "none" in build()
    assert "none" not in build(SandboxPolicy(network=True))


def test_memory_limit_disables_swap():
    cmd = build(SandboxPolicy(memory_mb=256))
    assert cmd[cmd.index("--memory") + 1] == "256m"
    # equal memory-swap means the limit cannot be paged around
    assert cmd[cmd.index("--memory-swap") + 1] == "256m"


def test_cpu_and_pid_limits_map_to_flags():
    cmd = build(SandboxPolicy(cpu_time_s=5, max_processes=32))
    assert cmd[cmd.index("--ulimit") + 1] == "cpu=6"
    assert cmd[cmd.index("--pids-limit") + 1] == "32"


def test_limits_are_omitted_when_unset():
    cmd = build(SandboxPolicy(memory_mb=None, cpu_time_s=None, max_processes=None))
    assert "--memory" not in cmd
    assert "--ulimit" not in cmd
    assert "--pids-limit" not in cmd


def test_image_comes_before_the_interpreter_command():
    cmd = build(image="python:3.13-slim")
    i = cmd.index("python:3.13-slim")
    assert cmd[i + 1 : i + 6] == ["python", "-I", "-B", "-u", "__evalith_main__.py"]


def test_extra_args_land_before_the_image():
    cmd = build(image="img", extra_args=["--env", "FOO=1"])
    assert cmd.index("--env") < cmd.index("img")


def test_argv_is_appended_after_the_entrypoint():
    box = DockerSandbox()
    cmd = box.build_command(Path("/tmp/w"), SandboxPolicy(), "c", argv=["x", "y"])
    assert cmd[-2:] == ["x", "y"]


def test_is_available_is_false_for_a_bogus_binary():
    assert DockerSandbox.is_available("definitely-not-docker-xyz") is False


# --- execution against a stub docker client --------------------------------

STUB = r'''
import os, signal, subprocess, sys

# A minimal stand-in for the docker client. `run` executes the requested
# command on the host side of the bind mount and records the child's pid
# under the container name; `kill` looks that pid up and kills it, the way
# the real `docker kill` stops a container.
here = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]


def pidfile(name):
    return os.path.join(here, name + ".pid")


if argv[0] == "version":
    print(os.environ.get("STUB_DOCKER_OS", "linux"))
    sys.exit(0)

if argv[0] == "kill":
    try:
        with open(pidfile(argv[1])) as fh:
            os.kill(int(fh.read()), signal.SIGTERM)
    except (OSError, ValueError):
        pass
    sys.exit(0)

name = argv[argv.index("--name") + 1]
mount = argv[argv.index("-v") + 1]
host = mount.rsplit(":", 2)[0]
command = argv[argv.index("python", argv.index("-w")) + 1 :]

child = subprocess.Popen([sys.executable, *command], cwd=host)
with open(pidfile(name), "w") as fh:
    fh.write(str(child.pid))
sys.exit(child.wait())
'''


@pytest.fixture
def stub_docker(tmp_path):
    """A fake `docker` executable on PATH."""
    script = tmp_path / "fake_docker.py"
    script.write_text(textwrap.dedent(STUB), encoding="utf-8")

    if IS_WINDOWS:
        launcher = tmp_path / "docker.cmd"
        launcher.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        launcher = tmp_path / "docker"
        launcher.write_text(f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n", encoding="utf-8")
        launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
    return str(launcher)


def test_is_available_with_a_linux_daemon(stub_docker, monkeypatch):
    monkeypatch.setenv("STUB_DOCKER_OS", "linux")
    assert DockerSandbox.is_available(stub_docker) is True


def test_a_windows_containers_daemon_is_not_available(stub_docker, monkeypatch):
    # GitHub's Windows runners: docker works, but only for Windows images.
    monkeypatch.setenv("STUB_DOCKER_OS", "windows")
    assert DockerSandbox.is_available(stub_docker) is False


async def test_stub_run_captures_stdout(stub_docker):
    box = DockerSandbox(image="img", docker_bin=stub_docker, user=None)
    result = await box.run("print('from the container')")
    assert result.ok
    assert result.stdout.strip() == "from the container"
    assert result.backend == "docker"


async def test_stub_run_reports_a_failure(stub_docker):
    box = DockerSandbox(image="img", docker_bin=stub_docker, user=None)
    result = await box.run("raise ValueError('inside')")
    assert not result.ok
    assert "ValueError: inside" in result.stderr


async def test_stub_run_mounts_extra_files(stub_docker):
    box = DockerSandbox(image="img", docker_bin=stub_docker, user=None)
    result = await box.run(
        "print(open('data.txt').read().strip())", files={"data.txt": "mounted"}
    )
    assert result.stdout.strip() == "mounted"


async def test_stub_run_delivers_stdin(stub_docker):
    box = DockerSandbox(image="img", docker_bin=stub_docker, user=None)
    result = await box.run("import sys; print(sys.stdin.read().strip().upper())", stdin="hi")
    assert result.stdout.strip() == "HI"


async def test_stub_run_times_out(stub_docker):
    box = DockerSandbox(image="img", docker_bin=stub_docker, user=None)
    result = await box.run(
        "import time; time.sleep(30)", policy=SandboxPolicy(timeout_s=1.5)
    )
    assert result.timed_out
    assert result.exit_code is None


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX permissions")
async def test_scratch_dir_is_readable_by_the_container_user(stub_docker):
    # The container runs as nobody; a 0700 mkdtemp dir would be unreadable.
    box = DockerSandbox(image="img", docker_bin=stub_docker, user=None)
    result = await box.run(
        "import os, stat\n"
        "print(oct(stat.S_IMODE(os.stat('.').st_mode)))\n"
        "print(oct(stat.S_IMODE(os.stat('__evalith_main__.py').st_mode) & 0o444))\n"
    )
    assert result.stdout.split() == ["0o777", "0o444"]


async def test_file_escape_is_refused(stub_docker):
    box = DockerSandbox(image="img", docker_bin=stub_docker)
    with pytest.raises(SandboxError, match="escapes"):
        await box.run("pass", files={"../oops.txt": "no"})


async def test_a_missing_docker_binary_is_a_clear_error():
    box = DockerSandbox(docker_bin="definitely-not-docker-xyz")
    with pytest.raises(SandboxError, match="Is docker installed"):
        await box.run("print(1)")


# --- against a real daemon, when there is one ------------------------------


@needs_docker
@pytest.mark.docker
async def test_real_container_runs_code():
    box = DockerSandbox(image="python:3.12-slim")
    result = await box.run("print(sum(range(10)))", policy=SandboxPolicy(timeout_s=120))
    assert result.ok
    assert result.stdout.strip() == "45"


@needs_docker
@pytest.mark.docker
async def test_real_container_has_no_network():
    box = DockerSandbox(image="python:3.12-slim")
    result = await box.run(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), 2)\n"
        "    print('CONNECTED')\n"
        "except Exception:\n"
        "    print('BLOCKED')\n",
        policy=SandboxPolicy(timeout_s=120),
    )
    assert "BLOCKED" in result.stdout

import asyncio
import sys

import pytest

from evalith.errors import SandboxError
from evalith.sandbox import SandboxPolicy, SubprocessSandbox

IS_WINDOWS = sys.platform == "win32"

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def box():
    return SubprocessSandbox()


async def test_runs_and_captures_stdout(box):
    result = await box.run("print('hello', 1 + 1)")
    assert result.ok
    assert result.stdout.strip() == "hello 2"
    assert result.exit_code == 0
    assert result.backend == "subprocess"


async def test_nonzero_exit_on_exception(box):
    result = await box.run("raise ValueError('boom')")
    assert not result.ok
    assert result.exit_code == 1
    assert "ValueError: boom" in result.stderr
    assert "boom" in result.summary()


async def test_syntax_error_is_reported(box):
    result = await box.run("def f(:\n  pass")
    assert not result.ok
    assert "SyntaxError" in result.stderr


async def test_timeout_kills_the_process(box):
    result = await box.run("while True: pass", policy=SandboxPolicy(timeout_s=1.0))
    assert result.timed_out
    assert result.exit_code is None
    assert result.summary() == "timed out"
    # the limit is a budget, not a suggestion
    assert result.duration_ms < 15_000


async def test_output_before_a_timeout_is_kept(box):
    result = await box.run(
        "print('made it this far')\nimport time\ntime.sleep(30)",
        policy=SandboxPolicy(timeout_s=1.5),
    )
    assert result.timed_out
    assert "made it this far" in result.stdout


async def test_runaway_output_is_capped(box):
    result = await box.run(
        "while True: print('x' * 1000)",
        policy=SandboxPolicy(timeout_s=3.0, max_output_bytes=4096),
    )
    assert result.truncated
    assert len(result.stdout) <= 4096


async def test_environment_is_stripped(box):
    # Secrets in the parent process must not reach sandboxed code.
    import os

    os.environ["EVALITH_TEST_SECRET"] = "hunter2"
    try:
        result = await box.run(
            "import os; print(os.environ.get('EVALITH_TEST_SECRET', 'ABSENT'))"
        )
    finally:
        del os.environ["EVALITH_TEST_SECRET"]
    assert result.stdout.strip() == "ABSENT"


async def test_network_is_blocked_by_default(box):
    result = await box.run(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('127.0.0.1', 9), 1)\n"
        "    print('CONNECTED')\n"
        "except Exception as e:\n"
        "    print('BLOCKED', type(e).__name__)\n"
    )
    assert "BLOCKED" in result.stdout
    assert "CONNECTED" not in result.stdout


async def test_network_block_can_be_lifted(box):
    result = await box.run(
        "import socket; print(callable(socket.socket))",
        policy=SandboxPolicy(network=True),
    )
    assert result.stdout.strip() == "True"


async def test_extra_files_are_available(box):
    result = await box.run(
        "import json; print(json.load(open('data.json'))['n'])",
        files={"data.json": '{"n": 7}'},
    )
    assert result.stdout.strip() == "7"


async def test_nested_file_paths_work(box):
    result = await box.run(
        "print(open('pkg/mod.txt').read().strip())",
        files={"pkg/mod.txt": "nested"},
    )
    assert result.stdout.strip() == "nested"


async def test_file_path_cannot_escape_the_sandbox(box):
    with pytest.raises(SandboxError, match="escapes"):
        await box.run("pass", files={"../escaped.txt": "nope"})


async def test_stdin_is_delivered(box):
    result = await box.run("import sys; print(sys.stdin.read().upper())", stdin="quiet")
    assert result.stdout.strip() == "QUIET"


async def test_argv_is_passed_through(box):
    result = await box.run("import sys; print(sys.argv[1:])", argv=["a", "b"])
    assert result.stdout.strip() == "['a', 'b']"


async def test_workdir_is_cleaned_up(box):
    result = await box.run("import os; print(os.getcwd())")
    import os

    assert not os.path.exists(result.stdout.strip())


async def test_each_run_gets_a_fresh_directory(box):
    first = await box.run("open('leftover.txt', 'w').write('x'); import os; print(os.getcwd())")
    second = await box.run("import os; print(os.path.exists('leftover.txt'))")
    assert first.ok
    assert second.stdout.strip() == "False"


async def test_runs_are_isolated_in_parallel(box):
    results = await asyncio.gather(*(box.run(f"print({i} * 3)") for i in range(10)))
    assert [r.stdout.strip() for r in results] == [str(i * 3) for i in range(10)]


@pytest.mark.skipif(IS_WINDOWS, reason="rlimits are POSIX only")
async def test_memory_limit_is_enforced(box):
    result = await box.run(
        "x = bytearray(400 * 1024 * 1024)\nprint('allocated')",
        policy=SandboxPolicy(memory_mb=64, timeout_s=15),
    )
    assert not result.ok
    assert "allocated" not in result.stdout


async def test_policy_validation():
    with pytest.raises(ValueError):
        SandboxPolicy(timeout_s=0)
    with pytest.raises(ValueError):
        SandboxPolicy(max_output_bytes=10)


async def test_policy_with_returns_a_copy():
    base = SandboxPolicy(timeout_s=10)
    longer = base.with_(timeout_s=30)
    assert base.timeout_s == 10
    assert longer.timeout_s == 30

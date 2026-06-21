"""What sandboxed code is allowed to do.

Read the honesty note in :class:`SandboxPolicy` before you trust this with
genuinely hostile input.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace

__all__ = ["SAFE_ENV_KEYS", "SandboxPolicy", "build_env"]

# The only environment variables that cross into the sandbox. Everything else
# is dropped, which is the whole point: a model-authored script should never
# see ANTHROPIC_API_KEY just because the harness had it.
SAFE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    # Windows refuses to start a process without these.
    "SYSTEMROOT",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "NUMBER_OF_PROCESSORS",
)


@dataclass(frozen=True)
class SandboxPolicy:
    """Limits applied to one execution.

    Honesty note: the subprocess backend gives you a clean environment, a
    scratch directory, wall-clock and output limits, and (on Linux/macOS)
    real rlimits on memory and CPU. It does not give you a security boundary
    against code that is actively trying to escape - a determined script can
    still touch the filesystem outside its scratch dir. For untrusted model
    output from an adversarial source, use :class:`DockerSandbox`.
    """

    timeout_s: float = 10.0
    cpu_time_s: float | None = 10.0
    memory_mb: int | None = 512
    max_output_bytes: int = 256 * 1024
    max_processes: int | None = 64
    network: bool = False
    writable_tmp: bool = True
    env: dict[str, str] = field(default_factory=dict)
    python: str = field(default_factory=lambda: sys.executable)
    extra_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.max_output_bytes < 1024:
            raise ValueError("max_output_bytes must be at least 1024")

    def with_(self, **changes: object) -> SandboxPolicy:
        return replace(self, **changes)  # type: ignore[arg-type]


#: Sensible for grading model-written solutions to coding problems.
DEFAULT = SandboxPolicy()

#: For code that legitimately needs longer, e.g. running a small test suite.
GENEROUS = SandboxPolicy(timeout_s=60.0, cpu_time_s=60.0, memory_mb=2048)

#: When you are only checking that something parses or type checks.
STRICT = SandboxPolicy(timeout_s=5.0, cpu_time_s=5.0, memory_mb=256)


def build_env(policy: SandboxPolicy, *, cwd: str) -> dict[str, str]:
    """A minimal environment for the child process."""
    env: dict[str, str] = {}
    for key in SAFE_ENV_KEYS:
        value = os.environ.get(key)
        if value is not None:
            env[key] = value
    env.update(
        {
            # Note: the subprocess backend runs python with -I, which implies
            # -E, so these PYTHON* vars are ignored there and the equivalent
            # flags are passed instead. They are kept for backends that do not
            # isolate the environment (docker).
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
            "HOME": cwd,
            "USERPROFILE": cwd,
            "TMPDIR": cwd,
        }
    )
    env.update(policy.env)
    return env

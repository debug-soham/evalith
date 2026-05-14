"""Shared types for sandbox backends."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .policy import SandboxPolicy

__all__ = ["ExecResult", "Sandbox"]


@dataclass(slots=True)
class ExecResult:
    """What came out of one sandboxed execution."""

    exit_code: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_ms: float = 0.0
    truncated: bool = False
    backend: str = ""

    @property
    def ok(self) -> bool:
        """Exited cleanly, in time."""
        return self.exit_code == 0 and not self.timed_out

    @property
    def output(self) -> str:
        """stdout and stderr interleaved as best we can (they're captured
        separately, so this is just concatenation with a marker)."""
        if not self.stderr:
            return self.stdout
        if not self.stdout:
            return self.stderr
        return f"{self.stdout}\n--- stderr ---\n{self.stderr}"

    def summary(self, limit: int = 400) -> str:
        """A one-liner you can put in a Score reason."""
        if self.timed_out:
            return "timed out"
        if self.ok:
            return "ok"
        tail = (self.stderr or self.stdout).strip().splitlines()
        detail = tail[-1] if tail else "no output"
        if len(detail) > limit:
            detail = detail[:limit] + "..."
        return f"exit {self.exit_code}: {detail}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "truncated": self.truncated,
            "duration_ms": round(self.duration_ms, 2),
            "backend": self.backend,
        }


@runtime_checkable
class Sandbox(Protocol):
    """A thing that can run a Python source string and tell you what happened."""

    name: str

    async def run(
        self,
        code: str,
        *,
        files: Mapping[str, str] | None = None,
        stdin: str = "",
        argv: Sequence[str] = (),
        policy: SandboxPolicy | None = None,
    ) -> ExecResult: ...

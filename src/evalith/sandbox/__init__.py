"""Sandboxed code execution."""

from .base import ExecResult, Sandbox
from .policy import DEFAULT, GENEROUS, STRICT, SandboxPolicy
from .subprocess import SubprocessSandbox

__all__ = [
    "Sandbox",
    "ExecResult",
    "SandboxPolicy",
    "SubprocessSandbox",
    "DEFAULT",
    "STRICT",
    "GENEROUS",
    "default_sandbox",
]

_default: Sandbox | None = None


def default_sandbox() -> Sandbox:
    """The process-wide sandbox, created on first use."""
    global _default
    if _default is None:
        _default = SubprocessSandbox()
    return _default

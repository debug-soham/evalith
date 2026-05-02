"""Exception types.

Everything evalith raises on purpose inherits from :class:`EvalithError`, so
callers can wrap a whole run in one ``except`` and still let real bugs escape.
"""

from __future__ import annotations

__all__ = [
    "EvalithError",
    "ConfigError",
    "ModelError",
    "RateLimitError",
    "ValidationError",
    "SandboxError",
    "SandboxTimeout",
    "SandboxDenied",
]


class EvalithError(Exception):
    """Base class for everything this library raises deliberately."""


class ConfigError(EvalithError):
    """A task, validator or runner was built wrong."""


class ModelError(EvalithError):
    """A provider call failed in a way we can describe."""

    def __init__(self, message: str, *, model: str = "", retryable: bool = False):
        super().__init__(message)
        self.model = model
        self.retryable = retryable


class RateLimitError(ModelError):
    """Provider said slow down. Always retryable."""

    def __init__(self, message: str, *, model: str = "", retry_after: float | None = None):
        super().__init__(message, model=model, retryable=True)
        self.retry_after = retry_after


class ValidationError(EvalithError):
    """A validator could not run at all (as opposed to scoring zero)."""


class SandboxError(EvalithError):
    """Sandboxed execution failed for a reason that isn't the code's fault."""


class SandboxTimeout(SandboxError):
    """Sandboxed code exceeded its wall clock budget."""

    def __init__(self, timeout_s: float):
        super().__init__(f"sandboxed code exceeded {timeout_s}s time limit")
        self.timeout_s = timeout_s


class SandboxDenied(SandboxError):
    """Sandboxed code tried to do something the policy forbids."""

"""evalith - a lightweight harness for programmatic LLM evals."""

from .cache import Cache, DiskCache, MemoryCache
from .errors import (
    ConfigError,
    EvalithError,
    ModelError,
    RateLimitError,
    SandboxError,
    ValidationError,
)
from .models import Model, SamplingParams, resolve_model
from .runner import RunConfig, arun, compare, run
from .task import Task, load_jsonl
from .types import Completion, Message, RunResult, Sample, SampleResult, Score, Usage
from .validators import validator

__version__ = "0.0.1"

__all__ = [
    "__version__",
    # types
    "Sample",
    "Message",
    "Completion",
    "Score",
    "SampleResult",
    "RunResult",
    "Usage",
    # tasks and running
    "Task",
    "load_jsonl",
    "RunConfig",
    "run",
    "arun",
    "compare",
    # models
    "Model",
    "SamplingParams",
    "resolve_model",
    # caching
    "Cache",
    "DiskCache",
    "MemoryCache",
    # validators
    "validator",
    # errors
    "EvalithError",
    "ConfigError",
    "ModelError",
    "RateLimitError",
    "ValidationError",
    "SandboxError",
]

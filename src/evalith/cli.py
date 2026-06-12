"""Command line interface.

argparse, not click or typer. The CLI is a convenience wrapper over the
library and it is not worth a dependency.

    evalith run evals/capitals.py --model claude-sonnet-4-20250514
    evalith run evals/capitals.py -m mock:echo --limit 20 --json out.json
    evalith scan evals/capitals.py --corpus dumps/train.jsonl
    evalith index dumps/train.jsonl -o train.idx --key text
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from .cache import DiskCache
from .contamination import NgramIndex, scan_task
from .errors import EvalithError
from .report import to_console, to_json, to_markdown, write_json, write_jsonl
from .runner import RunConfig, arun
from .task import Task

__all__ = ["main"]

TASK_ATTRS = ("task", "TASK", "EVAL")
TASK_FACTORIES = ("build_task", "make_task", "get_task")


def _load_task(spec: str) -> Task:
    """Load a Task from a .py file.

    The file should define a module-level ``task``, or a ``build_task()``
    that returns one. Anything else and we tell you what we looked for
    rather than guessing.
    """
    path = Path(spec)
    if not path.exists():
        raise EvalithError(f"no such file: {spec}")
    if path.suffix != ".py":
        raise EvalithError(
            f"{spec} is not a .py file; a task file defines a Task object "
            "(point it at your dataset from there)"
        )

    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    if module_spec is None or module_spec.loader is None:
        raise EvalithError(f"could not import {spec}")
    module = importlib.util.module_from_spec(module_spec)
    # So the task file can import its own neighbours.
    sys.path.insert(0, str(path.parent.resolve()))
    try:
        module_spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)

    for attr in TASK_ATTRS:
        candidate = getattr(module, attr, None)
        if isinstance(candidate, Task):
            return candidate
    for attr in TASK_FACTORIES:
        factory = getattr(module, attr, None)
        if callable(factory):
            built = factory()
            if isinstance(built, Task):
                return built
            raise EvalithError(f"{spec}: {attr}() did not return a Task")

    raise EvalithError(
        f"{spec} defines no task. Expected a module-level "
        f"{' / '.join(TASK_ATTRS)} or a {TASK_FACTORIES[0]}() function."
    )


class _Progress:
    """Single-line progress, only when stderr is a terminal."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stderr.isatty()
        self.failed = 0

    def __call__(self, progress: Any) -> None:
        if not progress.result.passed:
            self.failed += 1
        if not self.enabled:
            return
        bar_width = 24
        filled = round(progress.fraction * bar_width)
        print(
            f"\r  [{'#' * filled}{'.' * (bar_width - filled)}] "
            f"{progress.done}/{progress.total}  {self.failed} failed",
            end="",
            file=sys.stderr,
            flush=True,
        )

    def done(self) -> None:
        if self.enabled:
            print("\r" + " " * 60 + "\r", end="", file=sys.stderr, flush=True)


def cmd_run(args: argparse.Namespace) -> int:
    task = _load_task(args.task)
    if args.limit:
        task = task.subset(args.limit, seed=args.seed)

    progress = _Progress(not args.quiet)
    config = RunConfig(
        concurrency=args.concurrency,
        max_retries=args.retries,
        sample_timeout_s=args.timeout,
        fail_fast=args.fail_fast,
        progress=progress,
        cache=DiskCache(args.cache) if args.cache else None,
    )
    sampling: dict[str, Any] = {}
    if args.temperature is not None:
        sampling["temperature"] = args.temperature
    if args.max_tokens is not None:
        sampling["max_tokens"] = args.max_tokens

    result = asyncio.run(arun(task, args.model, config, sampling=sampling))
    progress.done()

    if args.markdown:
        print(to_markdown(result))
    elif args.format == "json":
        print(to_json(result, include_samples=not args.no_samples))
    else:
        print(to_console(result, failures=args.show_failures))

    if args.json:
        path = write_json(result, args.json, include_samples=not args.no_samples)
        print(f"wrote {path}", file=sys.stderr)
    if args.jsonl:
        path = write_jsonl(result, args.jsonl)
        print(f"wrote {path}", file=sys.stderr)

    if args.min_accuracy is not None and result.accuracy < args.min_accuracy:
        print(
            f"FAIL: accuracy {result.accuracy:.1%} below threshold "
            f"{args.min_accuracy:.1%}",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    task = _load_task(args.task)

    index: NgramIndex | None = None
    if args.index:
        index = NgramIndex.load(args.index)
    elif args.corpus:
        index = NgramIndex(n=args.n)
        total = 0
        for corpus in args.corpus:
            total += index.add_file(corpus, key=args.key)
        print(f"indexed {total} docs from {len(args.corpus)} file(s)", file=sys.stderr)

    report = scan_task(
        task,
        index,
        threshold=args.threshold,
        include_target=not args.input_only,
        render=not args.raw_input,
    )

    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2, default=str))
    else:
        print(report.summary())

    if args.fail_on_flag and report.flagged:
        return 1
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    index = NgramIndex(n=args.n, track_docs=not args.no_track)
    total = 0
    for corpus in args.corpus:
        added = index.add_file(corpus, key=args.key)
        print(f"  {corpus}: {added} docs", file=sys.stderr)
        total += added
    index.save(args.output)
    print(f"{index}\nwrote {args.output} ({total} docs)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalith",
        description="A lightweight harness for programmatic LLM evals.",
    )
    from . import __version__

    parser.add_argument("--version", action="version", version=f"evalith {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="run a task against a model")
    run_p.add_argument("task", help="path to a .py file defining a Task")
    run_p.add_argument("-m", "--model", required=True, help="e.g. anthropic:claude-...")
    run_p.add_argument("-c", "--concurrency", type=int, default=8)
    run_p.add_argument("-n", "--limit", type=int, help="only run N samples")
    run_p.add_argument("--seed", type=int, default=0, help="seed for --limit sampling")
    run_p.add_argument("--retries", type=int, default=3)
    run_p.add_argument("--timeout", type=float, default=300.0, help="per sample, seconds")
    run_p.add_argument("--temperature", type=float)
    run_p.add_argument("--max-tokens", type=int)
    run_p.add_argument("--fail-fast", action="store_true")
    run_p.add_argument(
        "--cache",
        nargs="?",
        const=".evalith-cache/completions.db",
        metavar="PATH",
        help="reuse completions from a cache db (default .evalith-cache/)",
    )
    run_p.add_argument("--format", choices=("text", "json"), default="text")
    run_p.add_argument("--markdown", action="store_true", help="markdown summary")
    run_p.add_argument("--json", metavar="PATH", help="also write full results here")
    run_p.add_argument("--jsonl", metavar="PATH", help="also write per-sample jsonl")
    run_p.add_argument("--no-samples", action="store_true", help="omit per-sample detail")
    run_p.add_argument("--show-failures", type=int, default=5)
    run_p.add_argument("--min-accuracy", type=float, help="exit 1 below this (0-1)")
    run_p.add_argument("-q", "--quiet", action="store_true")
    run_p.set_defaults(func=cmd_run)

    scan_p = subparsers.add_parser("scan", help="check a task for contamination")
    scan_p.add_argument("task", help="path to a .py file defining a Task")
    scan_p.add_argument("--corpus", nargs="+", metavar="PATH", help="jsonl or text files")
    scan_p.add_argument("--index", metavar="PATH", help="a prebuilt index")
    scan_p.add_argument("--key", help="jsonl field holding the text")
    scan_p.add_argument("-n", type=int, default=13, help="n-gram size")
    scan_p.add_argument("--threshold", type=float, default=0.5)
    scan_p.add_argument("--input-only", action="store_true", help="ignore targets")
    scan_p.add_argument(
        "--raw-input",
        action="store_true",
        help="scan sample.input instead of the rendered prompt",
    )
    scan_p.add_argument("--format", choices=("text", "json"), default="text")
    scan_p.add_argument("--fail-on-flag", action="store_true", help="exit 1 if flagged")
    scan_p.set_defaults(func=cmd_scan)

    index_p = subparsers.add_parser("index", help="build a reusable corpus index")
    index_p.add_argument("corpus", nargs="+", metavar="PATH")
    index_p.add_argument("-o", "--output", required=True, metavar="PATH")
    index_p.add_argument("--key", help="jsonl field holding the text")
    index_p.add_argument("-n", type=int, default=13, help="n-gram size")
    index_p.add_argument("--no-track", action="store_true", help="don't store doc ids")
    index_p.set_defaults(func=cmd_index)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except EvalithError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

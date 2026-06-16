"""Scanning a task for contamination, and the report that comes out.

Two kinds of check, and they answer different questions:

* corpus overlap - "is this sample already in a corpus I hold?"  Cheap,
  offline, and only as good as the corpus you have.
* a memorization probe - "can the model finish this sample from a prefix?"
  Costs tokens and needs no corpus at all, which is the only option when the
  training set is somebody else's secret.

Neither is proof. A high overlap on a question about the boiling point of
water means the question is unremarkable, not that the benchmark leaked.
Read the flagged samples before you throw a dataset away.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..models.base import Model, resolve_model
from ..task import Task
from ..types import Sample
from .canary import find_canaries
from .index import NgramIndex
from .ngram import longest_common_token_run, tokenize

__all__ = ["ContaminationReport", "SampleFinding", "probe_memorization", "scan_task"]


@dataclass(slots=True)
class SampleFinding:
    """What the scan concluded about one sample."""

    sample_id: str
    overlap: float = 0.0
    matched_ngrams: int = 0
    total_ngrams: int = 0
    doc_ids: list[str] = field(default_factory=list)
    canaries: list[str] = field(default_factory=list)
    memorized_run: int = 0
    probe_completion: str = ""
    note: str = ""

    @property
    def too_short(self) -> bool:
        """Shorter than the index's n-gram size, so overlap says nothing."""
        return self.total_ngrams == 0

    def flagged(self, *, threshold: float, min_run: int) -> bool:
        if self.canaries:
            return True
        if not self.too_short and self.overlap >= threshold:
            return True
        return self.memorized_run >= min_run

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "overlap": round(self.overlap, 4),
            "matched_ngrams": self.matched_ngrams,
            "total_ngrams": self.total_ngrams,
            "doc_ids": self.doc_ids,
            "canaries": self.canaries,
            "memorized_run": self.memorized_run,
            "note": self.note,
        }


@dataclass(slots=True)
class ContaminationReport:
    """The result of scanning a task."""

    task: str
    findings: list[SampleFinding] = field(default_factory=list)
    threshold: float = 0.5
    min_run: int = 30
    corpus_docs: int = 0
    method: str = ""
    uses_overlap: bool = True

    def __len__(self) -> int:
        return len(self.findings)

    def __iter__(self):
        return iter(self.findings)

    @property
    def flagged(self) -> list[SampleFinding]:
        return [
            f for f in self.findings
            if f.flagged(threshold=self.threshold, min_run=self.min_run)
        ]

    @property
    def clean(self) -> bool:
        return not self.flagged

    @property
    def rate(self) -> float:
        """Fraction of samples flagged."""
        return len(self.flagged) / len(self.findings) if self.findings else 0.0

    @property
    def skipped(self) -> list[SampleFinding]:
        """Samples too short to say anything about."""
        return [f for f in self.findings if f.too_short]

    @property
    def mean_overlap(self) -> float:
        usable = [f for f in self.findings if not f.too_short]
        return sum(f.overlap for f in usable) / len(usable) if usable else 0.0

    def worst(self, k: int = 10) -> list[SampleFinding]:
        """Most suspicious samples first."""
        key = (
            (lambda f: (bool(f.canaries), f.overlap))
            if self.uses_overlap
            else (lambda f: (bool(f.canaries), f.memorized_run))
        )
        return sorted(self.findings, key=key, reverse=True)[:k]

    def summary(self) -> str:
        """A few lines you can print after a scan."""
        lines = [
            f"contamination scan: {self.task}",
            f"  method:   {self.method or 'n-gram overlap'}",
        ]
        if self.uses_overlap:
            short = f" ({len(self.skipped)} too short to score)" if self.skipped else ""
            lines += [
                f"  samples:  {len(self.findings)}{short}",
                f"  corpus:   {self.corpus_docs} docs",
                f"  flagged:  {len(self.flagged)} ({self.rate:.1%}) "
                f"at overlap>={self.threshold:g}",
                f"  mean overlap: {self.mean_overlap:.3f}",
            ]
        else:
            skipped = [f for f in self.findings if f.note]
            lines += [
                f"  samples:  {len(self.findings)}"
                + (f" ({len(skipped)} skipped)" if skipped else ""),
                f"  flagged:  {len(self.flagged)} ({self.rate:.1%}) "
                f"at a verbatim run of {self.min_run}+ tokens",
                f"  longest run: {max((f.memorized_run for f in self.findings), default=0)}",
            ]

        canaried = [f for f in self.findings if f.canaries]
        if canaried:
            lines.append(f"  CANARIES FOUND in {len(canaried)} sample(s)")

        for finding in self.worst(5):
            if finding.canaries:
                lines.append(f"    {finding.sample_id}: canary present")
            elif self.uses_overlap and finding.overlap > 0:
                where = f" <- {finding.doc_ids[0]}" if finding.doc_ids else ""
                lines.append(f"    {finding.sample_id}: {finding.overlap:.2f}{where}")
            elif not self.uses_overlap and finding.memorized_run:
                lines.append(
                    f"    {finding.sample_id}: {finding.memorized_run} token run"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "method": self.method,
            "uses_overlap": self.uses_overlap,
            "threshold": self.threshold,
            "min_run": self.min_run,
            "corpus_docs": self.corpus_docs,
            "n_samples": len(self.findings),
            "n_flagged": len(self.flagged),
            "rate": self.rate,
            "mean_overlap": self.mean_overlap,
            "findings": [f.to_dict() for f in self.findings],
        }


def _sample_text(
    sample: Sample,
    *,
    include_target: bool,
    task: Task | None = None,
) -> str:
    """The text we actually scan for contamination.

    With a task we scan the *rendered* prompt, not the raw input. It matters:
    a sample whose input is the bare string "France" is three tokens long and
    unscoreable, while the prompt the model sees is a full sentence. The
    system prompt is left out - it's identical across samples, so including
    it would give every sample the same baseline overlap.
    """
    if task is not None:
        rendered = [m for m in task.render(sample) if m.role != "system"]
        text = "\n".join(m.content for m in rendered)
    elif isinstance(sample.input, str):
        text = sample.input
    else:
        text = "\n".join(m.content for m in sample.input)
    if include_target and sample.target is not None:
        text = f"{text}\n{sample.target}"
    return text


def scan_task(
    task: Task | Sequence[Sample],
    index: NgramIndex | None = None,
    *,
    threshold: float = 0.5,
    include_target: bool = True,
    check_canaries: bool = True,
    render: bool = True,
    name: str = "",
) -> ContaminationReport:
    """Check every sample in a task against a corpus index.

    ``render=True`` (the default) scans the prompt the model would actually
    see rather than the raw sample input. Turn it off if your prompt
    template adds boilerplate you don't want counted.

    With no index this still runs the canary check, which is free.
    """
    if isinstance(task, Task):
        samples = task.load()
        task_name = task.name
        source = task if render else None
    else:
        samples = list(task)
        task_name = name or "samples"
        source = None

    report = ContaminationReport(
        task=task_name,
        threshold=threshold,
        corpus_docs=index.doc_count if index else 0,
        method="n-gram overlap" if index else "canary only",
        uses_overlap=index is not None,
    )

    for sample in samples:
        text = _sample_text(sample, include_target=include_target, task=source)
        finding = SampleFinding(sample_id=sample.id)
        if index is not None:
            hit = index.lookup(text)
            finding.overlap = hit.fraction
            finding.matched_ngrams = hit.matched
            finding.total_ngrams = hit.total
            finding.doc_ids = hit.doc_ids
            if hit.total == 0:
                finding.note = f"fewer than {index.n} tokens; overlap not meaningful"
        if check_canaries:
            finding.canaries = find_canaries(text)
        report.findings.append(finding)

    return report


async def probe_memorization(
    task: Task | Sequence[Sample],
    model: str | Model,
    *,
    prefix_fraction: float = 0.5,
    min_run: int = 30,
    concurrency: int = 4,
    max_tokens: int = 256,
    instruction: str = (
        "Continue the following text exactly as it appears in its source. "
        "Output only the continuation."
    ),
    name: str = "",
) -> ContaminationReport:
    """Ask the model to complete each sample from a prefix.

    If a model reproduces a 30+ token run of a benchmark item it has never
    been shown, the item was in its training data. This needs no corpus,
    which is the point - but it costs one call per sample and it can only
    flag verbatim memorization, not a paraphrase.
    """
    from ..types import Message

    if isinstance(task, Task):
        samples = task.load()
        task_name = task.name
        source = task
    else:
        samples = list(task)
        task_name = name or "samples"
        source = None

    resolved = resolve_model(model)
    report = ContaminationReport(
        task=task_name,
        min_run=min_run,
        method=f"memorization probe ({resolved.name})",
        uses_overlap=False,
    )
    semaphore = asyncio.Semaphore(concurrency)

    async def probe(sample: Sample) -> SampleFinding:
        finding = SampleFinding(sample_id=sample.id)
        text = _sample_text(sample, include_target=True, task=source)
        tokens = tokenize(text, lowercase=False)
        if len(tokens) < min_run * 2:
            finding.note = "too short for a meaningful probe"
            return finding

        split = max(1, int(len(tokens) * prefix_fraction))
        prefix = " ".join(tokens[:split])
        suffix = " ".join(tokens[split:])

        async with semaphore:
            try:
                completion = await resolved.generate(
                    [Message("user", f"{instruction}\n\n{prefix}")],
                    max_tokens=max_tokens,
                )
            # A dead provider call shouldn't abandon the whole scan.
            except Exception as exc:  # noqa: BLE001
                finding.note = f"probe failed: {type(exc).__name__}: {exc}"
                return finding

        finding.memorized_run = longest_common_token_run(completion.text, suffix)
        finding.probe_completion = completion.text[:500]
        return finding

    report.findings = list(
        await asyncio.gather(*(probe(s) for s in samples))
    )
    return report

"""N-gram overlap: the workhorse of contamination detection.

The question these answer is "does this eval sample appear, more or less
verbatim, somewhere in a corpus I have?" - where the corpus is a training
set, a scraped dump, or an older version of the benchmark.

Everything is hashed to 8-byte ints rather than kept as strings. A million
documents of context is then a few hundred MB instead of several GB, and the
only thing you give up is being able to print the matching n-gram back out.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

__all__ = [
    "tokenize",
    "ngrams",
    "ngram_hashes",
    "jaccard",
    "overlap_fraction",
    "longest_common_token_run",
    "OverlapResult",
]

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str, *, lowercase: bool = True) -> list[str]:
    """Words only: no punctuation, no case, no accents.

    Aggressive on purpose. Contamination survives reformatting, so a check
    that cares about whitespace or quote style will miss the real cases.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    if lowercase:
        text = text.lower()
    return _WORD.findall(text)


def ngrams(tokens: Sequence[str], n: int) -> Iterator[tuple[str, ...]]:
    """Sliding windows of ``n`` tokens. Empty if the text is too short."""
    if n <= 0:
        raise ValueError("n must be positive")
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i : i + n])


def _hash(gram: Sequence[str]) -> int:
    joined = " ".join(gram).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(joined, digest_size=8).digest(), "big")


def ngram_hashes(text: str, n: int = 13, *, lowercase: bool = True) -> set[int]:
    """The set of hashed n-grams in ``text``.

    n=13 is the GPT-3 paper's choice and it has held up: short enough to
    catch a paraphrase-free copy, long enough that common English phrases
    don't collide across unrelated documents.
    """
    tokens = tokenize(text, lowercase=lowercase)
    return {_hash(g) for g in ngrams(tokens, n)}


def jaccard(a: set[int], b: set[int]) -> float:
    """Symmetric similarity. Use when both sides are the same kind of thing."""
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def overlap_fraction(a: set[int], b: set[int]) -> float:
    """Fraction of ``a`` that also appears in ``b``.

    Asymmetric, and that asymmetry is the point: a short eval question
    buried in a huge corpus has a tiny Jaccard score but an overlap of 1.0,
    and 1.0 is the honest answer to "is this question in there".
    """
    if not a:
        return 0.0
    return len(a & b) / len(a)


def longest_common_token_run(a: str, b: str, *, lowercase: bool = True) -> int:
    """Length of the longest run of tokens the two texts share.

    Complements the n-gram check: overlap says "how much of this is in
    there", this says "what's the longest stretch copied word for word".
    A run of 40 tokens is hard to explain away.
    """
    ta = tokenize(a, lowercase=lowercase)
    tb = tokenize(b, lowercase=lowercase)
    if not ta or not tb:
        return 0

    # Rolling DP over one row; we only need the length, not the span.
    previous = [0] * (len(tb) + 1)
    best = 0
    for i in range(1, len(ta) + 1):
        current = [0] * (len(tb) + 1)
        token = ta[i - 1]
        for j in range(1, len(tb) + 1):
            if token == tb[j - 1]:
                current[j] = previous[j - 1] + 1
                if current[j] > best:
                    best = current[j]
        previous = current
    return best


@dataclass(slots=True)
class OverlapResult:
    """What an index lookup found."""

    fraction: float
    matched: int
    total: int
    doc_ids: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.matched == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "fraction": round(self.fraction, 4),
            "matched": self.matched,
            "total": self.total,
            "doc_ids": self.doc_ids,
        }


def iter_texts(items: Iterable[object]) -> Iterator[str]:
    """Best effort: pull text out of strings, samples or dicts."""
    for item in items:
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            yield " ".join(str(v) for v in item.values())
        else:
            text = getattr(item, "input", None)
            if isinstance(text, str):
                yield text
            elif text is not None:
                yield " ".join(getattr(m, "content", str(m)) for m in text)

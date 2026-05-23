"""A searchable index of hashed n-grams.

Build one from whatever corpus you can get hold of - your fine-tuning set,
last year's version of the benchmark, a scrape of the docs site - then ask
whether each eval sample shows up in it.

    index = NgramIndex(n=13)
    index.add_file("training_data.jsonl", key="text")
    report = index.scan_task(task)
    print(report.summary())
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from .ngram import OverlapResult, ngram_hashes

__all__ = ["NgramIndex"]

_MAGIC = b"EVLTHIDX"
_FORMAT = 2


class NgramIndex:
    """Membership index over hashed n-grams.

    ``track_docs=True`` remembers which document each n-gram came from, so a
    hit can tell you where to look. It costs a lot more memory; turn it off
    for corpora above a few hundred thousand documents and settle for a
    yes/no answer.
    """

    def __init__(self, n: int = 13, *, lowercase: bool = True, track_docs: bool = True):
        if n <= 0:
            raise ConfigError("n must be positive")
        self.n = n
        self.lowercase = lowercase
        self.track_docs = track_docs
        self._hashes: set[int] = set()
        self._owners: dict[int, set[str]] = {}
        self._doc_count = 0

    def __len__(self) -> int:
        return len(self._hashes)

    def __repr__(self) -> str:
        return (
            f"NgramIndex(n={self.n}, docs={self._doc_count}, "
            f"ngrams={len(self._hashes)})"
        )

    @property
    def doc_count(self) -> int:
        return self._doc_count

    def add(self, text: str, doc_id: str | None = None) -> int:
        """Index one document. Returns how many new n-grams it contributed."""
        hashes = ngram_hashes(text, self.n, lowercase=self.lowercase)
        new = len(hashes - self._hashes)
        self._hashes |= hashes
        if self.track_docs and doc_id is not None:
            for h in hashes:
                self._owners.setdefault(h, set()).add(doc_id)
        self._doc_count += 1
        return new

    def add_many(self, texts: Iterable[str], *, prefix: str = "doc") -> int:
        """Index an iterable of strings, auto-numbering the doc ids."""
        count = 0
        for text in texts:
            self.add(text, f"{prefix}-{self._doc_count}" if self.track_docs else None)
            count += 1
        return count

    def add_file(
        self,
        path: str | Path,
        *,
        key: str | None = None,
        doc_id_key: str | None = None,
        encoding: str = "utf-8",
    ) -> int:
        """Index a .jsonl (one object per line) or a plain text file.

        For .jsonl, ``key`` picks the field to index; without it every string
        value in the object is concatenated, which is the forgiving default
        when you don't know the schema.
        """
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"corpus file not found: {path}")

        added = 0
        with path.open("r", encoding=encoding, errors="replace") as fh:
            if path.suffix in (".jsonl", ".ndjson"):
                for lineno, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a corrupt line in a dump is not worth dying over
                    text = self._text_of(record, key)
                    if not text:
                        continue
                    doc_id = (
                        str(record.get(doc_id_key))
                        if doc_id_key and isinstance(record, Mapping)
                        else f"{path.name}:{lineno}"
                    )
                    self.add(text, doc_id)
                    added += 1
            else:
                text = fh.read()
                self.add(text, path.name)
                added = 1
        return added

    @staticmethod
    def _text_of(record: Any, key: str | None) -> str:
        if isinstance(record, str):
            return record
        if not isinstance(record, Mapping):
            return str(record)
        if key is not None:
            value = record.get(key)
            return "" if value is None else str(value)
        return " ".join(str(v) for v in record.values() if isinstance(v, (str, int, float)))

    def lookup(self, text: str) -> OverlapResult:
        """How much of ``text`` is already in the index."""
        hashes = ngram_hashes(text, self.n, lowercase=self.lowercase)
        if not hashes:
            # Shorter than n tokens: we genuinely cannot tell. Say so with
            # total=0 rather than reporting a reassuring 0.0.
            return OverlapResult(0.0, 0, 0, [])
        hits = hashes & self._hashes
        doc_ids: list[str] = []
        if self.track_docs and hits:
            owners: set[str] = set()
            for h in hits:
                owners |= self._owners.get(h, set())
                if len(owners) >= 10:
                    break
            doc_ids = sorted(owners)[:10]
        return OverlapResult(len(hits) / len(hashes), len(hits), len(hashes), doc_ids)

    def contains(self, text: str, *, threshold: float = 0.5) -> bool:
        """Is at least ``threshold`` of this text already in the corpus?"""
        return self.lookup(text).fraction >= threshold

    def save(self, path: str | Path) -> None:
        """Write the index to disk. Binary, not human readable."""
        path = Path(path)
        payload = {
            "format": _FORMAT,
            "n": self.n,
            "lowercase": self.lowercase,
            "track_docs": self.track_docs,
            "doc_count": self._doc_count,
            "hashes": self._hashes,
            "owners": self._owners,
        }
        with path.open("wb") as fh:
            fh.write(_MAGIC)
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> NgramIndex:
        """Read an index written by :meth:`save`.

        This unpickles, so only load index files you produced yourself.
        """
        path = Path(path)
        with path.open("rb") as fh:
            if fh.read(len(_MAGIC)) != _MAGIC:
                raise ConfigError(f"{path} is not an evalith index file")
            payload = pickle.load(fh)
        if payload.get("format") != _FORMAT:
            raise ConfigError(
                f"{path} was written by a different version of evalith "
                f"(format {payload.get('format')}, expected {_FORMAT}); rebuild it"
            )
        index = cls(
            n=payload["n"],
            lowercase=payload["lowercase"],
            track_docs=payload["track_docs"],
        )
        index._hashes = payload["hashes"]
        index._owners = payload["owners"]
        index._doc_count = payload["doc_count"]
        return index

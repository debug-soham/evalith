"""Caching model responses between runs.

The motivating problem: you tweak one validator and want to re-score 500
samples. Nothing about the prompts changed, so paying for 500 completions
again is pure waste - and worse, a non-deterministic model means your
"before" and "after" numbers differ for reasons that have nothing to do
with the change you made.

A cache entry is keyed by model name, the exact messages, and the sampling
parameters. Change any of those and you get a fresh call.

    from evalith.cache import DiskCache

    run(task, model, cache=DiskCache(".evalith-cache"))

sqlite rather than a directory of files: evals run concurrently, and sqlite
handles that without us inventing a locking scheme.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .types import Completion, Message, Usage

__all__ = ["Cache", "DiskCache", "MemoryCache", "cache_key"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS completions (
    key        TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    text       TEXT NOT NULL,
    payload    TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS completions_model ON completions (model);
"""


def cache_key(model: str, messages: Sequence[Message], params: dict[str, Any]) -> str:
    """A stable hash of everything that could change the response."""
    material = json.dumps(
        {
            "model": model,
            "messages": [m.to_dict() for m in messages],
            # sort_keys so {"a":1,"b":2} and {"b":2,"a":1} agree
            "params": params,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@runtime_checkable
class Cache(Protocol):
    """Anything that can remember completions."""

    async def get(self, key: str) -> Completion | None: ...

    async def set(self, key: str, completion: Completion) -> None: ...


def _encode(completion: Completion) -> str:
    return json.dumps(
        {
            "text": completion.text,
            "model": completion.model,
            "input_tokens": completion.usage.input_tokens,
            "output_tokens": completion.usage.output_tokens,
            "stop_reason": completion.stop_reason,
            "latency_ms": completion.latency_ms,
        }
    )


def _decode(payload: str) -> Completion:
    data = json.loads(payload)
    return Completion(
        text=data["text"],
        model=data.get("model", ""),
        usage=Usage(data.get("input_tokens", 0), data.get("output_tokens", 0)),
        stop_reason=data.get("stop_reason"),
        latency_ms=data.get("latency_ms", 0.0),
    )


class MemoryCache:
    """In-process cache. Dies with the process; useful in tests."""

    def __init__(self) -> None:
        self._data: dict[str, Completion] = {}
        self.hits = 0
        self.misses = 0

    async def get(self, key: str) -> Completion | None:
        found = self._data.get(key)
        if found is None:
            self.misses += 1
        else:
            self.hits += 1
        return found

    async def set(self, key: str, completion: Completion) -> None:
        self._data[key] = completion

    def __len__(self) -> int:
        return len(self._data)


class DiskCache:
    """sqlite-backed cache that survives between runs."""

    def __init__(self, path: str | Path = ".evalith-cache/completions.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self._lock = asyncio.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        # WAL lets readers run while a writer holds the table, which is the
        # normal state of affairs when samples finish in parallel.
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.commit()

    def _get_sync(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT payload FROM completions WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def _set_sync(self, key: str, model: str, text: str, payload: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO completions "
            "(key, model, text, payload, created_at) VALUES (?, ?, ?, ?, ?)",
            (key, model, text, payload, time.time()),
        )
        self._conn.commit()

    async def get(self, key: str) -> Completion | None:
        async with self._lock:
            payload = await asyncio.to_thread(self._get_sync, key)
        if payload is None:
            self.misses += 1
            return None
        self.hits += 1
        return _decode(payload)

    async def set(self, key: str, completion: Completion) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._set_sync,
                key,
                completion.model,
                completion.text,
                _encode(completion),
            )

    def __len__(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM completions").fetchone()[0]

    def clear(self, *, model: str | None = None) -> int:
        """Drop cached completions. Returns how many went."""
        if model is None:
            cursor = self._conn.execute("DELETE FROM completions")
        else:
            cursor = self._conn.execute(
                "DELETE FROM completions WHERE model = ?", (model,)
            )
        self._conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        self._conn.close()

    def __repr__(self) -> str:
        return f"DiskCache({str(self.path)!r}, entries={len(self)})"

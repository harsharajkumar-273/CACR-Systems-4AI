"""Write-ahead change log (WAL), log-backed store, and a log-following cache node.

- Every effective KB change is appended to the ChangeLog with a log sequence number (LSN). LSN == KB version,
  so "version" is now a durable, totally ordered history that can be replayed.
- The log is the source of truth for ordering and recovery: the store can be rebuilt by replaying it.
- A CacheNode follows the log with its own applied_lsn. Applying a record triggers policy invalidation.
  Lag (head - applied_lsn) is the window in which an eager, log-driven cache can serve stale answers.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .generator import MockLLM
from .retriever import BM25Retriever
from .service import RAGService
from .store import Changes, VersionedStore


@dataclass(frozen=True)
class LogRecord:
    lsn: int
    op: tuple
    doc_ids: frozenset
    chunk_ids: frozenset

    @property
    def changes(self) -> Changes:
        return Changes(self.doc_ids, self.chunk_ids, self.lsn)


def _op_to_json(op):
    return [list(x) if isinstance(x, tuple) else x for x in op]


def _op_from_json(op):
    return tuple(tuple(x) if isinstance(x, list) else x for x in op)


class ChangeLog:
    def __init__(self, path: str | None = None):
        self.records: list = []
        self.path = path
        if path and os.path.exists(path):
            with open(path) as f:
                for line in f:
                    d = json.loads(line)
                    self.records.append(LogRecord(d["lsn"], _op_from_json(d["op"]), frozenset(d["docs"]),
                                                  frozenset(d["chunks"])))

    @property
    def head(self) -> int:
        return self.records[-1].lsn if self.records else 0

    def append(self, op: tuple, changes: Changes) -> LogRecord:
        assert changes.version == self.head + 1, "LSN must be dense and ordered"
        rec = LogRecord(changes.version, op, changes.doc_ids, changes.chunk_ids)
        self.records.append(rec)
        if self.path:  # write-ahead style: flushed before the append returns
            with open(self.path, "a") as f:
                f.write(json.dumps({"lsn": rec.lsn, "op": _op_to_json(op), "docs": sorted(rec.doc_ids),
                                    "chunks": sorted(rec.chunk_ids)}) + "\n")
                f.flush()
                os.fsync(f.fileno())
        return rec

    def read_from(self, lsn: int, limit: int | None = None) -> list:
        """Records with LSN > lsn, in order."""
        out = self.records[lsn:]  # dense LSNs starting at 1
        return out[:limit] if limit else out


class WALStore(VersionedStore):
    """VersionedStore whose every effective write is logged. Initial documents are bootstrapped through the log."""

    def __init__(self, log: ChangeLog, docs: dict | None = None):
        super().__init__()
        self.log = log
        for doc_id, texts in (docs or {}).items():
            self.apply(("put", doc_id, tuple(texts)))

    def apply(self, op: tuple) -> Changes:
        changes = super().apply(op)
        if changes:
            self.log.append(op, changes)
        return changes

    @classmethod
    def recover(cls, log: ChangeLog) -> "WALStore":
        """Rebuild the KB by replaying the log (no new log records are written)."""
        store = cls(ChangeLog())
        for rec in log.records:
            VersionedStore.apply(store, rec.op)
        store.log = log
        return store


class CacheNode:
    """A cache replica: RAGService + log cursor. poll() applies pending log records (eager invalidation)."""

    def __init__(self, store, log, policy, *, sync_reads=False, refresh_hot=None, k=3, llm=None, cache=None,
                 applied_lsn=None):
        self.svc = RAGService(store, BM25Retriever(), llm or MockLLM(), policy, k=k, audit=True)
        if cache is not None:
            self.svc.cache = cache
        self.log, self.sync_reads, self.refresh_hot = log, sync_reads, refresh_hot
        self.applied_lsn = log.head if applied_lsn is None else applied_lsn
        self.hits: dict = {}
        self.unread: set = set()  # refreshed entries nobody has read yet
        self.refresh_calls = self.refresh_used = self.refresh_wasted = 0

    @property
    def lag(self) -> int:
        return self.log.head - self.applied_lsn

    def poll(self, limit: int | None = None) -> int:
        recs = self.log.read_from(self.applied_lsn, limit)
        gone = set()
        for rec in recs:
            for entry in self.svc.policy.on_update(self.svc, rec.changes):
                self.svc._evict(entry, f"log lsn {rec.lsn}")
                gone.add(entry.query)
            self.applied_lsn = rec.lsn
        if self.refresh_hot and recs:
            self._refresh(gone)
        return len(recs)

    def _refresh(self, gone: set) -> None:
        """Proactively rebuild HOT entries (>= refresh_hot hits) that just became invalid."""
        svc = self.svc
        todo = [q for q in gone if self.hits.get(q, 0) >= self.refresh_hot]
        for q, entry in list(svc.cache.entries.items()):
            if self.hits.get(q, 0) >= self.refresh_hot and not svc.policy.check(entry, svc)[0]:
                svc._evict(entry, "refresh")
                todo.append(q)
        for q in todo:
            before = svc.metrics.queries
            svc.query(q)
            svc.metrics.queries = before  # a refresh is not a user query
            self.refresh_calls += 1
            if q in self.unread:
                self.refresh_wasted += 1  # refreshed again before anyone read the previous refresh
            self.unread.add(q)

    def query(self, q: str):
        if self.sync_reads:
            self.poll()  # read-your-writes: catch up with the log head before serving
        res = self.svc.query(q)
        if res.hit:
            self.hits[q] = self.hits.get(q, 0) + 1
        if q in self.unread:
            self.unread.discard(q)
            self.refresh_used += 1
        return res

    def finish(self) -> None:
        self.refresh_wasted += len(self.unread)
        self.unread.clear()

"""Versioned, chunked document store with immutable snapshots.

Every effective change replaces the current snapshot with a new immutable one (copy-on-write),
so a reader that pinned a snapshot is never affected by later writes (snapshot isolation).
A chunk's *version* is its content digest.
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<doc_id>#<index>"
    doc_id: str
    text: str
    digest: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "digest", hashlib.sha1(self.text.encode()).hexdigest()[:12])


@dataclass(frozen=True)
class Changes:
    doc_ids: frozenset
    chunk_ids: frozenset  # added, removed or modified chunks
    version: int

    def __bool__(self) -> bool:
        return bool(self.chunk_ids)


class Snapshot:
    """Immutable view of the KB at one version."""

    def __init__(self, version: int, docs: dict):
        self.version = version
        self.docs = docs  # doc_id -> tuple[Chunk]
        self.chunks = {c.chunk_id: c for cs in docs.values() for c in cs}
        self.memo: dict = {}  # per-snapshot derived data (e.g. retrieval index)


class VersionedStore:
    def __init__(self, docs: dict | None = None):
        self._lock = threading.RLock()
        self._snap = Snapshot(0, {})
        for doc_id, texts in (docs or {}).items():
            self.apply(("put", doc_id, tuple(texts)))

    def snapshot(self) -> Snapshot:
        return self._snap  # single reference read; snapshots are immutable

    @property
    def version(self) -> int:
        return self._snap.version

    def apply(self, op: tuple) -> Changes:
        """op is ("put", doc_id, texts[, ids]) or ("del", doc_id). No-op writes do not create a version.

        `ids` optionally gives stable chunk identities (e.g. from diff alignment); default is positional."""
        kind, doc_id = op[0], op[1]
        with self._lock:
            cur = self._snap
            old = cur.docs.get(doc_id, ())
            if kind == "put":
                ids = op[3] if len(op) > 3 else range(len(op[2]))
                new = tuple(Chunk(f"{doc_id}#{i}", doc_id, t) for i, t in zip(ids, op[2]))
            elif kind == "del":
                new = ()
            else:
                raise ValueError(f"unknown op {kind!r}")
            old_map = {c.chunk_id: c.digest for c in old}
            new_map = {c.chunk_id: c.digest for c in new}
            changed = frozenset(
                cid for cid in old_map.keys() | new_map.keys() if old_map.get(cid) != new_map.get(cid)
            )
            if not changed:
                return Changes(frozenset(), frozenset(), cur.version)
            docs = dict(cur.docs)
            if new:
                docs[doc_id] = new
            else:
                docs.pop(doc_id, None)
            self._snap = Snapshot(cur.version + 1, docs)
            return Changes(frozenset({doc_id}), changed, self._snap.version)

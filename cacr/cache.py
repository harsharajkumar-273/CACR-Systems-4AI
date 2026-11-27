"""Cache entries with an inverted dependency index (chunk -> entries, doc -> entries)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


def signature(evidence) -> tuple:
    return tuple((c.chunk_id, c.digest) for c in evidence)


def doc_of(chunk_id: str) -> str:
    return chunk_id.rsplit("#", 1)[0]


@dataclass
class Entry:
    query: str
    answer: str
    evidence: tuple  # ((chunk_id, digest), ...) in rank order
    created_at: float
    validated_version: int  # last KB version at which evidence was known to be current

    @property
    def docs(self) -> frozenset:
        return frozenset(doc_of(cid) for cid, _ in self.evidence)


class Cache:
    def __init__(self):
        self.entries: dict = {}
        self._by_chunk = defaultdict(set)
        self._by_doc = defaultdict(set)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, query: str):
        return self.entries.get(query)

    def put(self, entry: Entry) -> None:
        self.evict(entry.query)
        self.entries[entry.query] = entry
        for cid, _ in entry.evidence:
            self._by_chunk[cid].add(entry.query)
        for d in entry.docs:
            self._by_doc[d].add(entry.query)

    def evict(self, query: str):
        entry = self.entries.pop(query, None)
        if entry:
            for cid, _ in entry.evidence:
                self._by_chunk[cid].discard(query)
            for d in entry.docs:
                self._by_doc[d].discard(query)
        return entry

    def touching_chunks(self, chunk_ids) -> list:
        qs = set().union(*(self._by_chunk.get(c, ()) for c in chunk_ids)) if chunk_ids else set()
        return [self.entries[q] for q in sorted(qs)]

    def touching_docs(self, doc_ids) -> list:
        qs = set().union(*(self._by_doc.get(d, ()) for d in doc_ids)) if doc_ids else set()
        return [self.entries[q] for q in sorted(qs)]

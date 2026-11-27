"""Invalidation policies.

valid(entry, svc)      -> may this entry be served now? (lazy check at lookup)
on_update(svc, change) -> entries to evict eagerly after a KB update
"""
from __future__ import annotations


class Policy:
    name = "base"
    cacheable = True

    def check(self, entry, svc) -> tuple:
        """(servable, reason). Policies without a lazy check can only say they did not verify."""
        return self.valid(entry, svc), "served without verification"

    def valid(self, entry, svc) -> bool:
        return True

    def on_update(self, svc, changes) -> list:
        return []


class NoCache(Policy):
    name = "none"
    cacheable = False


class TTL(Policy):
    def __init__(self, ttl: float):
        self.ttl = ttl
        self.name = f"ttl-{ttl:g}"

    def valid(self, entry, svc) -> bool:
        return svc.clock() - entry.created_at <= self.ttl


class DocLevel(Policy):
    """Baseline: evict every entry whose evidence came from any updated document."""
    name = "doc-level"

    def on_update(self, svc, changes) -> list:
        return svc.cache.touching_docs(changes.doc_ids)


class ChunkLevel(Policy):
    """Evict only entries whose evidence contains a changed chunk. Blind to phantoms (V2)."""
    name = "chunk-level"

    def on_update(self, svc, changes) -> list:
        return svc.cache.touching_chunks(changes.chunk_ids)


class Cacr(Policy):
    """Lazy revalidation: if the KB moved since the entry was last validated, re-run retrieval (cheap, no
    LLM) and serve only if the evidence signature is unchanged. Catches stale evidence, phantoms and
    poisoned admissions."""
    name = "cacr"

    def check(self, entry, svc) -> tuple:
        snap = svc.store.snapshot()
        if entry.validated_version == snap.version:
            return True, f"verified: KB unchanged since v{snap.version}"  # zero-cost hit
        if svc.signature(entry.query, snap) == entry.evidence:
            entry.validated_version = snap.version
            return True, f"verified: KB moved to v{snap.version} but this answer's evidence is unchanged"
        return False, "evidence changed"

    def valid(self, entry, svc) -> bool:
        return self.check(entry, svc)[0]

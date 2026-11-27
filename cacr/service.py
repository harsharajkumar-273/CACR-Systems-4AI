"""RAG service: retrieval + generation + cache, with snapshot pinning and an optimistic admission guard."""
from __future__ import annotations

from dataclasses import dataclass

from .cache import Cache, Entry, signature


@dataclass
class Metrics:
    queries: int = 0
    hits: int = 0
    llm_calls: int = 0
    retrievals: int = 0
    evictions: int = 0
    unnecessary_evictions: int = 0  # evicted while still consistent (audit only)
    race_discards: int = 0  # guard rejected an admission because an update landed mid-generation
    poisoned_admissions: int = 0  # admitted an already-stale answer (audit only)
    stale_hits: int = 0  # filled in by the harness (ground truth)


@dataclass
class Result:
    """A served answer plus its consistency verdict.

    as_of_version: KB version the evidence was last verified against.
    kb_version:    KB version at the moment this result is returned.
    fresh:         as_of_version == kb_version (the answer matches the current KB).
    """
    answer: str
    hit: bool
    status: str  # "hit" | "miss" | "rebuilt" | "uncached"
    reason: str
    as_of_version: int
    kb_version: int
    evidence: tuple
    changes: tuple = ()

    @property
    def fresh(self) -> bool:
        return self.as_of_version == self.kb_version

    def describe(self) -> str:
        ev = ", ".join(f"{c}@{d[:6]}" for c, d in self.evidence) or "-"
        flag = "FRESH" if self.fresh else f"STALE (answer is from v{self.as_of_version})"
        out = (f"{self.status.upper():<8} {flag:<28} v{self.kb_version}  {self.answer}\n"
               f"           why: {self.reason}\n           evidence: {ev}")
        for c in self.changes:
            out += f"\n           changed: {c}"
        return out


def describe_change(old: tuple, new: tuple) -> tuple:
    o, n = dict(old), dict(new)
    out = [f"{c} modified" for c in n if c in o and o[c] != n[c]]
    out += [f"{c} no longer retrieved (removed or outranked)" for c in o if c not in n]
    out += [f"{c} newly retrieved" for c in n if c not in o]
    if not out and old != new:
        out.append("ranking order changed")
    return tuple(out)


class RAGService:
    def __init__(self, store, retriever, llm, policy, *, k=3, race_guard=True, max_retries=2,
                 clock=lambda: 0.0, audit=False):
        self.store, self.retriever, self.llm, self.policy = store, retriever, llm, policy
        self.k, self.race_guard, self.max_retries = k, race_guard, max_retries
        self.clock, self.audit = clock, audit
        self.cache = Cache()
        self.metrics = Metrics()
        self.evicted: dict = {}  # query -> (entry, reason) of the last eviction, to explain a rebuild

    # -- helpers ---------------------------------------------------------
    def signature(self, query, snap) -> tuple:
        self.metrics.retrievals += 1
        return signature(self.retriever.retrieve(snap, query, self.k))

    def fresh_answer(self, query) -> str:
        """Ground truth: uncounted fresh pipeline on the current snapshot."""
        ev = self.retriever.retrieve(self.store.snapshot(), query, self.k)
        return self.llm.peek(query, ev)

    def _evict(self, entry, why: str = "evicted") -> None:
        self.cache.evict(entry.query)
        self.evicted[entry.query] = (entry, why)
        self.metrics.evictions += 1
        if self.audit and self.fresh_answer(entry.query) == entry.answer:
            self.metrics.unnecessary_evictions += 1

    # -- write path ------------------------------------------------------
    def apply_update(self, op):
        changes = self.store.apply(op)
        if changes:
            for entry in self.policy.on_update(self, changes):
                self._evict(entry, f"update changed {sorted(changes.chunk_ids)}")
        return changes

    # -- read path -------------------------------------------------------
    def query(self, q: str) -> Result:
        self.metrics.queries += 1
        entry = self.cache.get(q)
        if entry is not None:
            ok, why = self.policy.check(entry, self)
            if ok:
                self.metrics.hits += 1
                return Result(entry.answer, True, "hit", why, entry.validated_version, self.store.version,
                              entry.evidence)
            self._evict(entry, why)
        prior = self.evicted.pop(q, None)

        def done(answer, sig, as_of, why, cached):
            changes = describe_change(prior[0].evidence, sig) if prior else ()
            status = "rebuilt" if prior else ("miss" if cached else "uncached")
            reason = (f"{prior[1]}; regenerated" if prior else why)
            if not cached and prior:
                status = "uncached"
            return Result(answer, False, status, reason, as_of, self.store.version, sig, changes)

        for attempt in range(self.max_retries + 1):
            snap = self.store.snapshot()  # pin: the whole answer derives from this snapshot
            evidence = self.retriever.retrieve(snap, q, self.k)
            self.metrics.retrievals += 1
            answer = self.llm.generate(q, evidence)  # updates may land during this call
            self.metrics.llm_calls += 1
            if not self.policy.cacheable:
                return done(answer, signature(evidence), snap.version, "caching disabled", False)

            sig = signature(evidence)
            validated = snap.version
            cur = self.store.snapshot()
            if cur.version != snap.version:
                if not self.race_guard:
                    if self.audit and self.fresh_answer(q) != answer:
                        self.metrics.poisoned_admissions += 1
                else:
                    if self.signature(q, cur) == sig:
                        validated = cur.version
                    else:
                        self.metrics.race_discards += 1
                        if attempt < self.max_retries:
                            continue
                        return done(answer, sig, snap.version,
                                    "KB changed during generation; answer is snapshot-consistent but not cached",
                                    False)  # snapshot-consistent, but not cached
            self.cache.put(Entry(q, answer, sig, self.clock(), validated))
            if validated != snap.version:
                why = f"KB changed during generation (v{snap.version}->v{validated}); evidence re-verified before caching"
            elif attempt:
                why = f"KB changed during generation; stale draft discarded, regenerated ({attempt} retry)"
            else:
                why = "no cached entry"
            return done(answer, sig, validated, why, True)
        raise AssertionError("unreachable")

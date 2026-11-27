# Consistency model

This is the contract the cache must satisfy. Every design choice in `cacr/` follows from it.

## Definitions

- **KB state.** The knowledge base is a sequence of immutable snapshots `S_0, S_1, ...`. Every effective
  document change (put or delete) produces a new snapshot. A chunk's *version* is its content digest.
- **Pipeline.** `P(q, S) = G(q, R(q, S))`, where `R` is retrieval (top-k chunks, ranked) and `G` is generation.
  `R` is deterministic given a snapshot.
- **Evidence signature.** `E(q, S)` = the ordered tuple `((chunk_id, digest), ...)` returned by `R(q, S)`.
- **Cache entry.** `(q, a, E_e, v_e)`: the answer `a` was generated from evidence `E_e` read from snapshot `S_{v_e}`.

## Version consistency (the property we enforce)

A cached entry is **consistent at state `S`** iff `E(q, S) == E_e`.

The cached answer is then built from exactly the evidence a fresh run would use. For a deterministic generator
this implies the answer equals a fresh answer. For a real LLM it is the strongest checkable proxy, because
sampling noise is not a KB-consistency violation.

**Serving rule.** An entry may be served only if it is consistent at the current state.

**Admission rule.** An entry may be admitted only if it is consistent at the moment of admission
(no *poisoned* entries).

**Snapshot isolation for generation.** One answer is derived from one snapshot. Retrieval pins a snapshot
and generation uses only that pinned evidence, so an answer never mixes old and new document versions.

## Violations we measure

| ID | Name | Meaning |
|----|------|---------|
| V1 | Stale evidence | A chunk in the entry's evidence changed or was deleted, and the entry is still served. |
| V2 | Phantom | No evidence chunk changed, but a new or edited chunk now ranks into the top-k. Dependency tracking on retrieved evidence alone cannot see this (like phantom reads in databases). |
| V3 | Poisoned admission | An update landed between retrieval and cache write, and the stale answer was cached anyway. |

## Efficiency metric

**Unnecessary invalidation:** an entry was evicted although it was still consistent. These cost LLM calls
and give no correctness benefit.

## What each policy guarantees

| Policy | V1 | V2 | V3 | Unnecessary evictions |
|--------|----|----|----|-----------------------|
| none | n/a | n/a | n/a | n/a (no cache) |
| ttl | no | no | no | many |
| doc-level eager | yes | **no** | only with admission guard | many (sibling chunks) |
| chunk-level eager | yes | **no** | only with admission guard | none |
| cacr (lazy revalidation) | yes | yes | yes (even without guard) | none |

## Out of scope

Real-LLM answer equivalence (semantic judging), multi-node cache coherence, and linearizable reads at return
time. Under snapshot isolation an answer is consistent as of its pinned snapshot. A write that lands after
retrieval can still make a *returned* answer outdated, which no cache can prevent without blocking writers.

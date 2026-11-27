"""Benchmark: compare invalidation policies on identical workloads.

    python3 -m cacr.bench [--events 3000] [--update-ratio 0.15] [--seed 0] [--race-prob 0.3] [--csv out.csv]
"""
from __future__ import annotations

import argparse
import csv

from .generator import MockLLM
from .policies import Cacr, ChunkLevel, DocLevel, NoCache, TTL
from .retriever import BM25Retriever
from .service import RAGService
from .store import VersionedStore
from .workload import build_workload
from .corpus import build_real_workload


def run(workload, policy, *, race_guard=True, max_retries=2, k=3, llm=None, observe=None) -> dict:
    """observe(svc, event, result) is called after every query (used for per-query latency)."""
    store = VersionedStore(workload.initial_docs)
    llm = llm if llm is not None else MockLLM()
    t = [0]
    svc = RAGService(store, BM25Retriever(), llm, policy, k=k, race_guard=race_guard,
                     max_retries=max_retries, clock=lambda: t[0], audit=True)
    pending = [None]

    def hook():  # an update lands while the LLM is generating
        op, pending[0] = pending[0], None
        if op is not None:
            svc.apply_update(op)

    llm.latency_hook = hook
    for i, ev in enumerate(workload.events):
        t[0] = i
        if ev.kind == "update":
            svc.apply_update(ev.op)
            continue
        pending[0] = ev.mid
        res = svc.query(ev.query)
        if observe:
            observe(svc, ev, res)
        if res.hit and svc.fresh_answer(ev.query) != res.answer:
            svc.metrics.stale_hits += 1
        if pending[0] is not None:  # no LLM call happened (cache hit): land the update after the query
            op, pending[0] = pending[0], None
            svc.apply_update(op)
    m = svc.metrics
    return {
        "hit_rate": m.hits / m.queries if m.queries else 0.0,
        "stale_hits": m.stale_hits,
        "stale_hit_rate": m.stale_hits / m.hits if m.hits else 0.0,
        "llm_calls": m.llm_calls,
        "retrievals": m.retrievals,
        "evictions": m.evictions,
        "unnecessary_evictions": m.unnecessary_evictions,
        "race_discards": m.race_discards,
        "poisoned_admissions": m.poisoned_admissions,
    }


COLS = ["hit_rate", "stale_hits", "stale_hit_rate", "llm_calls", "retrievals", "evictions",
        "unnecessary_evictions", "race_discards", "poisoned_admissions"]


def fmt_row(name, r):
    return (f"{name:<22}{r['hit_rate']:>8.1%}{r['stale_hits']:>8}{r['stale_hit_rate']:>9.1%}"
            f"{r['llm_calls']:>8}{r['retrievals']:>8}{r['evictions']:>7}{r['unnecessary_evictions']:>8}"
            f"{r['race_discards']:>8}{r['poisoned_admissions']:>9}")


HEADER = (f"{'config':<22}{'hit%':>8}{'stale':>8}{'stale%':>9}{'LLM':>8}{'retr.':>8}{'evict':>7}"
          f"{'unnec.':>8}{'discard':>8}{'poison':>9}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=3000)
    ap.add_argument("--update-ratio", type=float, default=0.15)
    ap.add_argument("--race-prob", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus", help="path to data/wikipedia_revisions.json: run the real-corpus experiments C/D")
    ap.add_argument("--queries-per-update", type=int, default=4)
    ap.add_argument("--csv")
    a = ap.parse_args(argv)
    rows = []

    if a.corpus:
        wl = build_real_workload(a.corpus, seed=a.seed, queries_per_update=a.queries_per_update)
        n_up = sum(e.kind == "update" for e in wl.events)
        print(f"\n== C. Real Wikipedia revisions  (docs={len(wl.initial_docs)}, events={len(wl.events)}, "
              f"real updates={n_up}, queries/update={a.queries_per_update}) ==")
        print(HEADER)
        for p in [NoCache(), TTL(50), TTL(500), DocLevel(), ChunkLevel(), Cacr()]:
            r = run(wl, p)
            rows.append({"experiment": "C", "config": p.name, **r})
            print(fmt_row(p.name, r))
        wl = build_real_workload(a.corpus, seed=a.seed, queries_per_update=a.queries_per_update,
                                 race_prob=a.race_prob)
        print(f"\n== D. Real revisions landing mid-generation  (race_prob={a.race_prob}) ==")
        print(HEADER)
        for p in [DocLevel(), ChunkLevel(), Cacr()]:
            for guard in (False, True):
                r = run(wl, p, race_guard=guard)
                name = f"{p.name}{'+guard' if guard else ''}"
                rows.append({"experiment": "D", "config": name, **r})
                print(fmt_row(name, r))
        if a.csv:
            _write(a.csv, rows)
        return

    wl = build_workload(seed=a.seed, n_events=a.events, update_ratio=a.update_ratio)
    print(f"\n== A. No concurrent writes  (events={a.events}, update_ratio={a.update_ratio}, seed={a.seed}) ==")
    print(HEADER)
    for p in [NoCache(), TTL(50), TTL(500), DocLevel(), ChunkLevel(), Cacr()]:
        r = run(wl, p)
        rows.append({"experiment": "A", "config": p.name, **r})
        print(fmt_row(p.name, r))

    wl = build_workload(seed=a.seed, n_events=a.events, update_ratio=a.update_ratio, race_prob=a.race_prob)
    print(f"\n== B. Updates landing mid-generation  (race_prob={a.race_prob}) ==")
    print(HEADER)
    for p in [DocLevel(), ChunkLevel(), Cacr()]:
        for guard in (False, True):
            r = run(wl, p, race_guard=guard)
            name = f"{p.name}{'+guard' if guard else ''}"
            rows.append({"experiment": "B", "config": name, **r})
            print(fmt_row(name, r))
    if a.csv:
        _write(a.csv, rows)


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "config"] + COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

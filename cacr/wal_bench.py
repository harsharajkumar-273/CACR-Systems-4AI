"""Change-log experiments.

    python3 -m cacr.wal_bench [--corpus data/wikipedia_revisions.json] [--events 3000]

W1  Lag: a cache node that learns about updates only by polling the log every N events.
W2  Crash recovery: restart a node after downtime; compare cold start, warm + log replay, warm + CACR.
"""
from __future__ import annotations

import argparse
import copy

from .corpus import build_real_workload
from .policies import Cacr, ChunkLevel
from .wal import CacheNode, ChangeLog, WALStore
from .workload import build_workload


def _serve(node, ev, acc):
    res = node.query(ev.query)
    acc["queries"] += 1
    acc["hits"] += res.hit
    acc["lag"] += node.lag
    if res.hit and node.svc.fresh_answer(ev.query) != res.answer:
        acc["stale"] += 1


def _acc():
    return {"queries": 0, "hits": 0, "stale": 0, "lag": 0}


def run_lag(wl, make_policy, poll_every, *, sync_reads=False, refresh_hot=None):
    log = ChangeLog()
    store = WALStore(log, wl.initial_docs)
    node = CacheNode(store, log, make_policy(), sync_reads=sync_reads, refresh_hot=refresh_hot)
    acc = _acc()
    for i, ev in enumerate(wl.events):
        if ev.kind == "update":
            store.apply(ev.op)
        else:
            _serve(node, ev, acc)
        if poll_every and (i + 1) % poll_every == 0:
            node.poll()
    node.finish()
    m = node.svc.metrics
    return {"hit": acc["hits"] / acc["queries"], "stale": acc["stale"],
            "stale_pct": acc["stale"] / acc["hits"] if acc["hits"] else 0.0,
            "llm": m.llm_calls, "refresh": node.refresh_calls, "wasted": node.refresh_wasted,
            "used": node.refresh_used, "mean_lag": acc["lag"] / acc["queries"], "retr": m.retrievals}


def w1(wl, label):
    print(f"\n== W1: log lag ({label}); node polls the log every N events ==")
    print(f"{'config':<26}{'poll N':>7}{'mean lag':>9}{'hit%':>7}{'stale':>7}{'stale%':>8}{'LLM':>6}{'refr':>6}{'wasted':>7}{'retr':>7}")
    cfgs = [
        ("log-eager (chunk-level)", ChunkLevel, dict()),
        ("log+sync reads (chunk)", ChunkLevel, dict(sync_reads=True)),
        ("cacr (+log cursor)", Cacr, dict()),
        ("cacr + hot refresh (>=3)", Cacr, dict(refresh_hot=3)),
    ]
    for n in (1, 10, 50, 200):
        for name, pol, kw in cfgs:
            r = run_lag(wl, pol, n, **kw)
            print(f"{name:<26}{n:>7}{r['mean_lag']:>9.1f}{r['hit']:>7.1%}{r['stale']:>7}{r['stale_pct']:>8.1%}"
                  f"{r['llm']:>6}{r['refresh']:>6}{r['wasted']:>7}{r['retr']:>7}")
        print()


def run_recovery(wl, crash_at, downtime, window):
    out = {}
    events = wl.events
    for variant in ("cold restart", "warm + log replay (chunk)", "warm + lazy check (cacr)"):
        policy = ChunkLevel if "chunk" in variant else Cacr
        log = ChangeLog()
        store = WALStore(log, wl.initial_docs)
        pre = CacheNode(store, log, policy(), sync_reads=True)
        acc0 = _acc()
        for ev in events[:crash_at]:
            if ev.kind == "update":
                store.apply(ev.op)
            else:
                _serve(pre, ev, acc0)
        persisted, lsn = copy.deepcopy(pre.svc.cache), pre.applied_lsn
        for ev in events[crash_at:crash_at + downtime]:  # node is down; the KB keeps changing
            if ev.kind == "update":
                store.apply(ev.op)
        cache = None if variant == "cold restart" else persisted
        node = CacheNode(store, log, policy(), cache=cache, applied_lsn=lsn if cache is not None else log.head,
                         sync_reads=("replay" in variant))
        restored = len(node.svc.cache)
        missed = log.head - node.applied_lsn
        acc = _acc()
        for ev in events[crash_at + downtime:crash_at + downtime + window]:
            if ev.kind == "update":
                store.apply(ev.op)
            else:
                _serve(node, ev, acc)
        out[variant] = {"restored": restored, "missed": missed, "hit": acc["hits"] / max(1, acc["queries"]),
                        "stale": acc["stale"], "llm": node.svc.metrics.llm_calls}
    return out


def w2(wl, label, crash_at, downtime, window):
    r = run_recovery(wl, crash_at, downtime, window)
    print(f"\n== W2: crash recovery ({label}); crash at event {crash_at}, down {downtime} events, then {window} events ==")
    print(f"{'variant':<28}{'restored':>9}{'missed LSNs':>12}{'hit%':>7}{'stale':>7}{'LLM calls':>10}")
    for k, v in r.items():
        print(f"{k:<28}{v['restored']:>9}{v['missed']:>12}{v['hit']:>7.1%}{v['stale']:>7}{v['llm']:>10}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus")
    ap.add_argument("--events", type=int, default=3000)
    a = ap.parse_args(argv)
    wl = build_workload(seed=0, n_events=a.events, update_ratio=0.1)
    w1(wl, "synthetic")
    w2(wl, "synthetic", a.events // 2, 200, 400)
    if a.corpus:
        wr = build_real_workload(a.corpus, seed=0)
        w1(wr, "real Wikipedia")
        w2(wr, "real Wikipedia", len(wr.events) // 2, 150, 400)


if __name__ == "__main__":
    main()

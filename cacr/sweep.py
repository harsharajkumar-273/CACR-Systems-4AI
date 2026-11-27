"""Sensitivity sweeps: when does each policy matter?

    python3 -m cacr.sweep [--corpus data/wikipedia_revisions.json] [--csv results_sweep.csv] [--quick]

S1  update ratio (synthetic)         S2  corpus density (synthetic; more docs per topic = more phantoms)
S3  queries per update (real)        S4  answer length (real; assumed cost model)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace

from .bench import run
from .bench_infer import measure
from .corpus import build_real_workload
from .inference import PRESETS, PrefixKV
from .policies import Cacr, ChunkLevel, DocLevel, NoCache, TTL
from .workload import build_workload

POLICIES = [TTL(500), DocLevel(), ChunkLevel(), Cacr()]
ROWS: list = []


def _policy_table(sweep, label, xs, make_wl):
    print(f"\n== {sweep}: {label} ==")
    print(f"{label:>12} | " + " | ".join(f"{p.name:^26}" for p in POLICIES))
    print(f"{'':>12} | " + " | ".join(f"{'stale%':>7}{'LLM':>8}{'retr':>9}" for _ in POLICIES))
    for x in xs:
        wl = make_wl(x)
        cells = []
        for p in POLICIES:
            r = run(wl, type(p)(*([500] if isinstance(p, TTL) else [])))
            cells.append(f"{r['stale_hit_rate']:>7.1%}{r['llm_calls']:>8}{r['retrievals']:>9}")
            ROWS.append({"sweep": sweep, "x": x, "policy": p.name, "stale_hit_rate": r["stale_hit_rate"],
                         "stale_hits": r["stale_hits"], "llm_calls": r["llm_calls"],
                         "retrievals": r["retrievals"], "hit_rate": r["hit_rate"]})
        print(f"{x:>12} | " + " | ".join(f"{c:^26}" for c in cells))


def s1(events):
    _policy_table("S1", "update_ratio", [0.02, 0.05, 0.10, 0.20, 0.40],
                  lambda u: build_workload(seed=0, n_events=events, update_ratio=u))


def s2(events):
    _policy_table("S2", "n_docs", [40, 120, 240, 480],
                  lambda n: build_workload(seed=0, n_events=events, n_docs=n, update_ratio=0.15))


def s3(corpus):
    _policy_table("S3", "queries/upd", [1, 4, 16, 64],
                  lambda q: build_real_workload(corpus, seed=0, queries_per_update=q))


def s4(corpus):
    wl = build_real_workload(corpus, seed=0)
    base = PRESETS["laptop"]
    print("\n== S4: answer_tokens (real workload, laptop preset, ASSUMED speeds): speedup vs no cache ==")
    print(f"{'answer tok':>11} | {'kv-prefix':>10} | {'cacr':>8} | {'cacr+kv':>8} | {'KV prefill share of no-cache time':>34}")
    for n in [20, 50, 150, 400]:
        cost = replace(base, answer_tokens=n)
        t0 = measure(wl, cost, NoCache(), None)["total_s"]
        kv = measure(wl, cost, NoCache(), PrefixKV)["total_s"]
        ca = measure(wl, cost, Cacr(), None)["total_s"]
        both = measure(wl, cost, Cacr(), PrefixKV)["total_s"]
        # share of an uncached call spent on prefill for a typical 3-chunk prompt (~600 tok)
        prefill_share = (600 / cost.prefill_tok_s) / (600 / cost.prefill_tok_s + n / cost.decode_tok_s)
        print(f"{n:>11} | {t0 / kv:>9.2f}x | {t0 / ca:>7.2f}x | {t0 / both:>7.2f}x | {prefill_share:>33.0%}")
        ROWS.append({"sweep": "S4", "x": n, "policy": "kv-prefix", "speedup": t0 / kv})
        ROWS.append({"sweep": "S4", "x": n, "policy": "cacr", "speedup": t0 / ca})
        ROWS.append({"sweep": "S4", "x": n, "policy": "cacr+kv-prefix", "speedup": t0 / both})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus")
    ap.add_argument("--csv")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    events = 800 if a.quick else 3000
    s1(events)
    s2(events)
    if a.corpus:
        s3(a.corpus)
        s4(a.corpus)
    if a.csv:
        keys = ["sweep", "x", "policy", "stale_hit_rate", "stale_hits", "llm_calls", "retrievals", "hit_rate", "speedup"]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(ROWS)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()

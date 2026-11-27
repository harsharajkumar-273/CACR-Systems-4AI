"""Answer cache vs LLM KV cache vs both, under an assumed inference cost model.

    python3 -m cacr.bench_infer [--corpus data/wikipedia_revisions.json] [--preset laptop|gpu|both]
"""
from __future__ import annotations

import argparse

from .bench import run
from .corpus import build_real_workload
from .inference import PRESETS, BlendKV, PrefixKV, TimedLLM, load_cost
from .policies import Cacr, ChunkLevel, NoCache
from .workload import build_workload

CONFIGS = [  # (label, policy factory, kv factory)
    ("no cache", NoCache, None),
    ("kv-prefix only", NoCache, PrefixKV),
    ("kv-blend only (approx)", NoCache, BlendKV),
    ("chunk-level", ChunkLevel, None),
    ("cacr", Cacr, None),
    ("cacr + kv-prefix", Cacr, PrefixKV),
    ("cacr + kv-blend (approx)", Cacr, BlendKV),
]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0.0


def measure(wl, cost, policy, kv):
    llm = TimedLLM(cost, kv() if kv else None)
    lats, prev = [], [0.0, 0]

    def observe(svc, ev, res):
        d_llm = llm.total_s - prev[0]
        d_ret = svc.metrics.retrievals - prev[1]
        # the answer path's own retrieval is part of the query latency too
        lats.append(d_llm + d_ret * cost.retrieval_s)
        prev[0], prev[1] = llm.total_s, svc.metrics.retrievals

    r = run(wl, policy, llm=llm, observe=observe)
    return {
        "hit": r["hit_rate"], "stale": r["stale_hits"], "calls": r["llm_calls"],
        "pf_computed": llm.prefill_computed, "pf_saved": llm.prefill_saved,
        "total_s": sum(lats), "mean": sum(lats) / len(lats), "p95": pct(lats, 0.95),
    }


def table(wl, cost):
    print(f"\n-- cost model: {cost.name}: prefill {cost.prefill_tok_s:g} tok/s, decode {cost.decode_tok_s:g} tok/s, "
          f"{cost.answer_tokens} answer tokens, retrieval {cost.retrieval_s * 1000:g} ms")
    print(f"{'config':<26}{'hit%':>7}{'stale':>7}{'LLM':>7}{'prefill tok':>13}{'saved':>9}{'mean s':>9}{'p95 s':>9}{'total s':>10}{'speedup':>9}")
    base = None
    for label, pf, kvf in CONFIGS:
        m = measure(wl, cost, pf(), kvf)
        base = base or m["total_s"]
        print(f"{label:<26}{m['hit']:>7.1%}{m['stale']:>7}{m['calls']:>7}{m['pf_computed']:>13}{m['pf_saved']:>9}"
              f"{m['mean']:>9.3f}{m['p95']:>9.3f}{m['total_s']:>10.0f}{base / m['total_s']:>8.1f}x")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus")
    ap.add_argument("--preset", default="both", choices=["laptop", "gpu", "both"])
    ap.add_argument("--cost-json", help="measured CostModel from the Colab calibration; replaces the presets")
    ap.add_argument("--events", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.corpus:
        wl = build_real_workload(a.corpus, seed=a.seed)
        print(f"real Wikipedia workload: docs={len(wl.initial_docs)}, events={len(wl.events)}")
    else:
        wl = build_workload(seed=a.seed, n_events=a.events)
        print(f"synthetic workload: docs={len(wl.initial_docs)}, events={len(wl.events)}")
    print("NOTE: unless --cost-json is given, speeds are assumptions, not measurements; 'blend' is approximate and may change answer quality.")
    if a.cost_json:
        table(wl, load_cost(a.cost_json))
        return
    for name in (["laptop", "gpu"] if a.preset == "both" else [a.preset]):
        table(wl, PRESETS[name])


if __name__ == "__main__":
    main()

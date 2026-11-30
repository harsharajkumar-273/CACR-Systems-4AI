# CACR: a consistency-aware cache for continuously updated RAG

Cached RAG answers depend on several documents that change independently. TTLs serve stale answers, and
document-level invalidation both over-evicts and misses new documents that should now be retrieved. CACR
defines what "consistent" means for a cached answer (see [CONSISTENCY.md](CONSISTENCY.md)) and enforces it
cheaply: **lazy revalidation** of each entry's evidence signature, plus **snapshot pinning and an optimistic
admission guard** for updates that land mid-generation.

Pure Python 3 stdlib. No API keys. Fully seeded and deterministic.

```bash
python3 -m cacr.bench --csv results.csv          # run both experiments
python3 -m unittest discover -s tests -t .       # 45 tests
```

## The idea in detail

**The problem.** A RAG system answers a question by retrieving a few chunks from a document collection and having
an LLM write an answer from them. LLM calls are slow and expensive, so answers are cached. But the documents keep
changing, and a cached answer silently depends on the exact chunks it was built from. Existing fixes fail:

- **TTL** ignores what changed: it serves stale answers before expiry and discards good ones after.
- **Document-level invalidation** evicts every answer that touched an updated document, including answers whose
  own chunks did not change.
- **Chunk-level invalidation** is precise about the chunks it tracks but has a blind spot, the **phantom**: a new
  or edited chunk can start ranking into the top-k for a question without touching any chunk the cached answer
  used. The answer is outdated and nothing flags it (analogous to phantom reads in databases).

**The consistency model** (full spec in [CONSISTENCY.md](CONSISTENCY.md)). A cached answer is *consistent* iff
re-running retrieval on the current knowledge base returns the same evidence: same chunks, same content digests,
same order. Two rules follow. **Serving rule:** only serve an entry that is consistent now. **Admission rule:** only
cache an entry that is consistent at the moment it is cached. Generation uses **snapshot isolation**: one answer
derives from one immutable snapshot, never a mix of old and new versions. Three violations are measured: stale
evidence (V1), phantoms (V2), and poisoned admissions (V3: an update lands between retrieval and the cache write).

**The mechanism (CACR).** Chunk versions are content digests; the store keeps immutable snapshots, so every KB
version is a point in a history. Each cache entry records its evidence signature and the KB version it was last
verified at. A hit is served free if the KB has not moved; otherwise retrieval (no LLM) is re-run and the entry is
served only if its signature is unchanged. Misses pin a snapshot and re-check the evidence before admission, so a
write during generation cannot poison the cache. Every response reports its verdict (status, reason, verified
version, evidence, what changed).

**The serving-systems context.** The answer cache is compared with LLM KV caches (prefix and chunk-blend reuse),
which save prefill but still decode, and the two are shown to compose. A durable change log gives the KB a total
order (LSN = version), recovery by replay, and measurable replica lag, and shows that correctness still comes from
the read-time check rather than from the log.

**Contributions.** (1) A precise consistency model for cached RAG answers. (2) The phantom analysis. (3) A cheap
lazy-revalidation policy with a provable guarantee plus a race guard. (4) A reproducible evaluation on synthetic
and real edit histories, including when the guarantee matters. The technique is not claimed to be novel in
isolation; the model, the phantom analysis and the honest evaluation are the contribution.

**Headline results.** CACR serves zero stale answers in every experiment. On the synthetic stress workload,
chunk-level invalidation serves stale answers on 38% of hits; on real Wikipedia edits only 1.2%, so on real data the
guarantee is cheap rather than dramatic. The answer cache gives about 7x total-time speedup, under the assumed cost
model and again (6.9x) with speeds measured on a real model (Qwen2.5-3B, T4); a KV prefix cache alone gives 1.1x
in both because decoding dominates. With the real model, CACR hits reproduce fresh answers exactly (25/25) while
stale chunk-level hits never do (0/13).

## Consistency shown on every retrieval

`RAGService.query()` returns a `Result` that says whether the answer is consistent and why:
`status` (hit / miss / rebuilt / uncached), `reason`, `as_of_version` (KB version the evidence was verified
against), `kb_version` (current), `fresh` (`as_of_version == kb_version`), the exact `evidence` chunks with
content digests, and, when an answer was rebuilt, `changes` (which chunks were modified, newly retrieved, or no
longer retrieved). Policies that do not verify (TTL, doc/chunk-level) report `fresh=False` when they serve an
outdated answer, so staleness is visible rather than silent.

```bash
python3 -m cacr.demo     # unchanged / unrelated update / dependent update / phantom / mid-generation race
```

## Layout

| File | Role |
|------|------|
| `cacr/store.py` | Chunked store, copy-on-write immutable snapshots, content-digest chunk versions |
| `cacr/retriever.py` | Deterministic BM25 over a snapshot |
| `cacr/generator.py` | `MockLLM`, a deterministic function of the evidence, so ground truth is exact |
| `cacr/cache.py` | Entries with an inverted dependency index (chunk -> answers, doc -> answers) |
| `cacr/policies.py` | none, TTL, doc-level, chunk-level, **CACR** |
| `cacr/service.py` | Query path with snapshot pinning and the race guard |
| `cacr/workload.py`, `cacr/bench.py` | Seeded workload, replayed identically for every policy |
| `cacr/inference.py`, `cacr/bench_infer.py` | Assumed prefill/decode cost model, KV prefix/blend caches, comparison |
| `cacr/sweep.py` | Sensitivity sweeps: update rate, corpus density, read/write ratio, answer length |
| `cacr/wal.py`, `cacr/wal_bench.py` | Durable change log (LSN = KB version), log-following cache node, lag and crash-recovery experiments |
| `cacr/real_llm.py`, `colab/` | Real-model backend, calibration, prefix-KV and correctness experiments; Colab notebook and upload bundle |
| `cacr/demo.py` | Walkthrough of the per-response consistency verdict |
| `cacr/corpus.py`, `scripts/fetch_wikipedia.py` | Real Wikipedia revision history as the update stream |

## How CACR works

1. Each entry stores its evidence signature `((chunk_id, content_digest), ...)` and the KB version it was last validated at.
2. On a hit, if the KB version is unchanged the entry is served at zero cost. Otherwise retrieval is re-run
   (cheap, no LLM). If the signature is identical the entry is served and re-stamped, else it is evicted.
3. On a miss, retrieval pins a snapshot. Before admission, if a write landed meanwhile, evidence is re-checked.
   If it changed, the answer is discarded and retried (the guard).

## Results (seed 0, 3000 events, 15% updates, 100 Zipf queries, 120 docs)

**A. No concurrent writes**

| policy | hit % | stale hits | LLM calls | unnecessary evictions |
|--------|------:|-----------:|----------:|----------------------:|
| none | 0 | 0 | 2535 | n/a |
| ttl-50 | 52.0 | 96 | 1218 | 740 |
| ttl-500 | 83.6 | 921 | 417 | 63 |
| doc-level | 82.9 | 652 | 433 | 124 |
| chunk-level | 88.4 | 863 | 293 | 0 |
| **cacr** | 80.8 | **0** | **486** | **0** |

**B. Updates landing mid-generation** (30% of queries, targeted at the query's topic)

| config | stale hits | poisoned admissions | LLM calls |
|--------|-----------:|--------------------:|----------:|
| doc-level | 621 | 207 | 948 |
| doc-level + guard | 428 | 0 | 1147 |
| chunk-level | 1031 | 148 | 634 |
| chunk-level + guard | 827 | 0 | 777 |
| cacr | 0 | 215 | 1003 |
| **cacr + guard** | **0** | 0 | 1094 |

Findings:
- CACR serves **zero stale answers** while cutting LLM calls by about 81% versus no cache (486 vs 2535).
- Chunk-level invalidation has no unnecessary evictions but **still serves many stale answers**, because it
  cannot see *phantoms*: new or edited chunks that now rank into the top-k (V2).
- The admission guard removes poisoned admissions (V3). The remaining stale hits for doc/chunk-level are phantoms.
- CACR is safe even without the guard, since lazy revalidation rejects poisoned entries. The guard mostly
  saves wasted evictions (hit rate 60.6% to 64.7%).
- The cost is retrievals: CACR re-runs retrieval on hits after any KB change (3294 retrievals vs 2535 for no
  cache). Retrieval is far cheaper than an LLM call, but the trade-off is real.

## Results on real data (50 Wikipedia articles, 271 real edits, 1555 events)

Update stream = real revision history (lead + first section of each article, newest 25 revisions each, fetched
Nov 2026); queries are synthesized from article text. `python3 -m cacr.bench --corpus data/wikipedia_revisions.json`.

| policy | hit % | stale hits | LLM calls | retrievals | unnecessary evictions |
|--------|------:|-----------:|----------:|-----------:|----------------------:|
| none | 0 | 0 | 1284 | 1284 | n/a |
| ttl-50 | 46.7 | 4 | 684 | 684 | 508 |
| ttl-500 | 78.3 | 57 | 279 | 279 | 115 |
| doc-level | 75.2 | 0 | 318 | 318 | 173 |
| chunk-level | 84.5 | 13 | 199 | 199 | 0 |
| **cacr** | 86.2 | **0** | **177** | 1112 | **0** |

**Mid-generation races** (experiment D: real edits pulled forward into a query's generation window, 30% of queries):

| config | hit % | stale hits | LLM calls | retrievals | poisoned admissions |
|--------|------:|-----------:|----------:|-----------:|--------------------:|
| doc-level | 70.1 | 1 | 206 | 206 | 0 |
| chunk-level | 77.2 | 10 | 157 | 157 | 0 |
| **cacr** | 78.8 | **0** | **146** | 553 | 0 |

(The guard variants added only retrievals here: doc-level and chunk-level had the same stale hits with and without it,
and CACR was identical apart from 29 more retrievals.)

Honest reading: on real edits **phantoms are rare** (chunk-level: 1.2% of hits stale, vs 38% on the synthetic
stress workload). Real edits mostly rewrite text in place and rarely change which chunks rank in the top-k.
CACR still has zero stale hits and the fewest LLM calls (it keeps entries chunk-level evicts when an edit
changes a chunk but not the top-k set), at the price of about 5.6x more retrievals than chunk-level. Doc-level
wastes 173 evictions on sibling-chunk edits; TTL is either stale or wasteful. Mid-generation races were modestly
harmful on this data (chunk-level 1.9% stale under races) and never to CACR.
Takeaway: the *correctness guarantee* is cheap on real data; the dramatic stale-rate gap appears only in
workloads where updates interact with query terms (the synthetic stress test).

*Data-snapshot note:* an earlier fetch of the same 50 articles (1,244 queries, 261 edits) gave chunk-level 5 stale hits
(0.5%) and CACR 179 LLM calls. Wikipedia's "newest 25 revisions" window moves over time, so exact counts shift between
fetches; the policy ordering does not. Tables below that use this data (inference, sweeps, change log) come from the
Nov 2026 fetch.

## Inference layer: answer cache vs LLM KV cache (assumed cost model)

`cacr/inference.py` adds a timing model (prefill and decode throughput) and two LLM KV caches:
**prefix** (vLLM-style: same chunks, same order, from the start of the prompt) and **blend**
(CacheBlend-style position-independent reuse, approximate). KV entries are keyed by chunk content digest, so a
changed chunk is never reused. Run: `python3 -m cacr.bench_infer --corpus data/wikipedia_revisions.json`.

**These speeds are assumptions, not measurements** (measured numbers are in the Colab section below; laptop-class small model: prefill 300 tok/s, decode 20 tok/s;
GPU-class: 5000 / 60; 150 answer tokens). Real Wikipedia workload, laptop preset:

| config | LLM calls | prefill tokens computed | mean s | p95 s | total s | speedup |
|--------|----------:|------------------------:|-------:|------:|--------:|--------:|
| no cache | 1284 | 486,009 | 8.82 | 9.39 | 11321 | 1.0x |
| kv-prefix only | 1284 | 54,542 | 7.70 | 8.54 | 9882 | 1.1x |
| chunk-level (13 stale hits) | 199 | 83,856 | 1.39 | 9.14 | 1783 | 6.3x |
| cacr | 177 | 74,930 | 1.24 | 9.09 | 1592 | 7.1x |
| cacr + kv-prefix | 177 | 41,258 | 1.15 | 8.55 | 1479 | 7.7x |

Findings (under the assumed model): the KV cache removes most **prefill** (about 89% of prompt tokens, because
the Zipf workload repeats prompts) but barely moves latency, since **decode dominates** (1.1x laptop, 1.0x GPU).
The answer cache skips the whole call, giving about 7x. They compose (7.7x) but KV adds little on top. KV caching
does trim the miss tail (p95 9.09 to 8.55 s), which the answer cache cannot. Conclusions depend on the
decode-heavy assumption (150 answer tokens); short answers or long prompts would raise the KV share.

## Sensitivity sweeps (`python3 -m cacr.sweep --corpus data/wikipedia_revisions.json`, raw data in `results_sweep.csv`)

Stale % = stale hits / hits. LLM = regenerations. Note that doc/chunk-level often show *fewer* LLM calls than
CACR partly because they skip regenerations that were actually needed (that is exactly what their stale hits are).

- **S1, update ratio (synthetic):** chunk-level stays stale on 37-47% of hits at every update rate from 2% to 40%
  (phantoms need only some updates, not many). CACR stays at 0%, and its LLM calls grow with update rate
  (208 to 587) but stay far below the no-cache level (about 2500).
- **S2, corpus density (synthetic, 40 to 480 docs on 16 topics):** more competing documents per topic means more
  phantoms: chunk-level staleness rises from 30% to 75%. On a sparse corpus (40 docs) doc-level is *less* stale
  than chunk-level (14.5% vs 30.4%) because evicting whole documents accidentally catches some phantoms.
- **S3, read/write ratio (real Wikipedia):** chunk-level stays at about 1-2% stale at every ratio (1.2-2.2%), so on
  real edits phantoms stay rare regardless of load. CACR stays at 0%, with LLM calls 122 to 282. Its cost is
  retrievals, which scale with query volume (356 to 9447): at 64 queries per update that is about 33 retrievals
  per LLM call. At the assumed 5 ms per retrieval this is small next to LLM time, but it grows with traffic.
  (TTL is not comparable across this sweep: its window is measured in events.)
- **S4, answer length (real workload, assumed speeds):** the KV prefix cache matters more when answers are short:
  1.94x speedup at 20 answer tokens versus 1.06x at 400, because prefill is 67% versus 9% of an uncached call.
  The answer cache is about 6.7-7.2x throughout, and combining them gives 9.0x down to 7.4x. These use the assumed
  laptop prefill speed (300 tok/s); with the measured T4 prefill (3,520 tok/s) prefill is a much smaller share,
  so the KV cache would help less (see the Colab section).

**Reading across the sweeps:** CACR's guarantee holds everywhere. How much it matters depends on corpus density and
how updates interact with queries (S1, S2), and on real edits that interaction is weak (S3). The KV cache and the
answer cache address different costs, and which dominates depends on answer length (S4).

## Change log (WAL): ordering, lag, recovery (`cacr/wal.py`, `python3 -m cacr.wal_bench --corpus data/wikipedia_revisions.json`)

Every effective KB write is appended to a durable `ChangeLog` (JSONL, fsync'd) with a dense LSN equal to the KB
version, so the KB can be rebuilt by replaying the log (`WALStore.recover`). A `CacheNode` follows the log with its
own `applied_lsn` and applies records by polling, which models replication lag. Experiments:

**W1, lag (real Wikipedia; node polls every N events; mean lag = LSNs behind at query time):**

| config | N=1 | N=50 (lag 3.8) | N=200 (lag 16.0) |
|--------|----:|---------------:|-----------------:|
| log-eager chunk-level, stale hits | 13 | 20 (1.8%) | 35 (3.2%) |
| log + sync reads (chunk-level) | 13 | 13 | 13 |
| cacr, stale hits | 0 | 0 | 0 |

- Log-driven invalidation alone is **stale during lag**: stale hits grow with lag (13 to 35 on real data).
- Reading the log head before serving (sync reads) removes the lag-induced staleness, but not phantoms (the
  remaining 13). CACR's version check needs no log at all for correctness and removes both.
- **Hot-entry refresh** (proactively regenerate entries with >= 3 hits when they go invalid) raised the hit rate
  slightly (86.2% to 87.2% real; 86.0% to 91.7% synthetic) but cost extra LLM calls (214 vs 177 real) and many
  retrievals, and about half of the real refreshes were never read (23 of 50 wasted). Modest benefit, real cost.

**W2, crash recovery (real Wikipedia; node down for 150 events; next 400 events):**

| variant | restored entries | hit % | stale hits | LLM calls |
|---------|-----------------:|------:|-----------:|----------:|
| cold restart | 0 | 67.8% | 0 | 103 |
| warm cache + log replay (chunk-level) | 103 | 86.9% | 7 | 42 |
| warm cache + lazy check (CACR) | 121 | 91.9% | 0 | 26 |

A persisted cache survives restarts safely under CACR: each entry carries its validated version, so nothing needs
replaying, and it needed 75% fewer LLM calls than a cold start. Log replay also works but inherits chunk-level's
phantom blind spot (synthetic: 158 stale hits vs 0).

**What the log adds:** a durable total order, replayable recovery, and measurable replica lag. **What it does not
add:** correctness. That still comes from the read-time version check. Single process; replicas are simulated by
independent polling, not separate machines.

## Real model on Colab (Qwen2.5-3B-Instruct, Tesla T4)

`cacr/real_llm.py` and `colab/CACR_real_model.ipynb` run the real-model experiments on a Colab GPU (fp16 weights
via transformers, greedy decoding, real prefix-KV reuse with `DynamicCache`). To run: open the notebook in Colab,
set a GPU runtime, upload `colab/cacr_colab_bundle.zip` when prompted (code plus the 52 MB Wikipedia data), run all
cells (about 15-25 min). Build the bundle with `python3 scripts/make_colab_bundle.py` (or the `.sh` version where
`zip` exists) after `python3 scripts/fetch_wikipedia.py`. Results below are from one run (Nov 2026).

**Data note.** These experiments use the same Nov 2026 Wikipedia fetch as the other real-data tables in this README
(50 articles, 1,250 revisions, 1,284 queries), so the numbers are comparable across sections.

**1. Calibration (measured, replaces the assumed presets).** 12 prompts of 1-5 chunks, linear fit:

| quantity | assumed (laptop / GPU preset) | measured |
|----------|------------------------------:|---------:|
| prefill | 300 / 5000 tok/s | **3,520 tok/s** |
| decode | 20 / 60 tok/s | **22.8 tok/s** |
| answer length | 150 tokens | **18 tokens** (this model answers tersely) |
| fixed overhead | n/a | 0.02 s |

Greedy decoding was deterministic: the same prompt gave identical output on 3 repeats.

**2. Real prefix-KV reuse** (30 real prompts, mean 335 tokens, prefill time only):

| case | cached tokens | prefill s | saving |
|------|--------------:|----------:|-------:|
| cold | 0 | 0.118 | n/a |
| first-chunk hit | 127 | 0.081 | 32% |
| full-prefix hit | 312 | 0.057 | 52% |

**3. Answer-cache vs KV-cache comparison with the measured cost model**
(`python3 -m cacr.bench_infer --corpus data/wikipedia_revisions.json --cost-json results/cost.json`):

| config | hit % | stale hits | LLM calls | mean s | p95 s | total s | speedup |
|--------|------:|-----------:|----------:|-------:|------:|--------:|--------:|
| no cache | 0.0 | 0 | 1284 | 0.906 | 0.960 | 1163 | 1.0x |
| kv-prefix only | 0.0 | 0 | 1284 | 0.832 | 0.911 | 1068 | 1.1x |
| kv-blend only (approx) | 0.0 | 0 | 1284 | 0.840 | 0.897 | 1079 | 1.1x |
| chunk-level | 84.5 | 13 | 199 | 0.142 | 0.936 | 183 | 6.4x |
| **cacr** | 86.2 | **0** | **177** | 0.130 | 0.934 | 167 | **6.9x** |
| cacr + kv-prefix | 86.2 | 0 | 177 | 0.127 | 0.912 | 162 | 7.2x |
| cacr + kv-blend (approx) | 86.2 | 0 | 177 | 0.125 | 0.897 | 161 | 7.2x |

The conclusions from the assumed model survive measurement. The KV prefix cache removes 81% of prompt tokens
(332,822 of 410,380) yet gives only 1.1x, because decode still dominates: about 0.79 s of a 0.91 s uncached call
(18 tokens at 22.8 tok/s). The answer cache skips the whole call (6.9x), and the two compose (7.2x). Note this model
answers in 18 tokens, not 150, and decode still dominates because decode is about 150x slower per token than
prefill on this GPU (22.8 vs 3,520 tok/s); the earlier S4 sweep, run with laptop prefill speed, overstates the KV
cache's value for short answers on a fast-prefill GPU.

**4. Correctness with a real model.** For each cached hit, the model answered from the *cached* evidence and from
the *current* evidence:

| hits | n | exact match | mean token-F1 |
|------|--:|------------:|--------------:|
| CACR | 25 | **100%** | **1.000** |
| stale chunk-level | 13 | **0%** | 0.326 |

CACR hits share the current evidence, so they reproduce a fresh answer exactly. Every stale chunk-level hit gave a
different answer from a fresh run (for example, a cached "Decoder LLMs are not typically based on transformer
architecture..." against a fresh "Decoder-only language models like GPT have become more capable..."). Only 13
stale cases exist in this workload (25 were requested), so the stale row has a small sample.

The pure-Python parts (prompt segmentation, calibration fit, prefix experiment, case collection, F1) are
unit-tested with a fake backend; the model path was validated by this Colab run. The first run exposed a
`DynamicCache.crop` incompatibility with current `transformers` (it rejects a positive absolute length), fixed in
`cacr/real_llm.py` by cropping with a negative token count, which works in old and new versions.

## Caveats

- **Real-corpus queries are synthetic** (no query log); results use Wikipedia lead sections only.
- **Synthetic workload.** The phantom rate (stale % for doc/chunk-level) depends heavily on how updates
  interact with query terms. Treat the absolute numbers as workload-specific and the *ordering* as the result.
  The real-corpus and sensitivity experiments above address this.
- **Deterministic mock LLM.** Ground truth is exact because the answer is a function of the evidence. With a
  real LLM, consistency is evidence-signature equality, not semantic answer equality.
- **Concurrency is simulated** by injecting writes at the generation step (deterministic interleaving), not with OS threads.
- **Inference numbers are measured only for one setup**: Qwen2.5-3B on a Colab T4, one run, one answer-length
  regime (18 tokens). The earlier tables and sweeps (S4) still use the assumed presets. Other models, GPUs or
  answer lengths can shift the KV-cache share.
- **Small real-model correctness sample**: 25 CACR hits and 13 stale chunk-level hits (the workload produced only
  13). No retrieval-quality or semantic-equality evaluation of answers.
- Not yet covered: semantic (paraphrase) query matching, truly distributed replicas, a cheaper phantom predictor.

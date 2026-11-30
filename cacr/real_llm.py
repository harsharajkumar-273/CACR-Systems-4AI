"""Real-model measurements (run on a GPU, e.g. Colab; see colab/CACR_real_model.ipynb).

- HFBackend: Qwen-style chat model via transformers, greedy decoding, timed prefill/decode, real prefix-KV reuse.
- calibrate(): fits prefill/decode throughput -> a measured CostModel (replaces the assumed presets).
- prefix_experiment(): real cold vs warm-prefix prefill times.
- collect_cases()/compare_answers(): are cached answers what a fresh run would produce?

torch/transformers are imported lazily, so everything except HFBackend works (and is unit-tested) without them.
"""
from __future__ import annotations

import copy
import time
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass

from .bench import run
from .generator import MockLLM
from .inference import CostModel
from .policies import Cacr, ChunkLevel

SYSTEM = "You answer questions using only the provided context. Be concise."
SEG0 = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nContext:\n"
TAIL = "\nQuestion: {q}\nAnswer in one or two sentences using only the context.<|im_end|>\n<|im_start|>assistant\n"


def build_segments(chunks, query: str):
    """Prompt as independently tokenized segments, so a shared prefix has identical token ids.
    keys[i] identifies segment i for prefix-cache lookup; the last (question) segment is never cached."""
    segs = [SEG0] + [f"[{i + 1}] {c.text}\n" for i, c in enumerate(chunks)] + [TAIL.format(q=query)]
    keys = ["sys"] + [c.digest for c in chunks] + [None]
    return segs, keys


@dataclass
class RunResult:
    text: str
    prefill_s: float
    decode_s: float
    prompt_tokens: int
    cached_tokens: int
    gen_tokens: int


class HFBackend:
    def __init__(self, model_id="Qwen/Qwen2.5-3B-Instruct", max_cache_tokens=60_000):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda").eval()
        self.model_id = model_id
        self.device_name = torch.cuda.get_device_name(0)
        self.kv = OrderedDict()  # prefix key tuple -> (cache, n_tokens)
        self.kv_tokens, self.max_cache_tokens = 0, max_cache_tokens

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def clear_cache(self):
        self.kv.clear()
        self.kv_tokens = 0

    def _sync(self):
        self.torch.cuda.synchronize()
        return time.perf_counter()

    def run(self, segments, keys, max_new_tokens=96, use_prefix_cache=False) -> RunResult:
        from transformers import DynamicCache
        torch = self.torch
        ids = [self.tok(s, add_special_tokens=False, return_tensors="pt").input_ids[0] for s in segments]
        bounds, n = [], 0
        for t in ids:
            n += len(t)
            bounds.append(n)
        all_ids = torch.cat(ids)
        total = len(all_ids)

        # longest cached prefix over the cacheable segments (everything except the final question segment)
        matched, cache, cached_tokens = 0, None, 0
        if use_prefix_cache:
            for j in range(len(segments) - 1, 0, -1):
                key = tuple(keys[:j])
                if key in self.kv:
                    c, ntok = self.kv[key]
                    self.kv.move_to_end(key)
                    cache, cached_tokens, matched = copy.deepcopy(c), ntok, j
                    break
        if cache is None:
            cache = DynamicCache()

        with torch.no_grad():
            x = all_ids[cached_tokens:].unsqueeze(0).to("cuda")
            t0 = self._sync()
            out = self.model(input_ids=x, past_key_values=cache, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1)
            t1 = self._sync()
            cache = out.past_key_values

            if use_prefix_cache:  # store prefixes for later reuse (outside the timed region)
                for j in range(matched + 1, len(segments)):  # prefixes ending after segment j-1
                    key = tuple(keys[:j])
                    if key in self.kv:
                        continue
                    c = copy.deepcopy(cache)
                    # negative arg = "remove this many tokens": accepted by old and new transformers alike
                    # (new versions reject a positive absolute length)
                    c.crop(bounds[j - 1] - c.get_seq_length())
                    self.kv[key] = (c, bounds[j - 1])
                    self.kv_tokens += bounds[j - 1]
                while self.kv_tokens > self.max_cache_tokens and self.kv:
                    _, (_, nt) = self.kv.popitem(last=False)
                    self.kv_tokens -= nt

            gen = []
            t2 = self._sync()
            eos = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
            for _ in range(max_new_tokens):
                tid = int(nxt.item())
                if tid in eos:
                    break
                gen.append(tid)
                out = self.model(input_ids=nxt.unsqueeze(0), past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                nxt = out.logits[:, -1].argmax(-1)
            t3 = self._sync()
        return RunResult(self.tok.decode(gen, skip_special_tokens=True), t1 - t0, t3 - t2, total, cached_tokens, len(gen))


# ---------- pure-python experiment logic (unit-tested with a fake backend) ----------

def _ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    return slope, my - slope * mx


def calibrate(backend, chunk_pool, queries, n_chunks_list=(1, 2, 3, 5), reps=3, max_new=64):
    """Measure cold prefill (fit time = overhead + tokens / rate) and decode speed."""
    pts, dec_tok, dec_s, gens = [], 0, 0.0, []
    pool, qi = list(chunk_pool), 0
    backend.run(*build_segments(pool[:2], queries[0]), max_new_tokens=8)  # warm-up (CUDA init, kernels)
    for n in n_chunks_list:
        for r in range(reps):
            sel = [pool[(qi * 7 + i * 13) % len(pool)] for i in range(n)]
            res = backend.run(*build_segments(sel, queries[qi % len(queries)]), max_new_tokens=max_new)
            qi += 1
            pts.append((res.prompt_tokens, res.prefill_s))
            if res.gen_tokens > 4:
                dec_tok += res.gen_tokens
                dec_s += res.decode_s
                gens.append(res.gen_tokens)
    slope, intercept = _ols([p[0] for p in pts], [p[1] for p in pts])
    words = sum(len(c.text.split()) for c in pool[:200])
    toks = sum(backend.count_tokens(c.text) for c in pool[:200])
    cost = CostModel(
        name=f"measured: {backend.model_id} fp16 on {backend.device_name}",
        prefill_tok_s=round(1 / slope, 1) if slope > 0 else float("inf"),
        decode_tok_s=round(dec_tok / dec_s, 1),
        overhead_s=max(0.0, round(intercept, 4)),
        system_tokens=backend.count_tokens(SEG0),
        query_tokens=backend.count_tokens(TAIL.format(q="x" * 40)),
        answer_tokens=max(1, round(sum(gens) / len(gens))) if gens else 60,
        tokens_per_word=round(toks / max(1, words), 3),
    )
    return {"cost": asdict(cost), "points": pts}


def prefix_experiment(backend, chunk_sets, queries, max_new=1):
    """For each prompt: cold prefill vs. full-prefix hit vs. only-first-chunk hit (real KV reuse)."""
    rows = []
    for chunks, q in zip(chunk_sets, queries):
        segs, keys = build_segments(chunks, q)
        backend.clear_cache()
        cold = backend.run(segs, keys, max_new, use_prefix_cache=True)       # populates the cache
        full = backend.run(segs, keys, max_new, use_prefix_cache=True)       # identical prompt again
        backend.clear_cache()
        backend.run(*build_segments(chunks[:1], "warm"), max_new_tokens=max_new, use_prefix_cache=True)
        part = backend.run(segs, keys, max_new, use_prefix_cache=True)       # shares only the first chunk
        rows.append({"prompt_tokens": cold.prompt_tokens, "cold_s": cold.prefill_s, "full_hit_s": full.prefill_s,
                     "full_cached": full.cached_tokens, "part_hit_s": part.prefill_s, "part_cached": part.cached_tokens})
    n = len(rows)
    mean = lambda k: sum(r[k] for r in rows) / n
    return {"rows": rows, "mean": {k: mean(k) for k in rows[0]} if rows else {}}


class _Recorder(MockLLM):
    def __init__(self):
        super().__init__()
        self.chunks_by_answer = {}

    def generate(self, query, evidence):
        ans = super().generate(query, evidence)
        self.chunks_by_answer[ans] = list(evidence)
        return ans


def collect_cases(workload, n_each=25, k=3):
    """Replay the workload with the mock LLM and collect (cached evidence, fresh evidence) pairs:
    CACR cache hits, and chunk-level hits that are stale. A real model then answers both sides."""
    found = {"cacr": [], "chunk-level (stale)": []}
    for name, policy in (("cacr", Cacr()), ("chunk-level (stale)", ChunkLevel())):
        rec = _Recorder()

        def observe(svc, ev, res, name=name, rec=rec):
            if not res.hit:
                return
            cached = rec.chunks_by_answer.get(res.answer)
            fresh = svc.retriever.retrieve(svc.store.snapshot(), ev.query, svc.k)
            if cached is None:
                return
            is_stale = svc.fresh_answer(ev.query) != res.answer
            if name == "cacr" or is_stale:
                found[name].append({"query": ev.query, "cached": cached, "fresh": fresh, "stale": is_stale})

        run(workload, policy, llm=rec, observe=observe, k=k)
    out = {}
    for name, cases in found.items():
        step = max(1, len(cases) // n_each)
        out[name] = cases[::step][:n_each]
    return out


def token_f1(a: str, b: str) -> float:
    ta, tb = a.lower().split(), b.lower().split()
    if not ta and not tb:
        return 1.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def compare_answers(backend, cases_by_policy, max_new=96):
    """Real model answers from the cached evidence vs. the current evidence."""
    summary = {}
    for name, cases in cases_by_policy.items():
        rows = []
        for c in cases:
            a = backend.run(*build_segments(c["cached"], c["query"]), max_new_tokens=max_new)
            b = backend.run(*build_segments(c["fresh"], c["query"]), max_new_tokens=max_new)
            rows.append({"query": c["query"], "stale": c["stale"], "exact": a.text.strip() == b.text.strip(),
                         "f1": token_f1(a.text, b.text), "cached_answer": a.text, "fresh_answer": b.text})
        n = len(rows)
        summary[name] = {"n": n, "exact_match": sum(r["exact"] for r in rows) / n if n else None,
                         "mean_f1": sum(r["f1"] for r in rows) / n if n else None, "rows": rows}
    return summary


def determinism_check(backend, chunks, query, reps=3):
    outs = [backend.run(*build_segments(chunks, query), max_new_tokens=64).text for _ in range(reps)]
    return {"identical": len(set(outs)) == 1, "outputs": outs}

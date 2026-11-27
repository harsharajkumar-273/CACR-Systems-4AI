"""Inference cost layer: prefill/decode timing and LLM KV caches (prefix and chunk-blend).

IMPORTANT: speeds below are *assumptions* (presets), not measurements. They exist so the answer-cache vs
KV-cache comparison can be reasoned about; replace them with measured numbers from a real model
(see README, "Next: real model"). Token counts are estimated as 1.3 x words.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from .generator import MockLLM


def est_tokens(text: str, tokens_per_word: float = 1.3) -> int:
    return max(1, round(len(text.split()) * tokens_per_word))


@dataclass(frozen=True)
class CostModel:
    name: str
    prefill_tok_s: float   # prompt tokens processed per second
    decode_tok_s: float    # generated tokens per second
    overhead_s: float      # fixed per-call overhead
    retrieval_s: float = 0.005  # one retrieval / revalidation
    system_tokens: int = 120
    query_tokens: int = 12
    answer_tokens: int = 150
    tokens_per_word: float = 1.3


PRESETS = {
    "laptop": CostModel("laptop (small model, assumed)", prefill_tok_s=300, decode_tok_s=20, overhead_s=0.05),
    "gpu": CostModel("gpu-server (assumed)", prefill_tok_s=5000, decode_tok_s=60, overhead_s=0.02),
}


def load_cost(path: str) -> CostModel:
    """Load a CostModel saved by the Colab calibration (see cacr/real_llm.py)."""
    import json
    with open(path) as f:
        return CostModel(**json.load(f))


class _LRU:
    def __init__(self, capacity_tokens: int):
        self.cap, self.used, self.d = capacity_tokens, 0, OrderedDict()

    def get(self, key):
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        return None

    def put(self, key, tokens: int):
        if key in self.d:
            self.d.move_to_end(key)
            return
        self.d[key] = tokens
        self.used += tokens
        while self.used > self.cap and self.d:
            _, t = self.d.popitem(last=False)
            self.used -= t


class PrefixKV:
    """vLLM-style prefix cache: reuse requires the SAME chunks in the SAME order from the start of the
    prompt. Keyed by content digest, so a changed chunk can never be reused (consistent by construction)."""
    name = "prefix"

    def __init__(self, capacity_tokens: int = 200_000):
        self.lru = _LRU(capacity_tokens)

    def reuse(self, chunks, toks) -> int:
        saved, prefix = 0, ()
        for c, t in zip(chunks, toks):
            prefix += (c.digest,)
            if self.lru.get(prefix) is None:
                break
            saved += t
        prefix = ()
        for c, t in zip(chunks, toks):  # insert all prefixes of this prompt
            prefix += (c.digest,)
            self.lru.put(prefix, t)
        return saved


class BlendKV:
    """CacheBlend-style position-independent chunk reuse: a cached chunk is reused wherever it appears, but a
    fraction is recomputed to repair cross-chunk attention. APPROXIMATE (can change output quality)."""
    name = "blend"

    def __init__(self, capacity_tokens: int = 200_000, recompute_frac: float = 0.15):
        self.lru, self.frac = _LRU(capacity_tokens), recompute_frac

    def reuse(self, chunks, toks) -> int:
        saved = 0.0
        for c, t in zip(chunks, toks):
            if self.lru.get(c.digest) is not None:
                saved += t * (1 - self.frac)
            self.lru.put(c.digest, t)
        return int(saved)


class TimedLLM(MockLLM):
    """MockLLM that also accounts simulated inference time. Answers stay deterministic."""

    def __init__(self, cost: CostModel, kv=None, latency_hook=None):
        super().__init__(latency_hook)
        self.cost, self.kv = cost, kv
        self.total_s = 0.0
        self.prefill_computed = 0
        self.prefill_saved = 0

    def generate(self, query, evidence):
        c = self.cost
        toks = [est_tokens(ch.text, c.tokens_per_word) for ch in evidence]
        prompt = c.system_tokens + sum(toks) + c.query_tokens
        saved = 0
        if self.kv is not None:
            saved = self.kv.reuse(evidence, toks)
            if self.calls > 0:
                saved += c.system_tokens  # static system prompt is always cached after the first call
        computed = prompt - saved
        self.prefill_computed += computed
        self.prefill_saved += saved
        self.total_s += c.overhead_s + computed / c.prefill_tok_s + c.answer_tokens / c.decode_tok_s
        return super().generate(query, evidence)

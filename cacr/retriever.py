"""Deterministic BM25 retriever over a snapshot (pure stdlib)."""
from __future__ import annotations

import math
import re
from collections import defaultdict

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def _index(self, snap):
        idx = snap.memo.get("bm25")
        if idx is None:
            postings = defaultdict(list)
            lengths = {}
            for cid, chunk in snap.chunks.items():
                toks = tokenize(chunk.text)
                lengths[cid] = len(toks)
                tf = defaultdict(int)
                for t in toks:
                    tf[t] += 1
                for t, f in tf.items():
                    postings[t].append((cid, f))
            n = len(lengths)
            avgdl = (sum(lengths.values()) / n) if n else 0.0
            idx = (postings, lengths, avgdl, n)
            snap.memo["bm25"] = idx
        return idx

    def retrieve(self, snap, query: str, k: int = 3) -> list:
        postings, lengths, avgdl, n = self._index(snap)
        scores: dict = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            plist = postings.get(term)
            if not plist:
                continue
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for cid, f in plist:
                norm = 1 - self.b + self.b * lengths[cid] / avgdl
                scores[cid] += idf * f * (self.k1 + 1) / (f + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [snap.chunks[cid] for cid, _ in ranked]

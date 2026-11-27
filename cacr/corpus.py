"""Real-corpus workload from Wikipedia revision history (see scripts/fetch_wikipedia.py).

- Each article is split into paragraph chunks. Chunk identity is tracked across revisions by diff alignment
  (unchanged paragraphs keep their id, an edited paragraph keeps its id with new content, inserted ones
  get fresh ids), as a production ingestion pipeline would, so insertions don't spuriously rename every chunk.
- The update stream is the real revision sequence (per-article order is real; cross-article interleaving
  is by timestamp). Revisions whose cleaned text is unchanged are dropped.
- Queries are synthesized from each article's initial text (title terms + distinctive terms); there is no
  real query log. Documented limitation.
"""
from __future__ import annotations

import difflib
import json
import math
import random
import re
from collections import Counter, deque

from .retriever import tokenize
from .workload import Event, Workload

_STOP = set("the a an of and or in on at to for with by from is are was were be as it its this that which "
            "who whom has have had not but also their his her they he she we you i".split())


def clean_wikitext(s: str) -> str:
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"<ref[^>]*?/>", "", s)
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    prev = None
    while prev != s:  # strip (possibly nested) templates
        prev, s = s, re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = re.sub(r"\[\[(?:File|Image|Category):[^\n]*?\]\]\n?", "", s, flags=re.I)
    s = re.sub(r"\[\[([^\]|]*\|)?([^\]]*)\]\]", r"\2", s)
    s = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", s, flags=re.M)
    return s


def paragraphs(wikitext: str, min_chars: int = 60) -> list:
    out = []
    for line in clean_wikitext(wikitext).split("\n"):
        line = re.sub(r"^[*#:;]+\s*", "", line).strip()
        if len(line) >= min_chars:
            out.append(line)
    return out


class ChunkAligner:
    """Assigns stable chunk ids to a document's paragraphs across successive revisions."""

    def __init__(self):
        self._prev, self._next = {}, {}

    def align(self, doc: str, paras: list) -> list:
        old_p, old_ids = self._prev.get(doc, ([], []))
        nxt = self._next.get(doc, 0)
        ids = [None] * len(paras)
        sm = difflib.SequenceMatcher(None, old_p, paras, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("equal", "replace"):
                n = min(i2 - i1, j2 - j1)
                ids[j1:j1 + n] = old_ids[i1:i1 + n]
        for j in range(len(ids)):
            if ids[j] is None:
                ids[j] = nxt
                nxt += 1
        self._prev[doc], self._next[doc] = (list(paras), list(ids)), nxt
        return ids


def slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")


def _distinctive_terms(docs: dict, per_doc: int = 6) -> dict:
    df = Counter()
    toks = {}
    for d, paras in docs.items():
        toks[d] = Counter(t for p in paras for t in tokenize(p) if len(t) >= 4 and not t.isdigit() and t not in _STOP)
        df.update(toks[d].keys())
    n = len(docs)
    out = {}
    for d, tf in toks.items():
        scored = sorted(tf.items(), key=lambda kv: (-(1 + math.log(kv[1])) * math.log(n / df[kv[0]]), kv[0]))
        out[d] = [t for t, _ in scored[:per_doc]]
    return out


def build_real_workload(path: str, *, seed=0, queries_per_update=4, race_prob=0.0, zipf_s=1.0,
                        warmup_queries=200) -> Workload:
    rng = random.Random(seed)
    with open(path) as f:
        raw = json.load(f)
    aligner = ChunkAligner()
    initial, updates, titles = {}, [], {}
    for title, revs in raw.items():
        d = slug(title)
        titles[d] = title
        last = None
        for rv in sorted(revs, key=lambda r: r["ts"]):
            paras = paragraphs(rv["text"])
            if not paras or paras == last:
                continue
            ids = aligner.align(d, paras)
            if last is None:
                initial[d] = tuple(paras)  # default ids 0..n-1 match the aligner's first assignment
            else:
                updates.append((rv["ts"], ("put", d, tuple(paras), tuple(ids))))
            last = paras
    updates.sort(key=lambda u: u[0])
    ops = deque(op for _, op in updates)

    terms = _distinctive_terms(initial)
    queries = []
    for d in sorted(initial):
        tw = [t for t in tokenize(titles[d]) if t not in _STOP]
        queries += [" ".join(tw), " ".join(tw + terms[d][:1]), " ".join(terms[d][:3])]
    queries = [q for q in dict.fromkeys(queries) if q]
    rng.shuffle(queries)
    weights = [1 / (r + 1) ** zipf_s for r in range(len(queries))]

    def next_query():
        return rng.choices(queries, weights)[0]

    events = [Event("query", query=next_query()) for _ in range(warmup_queries)]
    while ops:
        for _ in range(queries_per_update):
            mid = ops.popleft() if ops and rng.random() < race_prob else None
            events.append(Event("query", query=next_query(), mid=mid))
        if ops:
            events.append(Event("update", op=ops.popleft()))
    return Workload(initial, events)

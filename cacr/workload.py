"""Synthetic, seeded workload: topical corpus, Zipf queries, and an interleaved update stream.

Ops are generated against a shadow world model so the identical sequence can be replayed against every
policy. A query event may carry a `mid` op that lands *during* that query's generation (the race).
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Event:
    kind: str  # "query" | "update"
    query: str = ""
    op: tuple = ()
    mid: tuple | None = None


@dataclass
class Workload:
    initial_docs: dict
    events: list


def build_workload(seed=0, n_docs=120, chunks_per_doc=3, n_topics=16, words_per_topic=14, n_queries=100,
                   n_events=3000, update_ratio=0.15, race_prob=0.0, zipf_s=1.0) -> Workload:
    rng = random.Random(seed)
    topic_words = [[f"t{t}w{i}" for i in range(words_per_topic)] for t in range(n_topics)]

    def make_chunk(topic):
        words = rng.sample(topic_words[topic], 12) + [f"common{rng.randrange(6)}" for _ in range(4)]
        rng.shuffle(words)
        return " ".join(words)

    world = {}  # doc_id -> (topic, [chunk texts])
    for i in range(n_docs):
        t = rng.randrange(n_topics)
        world[f"d{i}"] = (t, [make_chunk(t) for _ in range(chunks_per_doc)])
    initial = {d: tuple(c) for d, (_, c) in world.items()}

    queries, query_topic = [], {}
    for _ in range(n_queries):
        t = rng.randrange(n_topics)
        q = " ".join(rng.sample(topic_words[t], 2))
        queries.append(q)
        query_topic[q] = t
    weights = [1 / (r + 1) ** zipf_s for r in range(n_queries)]
    next_doc = [n_docs]

    def gen_targeted(q):
        """An edit aimed at query q: inject its terms into a chunk of a same-topic doc (likely to change q's evidence)."""
        cands = sorted(d for d, (t, _) in world.items() if t == query_topic[q])
        if not cands:
            return None
        d = rng.choice(cands)
        topic, texts = world[d]
        i = rng.randrange(len(texts))
        words = texts[i].split()
        for _ in range(3):
            words[rng.randrange(len(words))] = rng.choice(q.split())
        texts = list(texts)
        texts[i] = " ".join(words)
        world[d] = (topic, texts)
        return ("put", d, tuple(texts))

    def gen_update():
        r = rng.random()
        if r < 0.80 or len(world) < n_docs // 2:  # edit
            if r >= 0.80:  # forced add when the world got too small
                r = 0.85
            else:
                d = rng.choice(sorted(world))
                topic, texts = world[d]
                i = rng.randrange(len(texts))
                words = texts[i].split()
                for _ in range(rng.randint(2, 4)):
                    src = topic if rng.random() < 0.85 else rng.randrange(n_topics)
                    words[rng.randrange(len(words))] = rng.choice(topic_words[src])
                texts = list(texts)
                texts[i] = " ".join(words)
                world[d] = (topic, texts)
                return ("put", d, tuple(texts))
        if r < 0.95:  # add doc
            d = f"d{next_doc[0]}"
            next_doc[0] += 1
            t = rng.randrange(n_topics)
            texts = [make_chunk(t) for _ in range(chunks_per_doc)]
            world[d] = (t, texts)
            return ("put", d, tuple(texts))
        d = rng.choice(sorted(world))  # delete doc
        del world[d]
        return ("del", d)

    events = []
    for _ in range(n_events):
        if rng.random() < update_ratio:
            events.append(Event("update", op=gen_update()))
        else:
            q = rng.choices(queries, weights)[0]
            mid = (gen_targeted(q) or gen_update()) if rng.random() < race_prob else None
            events.append(Event("query", query=q, mid=mid))
    return Workload(initial, events)

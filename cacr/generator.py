"""Generators. MockLLM is a deterministic function of (query, evidence) so ground truth is exact.

Any object with generate(query, evidence) and peek(query, evidence) can be swapped in. `peek` must be an
uncounted, side-effect-free computation used only for auditing; with a real LLM, implement it as
evidence-signature equality.
"""
from __future__ import annotations

import hashlib


class MockLLM:
    def __init__(self, latency_hook=None):
        self.calls = 0
        self.latency_hook = latency_hook  # called mid-generation (used to inject concurrent updates)

    @staticmethod
    def compute(query: str, evidence) -> str:
        h = hashlib.sha1(query.encode())
        for c in evidence:
            h.update(c.chunk_id.encode())
            h.update(c.digest.encode())
        return "answer-" + h.hexdigest()[:10]

    def peek(self, query: str, evidence) -> str:
        return self.compute(query, evidence)

    def generate(self, query: str, evidence) -> str:
        self.calls += 1
        if self.latency_hook:
            self.latency_hook()
        return self.compute(query, evidence)

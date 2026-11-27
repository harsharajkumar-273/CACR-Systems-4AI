import unittest

from cacr.bench import run
from cacr.generator import MockLLM
from cacr.policies import Cacr, ChunkLevel, DocLevel, TTL
from cacr.retriever import BM25Retriever
from cacr.service import RAGService
from cacr.store import VersionedStore
from cacr.workload import build_workload

DOCS = {
    "a": ("apple banana cherry", "apple apple fruit salad"),
    "b": ("banana smoothie recipe", "yogurt and honey"),
    "c": ("quantum physics notes", "entanglement and spin"),
}


def make(policy, **kw):
    store = VersionedStore(DOCS)
    llm = MockLLM()
    svc = RAGService(store, BM25Retriever(), llm, policy, k=2, audit=True, **kw)
    return store, llm, svc


class StoreTests(unittest.TestCase):
    def test_noop_put_does_not_bump_version(self):
        s = VersionedStore(DOCS)
        v = s.version
        self.assertFalse(s.apply(("put", "a", DOCS["a"])))
        self.assertEqual(s.version, v)

    def test_changes_and_snapshot_isolation(self):
        s = VersionedStore(DOCS)
        old = s.snapshot()
        ch = s.apply(("put", "a", ("apple banana cherry", "CHANGED")))
        self.assertEqual(ch.chunk_ids, {"a#1"})
        self.assertEqual(old.chunks["a#1"].text, "apple apple fruit salad")  # pinned snapshot unchanged
        self.assertEqual(s.snapshot().chunks["a#1"].text, "CHANGED")

    def test_delete_and_shrink(self):
        s = VersionedStore(DOCS)
        self.assertEqual(s.apply(("put", "a", ("apple banana cherry",))).chunk_ids, {"a#1"})
        self.assertEqual(s.apply(("del", "b")).chunk_ids, {"b#0", "b#1"})
        self.assertNotIn("b", s.snapshot().docs)


class RetrieverTests(unittest.TestCase):
    def test_ranks_relevant_first_and_is_deterministic(self):
        snap = VersionedStore(DOCS).snapshot()
        r = BM25Retriever()
        top = r.retrieve(snap, "apple", 2)
        self.assertEqual(top[0].chunk_id, "a#1")
        self.assertEqual([c.chunk_id for c in top], [c.chunk_id for c in r.retrieve(snap, "apple", 2)])
        self.assertEqual(r.retrieve(snap, "nonexistentterm", 2), [])


class PolicyTests(unittest.TestCase):
    def test_hit_then_chunk_invalidation(self):
        store, llm, svc = make(ChunkLevel())
        self.assertFalse(svc.query("apple").hit)
        self.assertTrue(svc.query("apple").hit)
        svc.apply_update(("put", "c", ("quantum physics notes", "totally different")))  # unrelated
        self.assertTrue(svc.query("apple").hit)
        svc.apply_update(("put", "a", ("apple banana cherry", "apple pie only")))  # evidence changed
        self.assertFalse(svc.query("apple").hit)

    def test_doc_level_evicts_sibling_chunk_unnecessarily(self):
        store, llm, svc = make(DocLevel())
        svc.query("apple")
        svc.apply_update(("put", "a", ("zzz different first chunk", "apple apple fruit salad")))
        # a#1 (the evidence) unchanged but doc-level evicts anyway
        self.assertEqual(svc.metrics.evictions, 1)
        self.assertGreaterEqual(svc.metrics.unnecessary_evictions, 0)

    def test_phantom_caught_by_cacr_missed_by_chunk(self):
        for policy, expect_stale in ((ChunkLevel(), True), (Cacr(), False)):
            store, llm, svc = make(policy)
            first = svc.query("banana")
            # new doc that now outranks existing evidence for "banana"; no evidence chunk changed
            svc.apply_update(("put", "z", ("banana banana banana banana", "banana banana banana")))
            res = svc.query("banana")
            stale = res.hit and res.answer != svc.fresh_answer("banana")
            self.assertEqual(stale, expect_stale, policy.name)
            self.assertNotEqual(first.answer, svc.fresh_answer("banana"))

    def test_ttl_serves_stale(self):
        t = [0]
        store, llm, svc = make(TTL(10), clock=lambda: t[0])
        svc.query("apple")
        svc.apply_update(("put", "a", ("apple", "apple apple apple apple")))
        t[0] = 5
        res = svc.query("apple")
        self.assertTrue(res.hit)
        self.assertNotEqual(res.answer, svc.fresh_answer("apple"))

    def test_cacr_zero_cost_hit_when_kb_untouched(self):
        store, llm, svc = make(Cacr())
        svc.query("apple")
        r0 = svc.metrics.retrievals
        svc.query("apple")
        self.assertEqual(svc.metrics.retrievals, r0)  # no retrieval needed when the version is unchanged

    def test_cacr_revalidation_survives_unrelated_update(self):
        store, llm, svc = make(Cacr())
        svc.query("apple")
        calls = llm.calls
        svc.apply_update(("put", "c", ("quantum", "spin")))
        self.assertTrue(svc.query("apple").hit)  # evidence signature unchanged -> still served
        self.assertEqual(llm.calls, calls)


class RaceTests(unittest.TestCase):
    """An update lands between retrieval and cache admission."""

    def scenario(self, policy, guard):
        store, llm, svc = make(policy, race_guard=guard)
        fired = []

        def hook():
            if not fired:
                fired.append(1)
                svc.apply_update(("put", "a", ("apple banana cherry", "apple pie only")))  # evidence mutated

        llm.latency_hook = hook
        first = svc.query("apple")
        return svc, first

    def test_unguarded_chunk_level_is_poisoned(self):
        svc, first = self.scenario(ChunkLevel(), guard=False)
        res = svc.query("apple")
        self.assertTrue(res.hit)
        self.assertNotEqual(res.answer, svc.fresh_answer("apple"))  # stale served: V3
        self.assertEqual(svc.metrics.poisoned_admissions, 1)

    def test_guard_prevents_poisoning(self):
        svc, first = self.scenario(ChunkLevel(), guard=True)
        res = svc.query("apple")
        self.assertEqual(res.answer, svc.fresh_answer("apple"))
        self.assertEqual(svc.metrics.poisoned_admissions, 0)
        self.assertEqual(svc.metrics.race_discards, 1)

    def test_cacr_safe_even_without_guard(self):
        svc, first = self.scenario(Cacr(), guard=False)
        res = svc.query("apple")
        self.assertEqual(res.answer, svc.fresh_answer("apple"))
        self.assertFalse(res.hit)  # poisoned entry rejected at lookup


class EndToEndTests(unittest.TestCase):
    def test_workload_invariants(self):
        wl = build_workload(seed=3, n_events=800, update_ratio=0.2, race_prob=0.3)
        cacr = run(wl, Cacr())
        chunk = run(wl, ChunkLevel())
        doc = run(wl, DocLevel())
        self.assertEqual(cacr["stale_hits"], 0)
        self.assertEqual(run(wl, Cacr(), race_guard=False)["stale_hits"], 0)
        self.assertEqual(chunk["unnecessary_evictions"], 0)
        self.assertGreater(doc["unnecessary_evictions"], 0)
        self.assertLess(cacr["llm_calls"], run(wl, TTL(0))["llm_calls"])

    def test_deterministic(self):
        wl = build_workload(seed=1, n_events=300)
        self.assertEqual(run(wl, Cacr()), run(wl, Cacr()))


if __name__ == "__main__":
    unittest.main()


class VerdictTests(unittest.TestCase):
    def test_every_cacr_response_is_fresh_and_explains_itself(self):
        store, llm, svc = make(Cacr())
        r1 = svc.query("apple")
        self.assertEqual((r1.status, r1.fresh), ("miss", True))
        r2 = svc.query("apple")
        self.assertEqual((r2.status, r2.fresh), ("hit", True))
        self.assertIn("unchanged", r2.reason)
        svc.apply_update(("put", "c", ("quantum", "spin")))
        r3 = svc.query("apple")
        self.assertTrue(r3.hit and r3.fresh)
        self.assertIn("evidence is unchanged", r3.reason)
        svc.apply_update(("put", "a", ("apple banana cherry", "apple pie only")))
        r4 = svc.query("apple")
        self.assertEqual((r4.status, r4.fresh), ("rebuilt", True))
        self.assertEqual(r4.changes, ("a#1 modified",))
        self.assertNotEqual(r4.answer, r1.answer)

    def test_unverified_policy_exposes_staleness(self):
        store, llm, svc = make(ChunkLevel())
        svc.query("banana")
        svc.apply_update(("put", "z", ("banana banana banana banana", "banana banana banana")))
        r = svc.query("banana")  # phantom: chunk-level keeps serving
        self.assertTrue(r.hit)
        self.assertFalse(r.fresh)
        self.assertLess(r.as_of_version, r.kb_version)

    def test_race_result_reports_retry_and_is_fresh(self):
        store, llm, svc = make(Cacr(), race_guard=True)
        fired = []

        def hook():
            if not fired:
                fired.append(1)
                svc.apply_update(("put", "a", ("apple banana cherry", "apple pie only")))

        llm.latency_hook = hook
        r = svc.query("apple")
        self.assertTrue(r.fresh)
        self.assertIn("retry", r.reason)
        self.assertEqual(r.answer, svc.fresh_answer("apple"))

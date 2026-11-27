import unittest

from cacr.bench_infer import measure
from cacr.inference import PRESETS, BlendKV, PrefixKV, TimedLLM, est_tokens
from cacr.policies import Cacr, NoCache
from cacr.store import Chunk
from cacr.workload import build_workload


def ch(i, text="word " * 100):
    return Chunk(f"d#{i}", "d", text + str(i))


class KVTests(unittest.TestCase):
    def test_prefix_requires_same_leading_chunks(self):
        kv = PrefixKV()
        a, b, c = ch(1), ch(2), ch(3)
        t = [est_tokens(x.text) for x in (a, b)]
        self.assertEqual(kv.reuse([a, b], t), 0)          # cold
        self.assertEqual(kv.reuse([a, b], t), sum(t))      # identical prompt
        self.assertEqual(kv.reuse([b, a], t), 0)           # reordered: prefix broken
        self.assertEqual(kv.reuse([a, c], [t[0], est_tokens(c.text)]), t[0])  # shared leading chunk only

    def test_changed_chunk_is_never_reused(self):
        kv = PrefixKV()
        a = ch(1)
        kv.reuse([a], [est_tokens(a.text)])
        edited = Chunk(a.chunk_id, a.doc_id, a.text + " edited")  # same id, new content digest
        self.assertEqual(kv.reuse([edited], [est_tokens(edited.text)]), 0)  # consistent by construction

    def test_blend_is_position_independent_but_partial(self):
        kv = BlendKV(recompute_frac=0.2)
        a, b = ch(1), ch(2)
        t = est_tokens(a.text)
        kv.reuse([a], [t])
        self.assertEqual(kv.reuse([b, a], [est_tokens(b.text), t]), int(t * 0.8))

    def test_lru_capacity_evicts(self):
        kv = PrefixKV(capacity_tokens=150)
        a, b = ch(1), ch(2)
        t = est_tokens(a.text)
        kv.reuse([a], [t])
        kv.reuse([b], [t])  # evicts a
        self.assertEqual(kv.reuse([a], [t]), 0)


class TimingTests(unittest.TestCase):
    def test_accounting(self):
        cost = PRESETS["gpu"]
        llm = TimedLLM(cost)
        ev = [ch(1)]
        llm.generate("q", ev)
        expect = cost.overhead_s + (cost.system_tokens + est_tokens(ev[0].text) + cost.query_tokens) / cost.prefill_tok_s \
            + cost.answer_tokens / cost.decode_tok_s
        self.assertAlmostEqual(llm.total_s, expect)
        self.assertEqual(llm.prefill_saved, 0)

    def test_answers_unchanged_by_kv(self):
        a, b = TimedLLM(PRESETS["gpu"]), TimedLLM(PRESETS["gpu"], PrefixKV())
        ev = [ch(1), ch(2)]
        self.assertEqual(a.generate("q", ev), b.generate("q", ev))

    def test_ordering_of_configs(self):
        wl = build_workload(seed=2, n_events=600)
        cost = PRESETS["laptop"]
        none = measure(wl, cost, NoCache(), None)["total_s"]
        kv = measure(wl, cost, NoCache(), PrefixKV)["total_s"]
        cacr = measure(wl, cost, Cacr(), None)["total_s"]
        both = measure(wl, cost, Cacr(), PrefixKV)["total_s"]
        self.assertLess(kv, none)
        self.assertLess(cacr, none)
        self.assertLessEqual(both, cacr)
        self.assertEqual(measure(wl, cost, Cacr(), PrefixKV)["stale"], 0)


if __name__ == "__main__":
    unittest.main()

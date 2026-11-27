import hashlib
import unittest

from cacr.inference import CostModel, load_cost
from cacr.real_llm import (RunResult, build_segments, calibrate, collect_cases, compare_answers,
                           determinism_check, prefix_experiment, token_f1)
from cacr.store import Chunk, VersionedStore
from cacr.workload import build_workload


class FakeBackend:
    """Deterministic stand-in with exact, known timing: prefill = 0.01 + 0.001 s/token, decode = 0.02 s/token."""
    model_id, device_name = "fake-model", "fake-gpu"

    def __init__(self):
        self.cache = set()

    def count_tokens(self, text):
        return len(text.split())

    def clear_cache(self):
        self.cache.clear()

    def run(self, segments, keys, max_new_tokens=96, use_prefix_cache=False):
        toks = [len(s.split()) for s in segments]
        cached = 0
        if use_prefix_cache:
            for j in range(len(segments) - 1, 0, -1):
                if tuple(keys[:j]) in self.cache:
                    cached = sum(toks[:j])
                    break
            for j in range(1, len(segments)):
                self.cache.add(tuple(keys[:j]))
        total = sum(toks)
        text = "ans " + hashlib.sha1("".join(segments).encode()).hexdigest()[:6]
        return RunResult(text, 0.01 + 0.001 * (total - cached), 0.02 * 10, total, cached, 10)


def pool(n=12):
    return [Chunk(f"d#{i}", "d", " ".join(f"w{i}x{j}" for j in range(40 + i))) for i in range(n)]


class SegmentTests(unittest.TestCase):
    def test_shared_prefix_gives_identical_leading_segments(self):
        c = pool(4)
        s1, k1 = build_segments(c[:3], "q1")
        s2, k2 = build_segments([c[0], c[1], c[3]], "q2")
        self.assertEqual(s1[:3], s2[:3])
        self.assertEqual(k1[:3], k2[:3])
        self.assertNotEqual(k1[3], k2[3])
        self.assertIsNone(k1[-1])  # question segment is never cached


class ExperimentTests(unittest.TestCase):
    def test_calibration_recovers_known_speeds(self):
        out = calibrate(FakeBackend(), pool(), ["q a", "q b"], reps=2)
        cost = out["cost"]
        self.assertAlmostEqual(cost["prefill_tok_s"], 1000, delta=15)
        self.assertAlmostEqual(cost["overhead_s"], 0.01, delta=0.005)
        self.assertAlmostEqual(cost["decode_tok_s"], 50, delta=0.5)
        self.assertEqual(cost["answer_tokens"], 10)

    def test_cost_json_roundtrip(self):
        import json, os, tempfile
        cost = calibrate(FakeBackend(), pool(), ["q"], reps=1)["cost"]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cost.json")
            with open(path, "w") as f:
                json.dump(cost, f)
            self.assertIsInstance(load_cost(path), CostModel)

    def test_prefix_experiment_orders_cold_partial_full(self):
        c = pool()
        out = prefix_experiment(FakeBackend(), [c[:3], c[3:6]], ["q1", "q2"])
        m = out["mean"]
        self.assertGreater(m["cold_s"], m["part_hit_s"])
        self.assertGreater(m["part_hit_s"], m["full_hit_s"])
        self.assertGreater(m["full_cached"], m["part_cached"])

    def test_determinism_and_f1(self):
        self.assertTrue(determinism_check(FakeBackend(), pool()[:3], "q")["identical"])
        self.assertEqual(token_f1("a b c", "a b c"), 1.0)
        self.assertEqual(token_f1("a b", "c d"), 0.0)
        self.assertAlmostEqual(token_f1("a b c d", "a b x y"), 0.5)


class CaseTests(unittest.TestCase):
    def test_collect_and_compare(self):
        wl = build_workload(seed=5, n_events=700, update_ratio=0.15)
        cases = collect_cases(wl, n_each=10)
        self.assertTrue(cases["cacr"])
        self.assertTrue(all(not c["stale"] for c in cases["cacr"]))                # CACR hits are never stale
        self.assertTrue(all(c["stale"] for c in cases["chunk-level (stale)"]))
        for c in cases["cacr"]:  # cached evidence == fresh evidence, so a deterministic model gives the same answer
            self.assertEqual([x.digest for x in c["cached"]], [x.digest for x in c["fresh"]])
        res = compare_answers(FakeBackend(), cases)
        self.assertEqual(res["cacr"]["exact_match"], 1.0)
        self.assertLess(res["chunk-level (stale)"]["exact_match"], 1.0)


if __name__ == "__main__":
    unittest.main()

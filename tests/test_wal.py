import os
import tempfile
import unittest

from cacr.policies import Cacr, ChunkLevel
from cacr.wal import CacheNode, ChangeLog, WALStore
from cacr.wal_bench import run_lag, run_recovery
from cacr.workload import build_workload

DOCS = {
    "a": ("apple banana cherry", "apple apple fruit salad"),
    "b": ("banana smoothie recipe", "yogurt and honey"),
}
EDIT = ("put", "a", ("apple banana cherry", "apple pie only"))


def setup(policy, **kw):
    log = ChangeLog()
    store = WALStore(log, DOCS)
    return log, store, CacheNode(store, log, policy, k=2, **kw)


class LogTests(unittest.TestCase):
    def test_lsn_equals_version_and_noop_not_logged(self):
        log = ChangeLog()
        store = WALStore(log, DOCS)
        self.assertEqual((log.head, store.version), (2, 2))
        store.apply(("put", "a", DOCS["a"]))  # no-op
        self.assertEqual(log.head, 2)
        store.apply(EDIT)
        self.assertEqual((log.head, store.version), (3, 3))
        self.assertEqual(log.records[-1].chunk_ids, {"a#1"})

    def test_persist_and_recover(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "wal.jsonl")
            store = WALStore(ChangeLog(path), DOCS)
            store.apply(EDIT)
            store.apply(("del", "b"))
            loaded = ChangeLog(path)
            self.assertEqual([r.lsn for r in loaded.records], [1, 2, 3, 4])
            rec = WALStore.recover(loaded)
            self.assertEqual(rec.version, store.version)
            live = {c.chunk_id: c.digest for c in store.snapshot().chunks.values()}
            self.assertEqual({c.chunk_id: c.digest for c in rec.snapshot().chunks.values()}, live)

    def test_read_from_cursor(self):
        log, store, _ = setup(ChunkLevel())
        store.apply(EDIT)
        self.assertEqual([r.lsn for r in log.read_from(1)], [2, 3])
        self.assertEqual([r.lsn for r in log.read_from(3)], [])


class NodeTests(unittest.TestCase):
    def test_lag_window_serves_stale_then_poll_fixes(self):
        log, store, node = setup(ChunkLevel())
        node.query("apple")
        store.apply(EDIT)                      # logged, not yet applied by the node
        self.assertEqual(node.lag, 1)
        r = node.query("apple")
        self.assertTrue(r.hit and not r.fresh)  # stale during lag
        node.poll()
        self.assertEqual(node.lag, 0)
        self.assertFalse(node.query("apple").hit)

    def test_sync_reads_close_the_lag_window(self):
        log, store, node = setup(ChunkLevel(), sync_reads=True)
        node.query("apple")
        store.apply(EDIT)
        r = node.query("apple")
        self.assertFalse(r.hit)
        self.assertTrue(r.fresh)

    def test_cacr_is_fresh_despite_lag(self):
        log, store, node = setup(Cacr())
        node.query("apple")
        store.apply(EDIT)  # node never polled
        r = node.query("apple")
        self.assertTrue(r.fresh)
        self.assertEqual(r.answer, node.svc.fresh_answer("apple"))

    def test_hot_refresh_turns_next_read_into_hit(self):
        log, store, node = setup(Cacr(), refresh_hot=2)
        for _ in range(3):
            node.query("apple")  # 1 miss + 2 hits -> hot
        store.apply(EDIT)
        node.poll()
        self.assertEqual(node.refresh_calls, 1)
        r = node.query("apple")
        self.assertTrue(r.hit and r.fresh)
        self.assertEqual(node.refresh_used, 1)


class ExperimentTests(unittest.TestCase):
    def test_lag_experiment_invariants(self):
        wl = build_workload(seed=4, n_events=500, update_ratio=0.1)
        self.assertEqual(run_lag(wl, Cacr, 50)["stale"], 0)
        self.assertGreater(run_lag(wl, ChunkLevel, 50)["stale"], 0)

    def test_recovery_experiment_invariants(self):
        wl = build_workload(seed=4, n_events=800, update_ratio=0.1)
        r = run_recovery(wl, crash_at=400, downtime=100, window=250)
        self.assertEqual(r["warm + lazy check (cacr)"]["stale"], 0)
        self.assertLess(r["warm + lazy check (cacr)"]["llm"], r["cold restart"]["llm"])


if __name__ == "__main__":
    unittest.main()

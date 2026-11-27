import contextlib
import io
import unittest

from cacr import sweep
from cacr.workload import build_workload


class SweepSmoke(unittest.TestCase):
    def test_policy_table_runs_and_cacr_is_never_stale(self):
        sweep.ROWS.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            sweep._policy_table("T", "n_docs", [30, 60], lambda n: build_workload(seed=1, n_events=250, n_docs=n))
        self.assertEqual(len(sweep.ROWS), 2 * len(sweep.POLICIES))
        cacr = [r for r in sweep.ROWS if r["policy"] == "cacr"]
        self.assertTrue(cacr and all(r["stale_hits"] == 0 for r in cacr))


if __name__ == "__main__":
    unittest.main()

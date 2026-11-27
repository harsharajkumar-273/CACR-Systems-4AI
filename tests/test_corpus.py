import json
import os
import tempfile
import unittest

from cacr.bench import run
from cacr.corpus import ChunkAligner, build_real_workload, clean_wikitext, paragraphs
from cacr.policies import Cacr, ChunkLevel


class CleanTests(unittest.TestCase):
    def test_clean_wikitext(self):
        raw = "'''Oracle''' is a [[company|firm]]{{cite web|x=1}}<ref>cite</ref> in [[Austin]]. {{Infobox|a={{b}}}}"
        self.assertEqual(clean_wikitext(raw).strip(), "Oracle is a firm in Austin.")

    def test_paragraphs_drop_short_lines_and_markers(self):
        text = "== Heading ==\n* " + "x" * 70 + "\nshort\n" + "y" * 65
        self.assertEqual(paragraphs(text), ["x" * 70, "y" * 65])


class AlignerTests(unittest.TestCase):
    def test_insert_keeps_other_ids_and_edit_keeps_id(self):
        a = ChunkAligner()
        self.assertEqual(a.align("d", ["p1", "p2", "p3"]), [0, 1, 2])
        self.assertEqual(a.align("d", ["new", "p1", "p2", "p3"]), [3, 0, 1, 2])  # insertion at top
        self.assertEqual(a.align("d", ["new", "p1", "p2 edited", "p3"]), [3, 0, 1, 2])  # edit keeps identity
        self.assertEqual(a.align("d", ["new", "p1", "p3"]), [3, 0, 2])  # deletion


class RealWorkloadTests(unittest.TestCase):
    def test_end_to_end_on_tiny_fixture(self):
        base = ("Alpha systems are distributed databases built for consistency and scale. " * 2).strip()
        other = "Beta networks carry traffic between regional data centers across many links. " * 2
        revs = [
            {"revid": 1, "ts": "2026-01-01T00:00:00Z", "text": base + "\n\n" + other},
            {"revid": 2, "ts": "2026-01-02T00:00:00Z", "text": base + "\n\n" + other},  # no-op revision
            {"revid": 3, "ts": "2026-01-03T00:00:00Z", "text": base + " Now with caching.\n\n" + other},
            {"revid": 4, "ts": "2026-01-04T00:00:00Z", "text": "Gamma intro paragraph that is long enough to count as a chunk here.\n\n" + base + "\n\n" + other},
        ]
        data = {"Alpha systems": revs, "Beta networks": [dict(r, text=other + "\n\n" + base) for r in revs[:1]]}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.json")
            with open(path, "w") as f:
                json.dump(data, f)
            wl = build_real_workload(path, queries_per_update=3, warmup_queries=5)
        ups = [e for e in wl.events if e.kind == "update"]
        self.assertEqual(len(ups), 2)  # no-op revision dropped
        self.assertEqual(wl.events[0].kind, "query")
        self.assertEqual(run(wl, Cacr())["stale_hits"], 0)
        self.assertEqual(run(wl, ChunkLevel())["unnecessary_evictions"], 0)


if __name__ == "__main__":
    unittest.main()

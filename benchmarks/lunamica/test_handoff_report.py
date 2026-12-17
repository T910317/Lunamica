import json
from pathlib import Path
import unittest

from handoff_report import report, ratings, chains


ROOT = Path(__file__).resolve().parents[2] / "docs/research/ht27"


class TestHandoffReport(unittest.TestCase):
    def test_frozen_results(self):
        self.assertEqual(report(ROOT), json.loads((ROOT / "summary.json").read_text(encoding="utf-8")))

    def test_duplicated_or_incomplete_set(self):
        for metric, name in ((ratings, "ratings"), (chains, "trials")):
            data = json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))
            for bad in (data[1:], data + data[:1]):
                with self.assertRaises(ValueError):
                    metric(bad)

    def test_reject_broken_sequence(self):
        source = (ROOT / "trials.json").read_text(encoding="utf-8")
        for patch in (dict(requests=0), dict(checked=["recall"]), dict(lookup=False),
                      dict(calls=["stale"]), dict(hits=[]), dict(wall=0), dict(failed="update")):
            rows = json.loads(source)
            target = next(x for x in rows if x["lookup"] and x["failed"] is None)
            target.update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                chains(rows)

    def test_both_reviewers_and_mechanical_checks_count(self):
        rows = json.loads((ROOT / "ratings.json").read_text(encoding="utf-8"))
        for r in rows:
            r.update(votes=[0, 0], flags=[])
        first = next(r for r in rows if r["batch"] == "fresh" and r["variant"] == "n")
        for votes, flags in (([0, 4], []), ([3, 0], []), ([0, 0], ["required"])):
            first.update(votes=votes, flags=flags)
            self.assertEqual(ratings(rows)["fresh_n"]["passed"], 23)
        first["votes"] = [True, 0]
        with self.assertRaises(ValueError):
            ratings(rows)

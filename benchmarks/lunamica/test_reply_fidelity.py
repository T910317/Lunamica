import json
from pathlib import Path
import unittest

from reply_fidelity import ARMS, GROUPS, score


def sample():
    return [dict(group=g, case=i, arm=a, masks=[0, 0], issues=[], finish="stop",
                 wall=1.0, generated=20, hit=0, reasoning=a in "dg")
            for g, ids in GROUPS.items() for i in ids for a in ARMS]


class PairedFidelity(unittest.TestCase):
    def test_mechanical_and_semantic_failures_stay_in_denominator(self):
        rows = sample()
        rows[0]["masks"] = [0, 3]
        rows[1]["issues"] = ["script"]
        rows[2]["finish"] = "length"
        rows[3]["masks"] = [4, 8]
        rows[5]["masks"] = [1, 1]
        report = score(rows[::-1])["limits"]
        a = report["a"]
        self.assertEqual((a["n"], a["passed"], a["mechanical_pass"]), (12, 11, 12))
        self.assertEqual((a["fact_flag"], a["added_or_wrong"], a["omitted"]), (1, 1, 1))
        self.assertEqual((a["split_verdict"], report["g"]["split_verdict"]), (1, 0))
        self.assertEqual(report["b"]["losses_vs_a"], 1)
        self.assertEqual(report["b"]["gains_vs_a"], 0)
        self.assertEqual(report["d"]["passed"], 11)
        self.assertEqual((report["g"]["language"], report["g"]["form"]), (1, 1))

    def test_missing_answers_never_count_as_passes(self):
        for patch in (dict(generated=0), dict(finish="error", issues=["empty"], generated=0),
                      dict(issues=["empty"]), dict(issues=["incomplete"])):
            with self.subTest(patch=patch):
                rows = sample()
                rows[0].update(patch)
                r = score(rows)["limits"]["a"]
                self.assertEqual((r["n"], r["reviewer_pass"], r["mechanical_pass"], r["passed"]),
                                 (12, 11, 11, 11))

    def test_malformed_or_unpaired_records(self):
        for patch in (dict(case=True), dict(arm="b"), dict(masks=[0, True]), dict(masks=[1]),
                      dict(masks=[16, 0]), dict(issues=["oops"]), dict(issues=["empty", "empty"]),
                      dict(wall=float("nan")), dict(hit=-1), dict(generated=True), dict(group="work")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                rows = sample()
                rows[0].update(patch)
                score(rows)
        with self.assertRaises(ValueError):
            score(sample()[:-1])

    def test_report_matches_frozen_records(self):
        root = Path(__file__).resolve().parents[2] / "docs/research/ht26"
        self.assertEqual(score(json.loads((root / "ratings.json").read_text(encoding="utf-8"))),
                         json.loads((root / "summary.json").read_text(encoding="utf-8")))

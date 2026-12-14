"""Counterexamples to misleading burst scores."""
from pathlib import Path
import unittest
from bursts import TAGS, digest, read, score, workload


class Bursts(unittest.TestCase):
    def test_recorded_payloads(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht15/bursts.json"
        runs = read(path.read_text(encoding="utf-8"))
        self.assertEqual(set(runs), {f"{arm}{i}" for arm in "abcd" for i in range(1, 4)})
        for run, groups in runs.items():
            self.assertEqual(set(groups), set(TAGS))
            for tag, rows in groups.items():
                with self.subTest(run=run, tag=tag):
                    s = score(int(run[1]) - 1, tag, rows)
                    self.assertTrue(s["host_ok"])
                    self.assertEqual(s["guests"], 8 if tag == "mixed8" else 16)
                    if tag == "small16":
                        self.assertEqual(s["early"], dict(a=8, b=12, c=16, d=16)[run[0]])

    def setUp(self):
        self.rows = {}
        for key, body, answer in workload(0, "mixed16"):
            self.rows[key] = dict(hash=digest(body), answer=answer, valid=True,
                                  hit=0, arrival=0 if key == "host" else 0.1, wall=2 if key == "host" else 1)

    def test_exact(self):
        summary = score(0, "mixed16", self.rows)
        self.assertEqual((summary["guests"], summary["early"], summary["max"]), (16, 16, 1))
        self.assertTrue(summary["host_ok"])
        self.assertEqual(self.rows["g02"]["answer"], ["search_books", {
            "keyword": "攝影", "limit": 8, "available_only": True}])
        self.assertEqual(self.rows["g03"]["answer"], "341801")

    def test_failed_and_late_in_denominator(self):
        self.rows["g03"]["valid"] = False
        self.rows["g02"]["answer"][1]["available_only"] = 1
        self.rows["g01"]["wall"] = 15
        s = score(0, "mixed16", self.rows)
        self.assertEqual((s["guests"], s["early"], s["max"], s["p95"]), (14, 13, 15, 15))
        self.rows["host"]["hit"] = 1
        self.assertFalse(score(0, "mixed16", self.rows)["host_ok"])

    def test_unpaired_or_impossible(self):
        for field, value in [("wall", float("nan")), ("wall", 0), ("hash", "x"), ("arrival", -1), ("arrival", 3)]:
            old = self.rows["g01"][field]
            self.rows["g01"][field] = value
            with self.assertRaises(ValueError):
                score(0, "mixed16", self.rows)
            self.rows["g01"][field] = old
        with self.assertRaises(ValueError):
            score(1, "mixed16", self.rows)
        self.rows.pop("g12")
        with self.assertRaises(ValueError):
            score(0, "mixed16", self.rows)
        with self.assertRaises(ValueError):
            read('{"g12":{}, "g12":{}}')

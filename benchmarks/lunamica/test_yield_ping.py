"""Check HT17 replay integrity, including adverse outcomes."""
from pathlib import Path
import unittest

from bursts import read
from yield_ping import measure


class YieldPing(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht17/probes.json"
        self.data = read(path.read_text(encoding="utf-8"))

    def test_observed(self):
        groups = measure(self.data)
        self.assertEqual(sum(row["cases"] for row in groups.values()), 12)
        self.assertEqual(sum(row["guests"] for row in groups.values()), 96)
        self.assertEqual(sum(row["tools"] for row in groups.values()), 72)
        self.assertEqual(sum(row["fresh_answers"] for row in groups.values()), 12)
        self.assertEqual(groups["a", True]["extra"], 2048)
        for k in [("a", False), ("b", False), ("b", True)]:
            self.assertEqual(groups[k]["extra"], 0)

    def test_no_credit_for_old_or_bad_answer(self):
        self.data["b1"]["z4"]["replay"] = "996978,000000,835572"
        self.assertEqual(measure(self.data)["b", True]["fresh_answers"], 3)

    def test_impossible_samples(self):
        for item in [{"next_delay": -0.1}, {"recover": 0}, {"stop": 2048}, {"hit": 99999}, {"hit": True},
                     {"guests": 7}, {"tools": 7}, {"retry": float("nan")}]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                measure({**self.data, "a1": {**self.data["a1"], "z3": {**self.data["a1"]["z3"], **item}}})
        self.data["a2"].pop("z4")
        with self.assertRaises(ValueError):
            measure(self.data)

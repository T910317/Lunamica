"""Boundary cases for the HT18 offline audit."""
import copy
from pathlib import Path
import unittest

from bursts import read
from mixed_spare import evaluate, paired


class MixedSpare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht18/matrix.json"
        cls.data = read(path.read_text(encoding="utf-8"))

    def test_all_cases(self):
        pairs = paired(self.data)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(sum(m["ok"] for p in pairs.values() for m in p), 204)
        self.assertTrue(all(a["invites"] == 0 for a, b in pairs.values()))
        self.assertTrue(any(b["invites"] > 0 for a, b in pairs.values()))

    def test_pooled_tail(self):
        from mixed_spare import pooled
        for group in ("a", "b"):
            metrics = pooled(self.data, group)
            self.assertEqual(metrics["n"], 96)
            self.assertEqual(metrics["early"], 48 if group == "a" else 50)
            self.assertAlmostEqual(metrics["mean"], 8.37 if group == "a" else 8.01, places=2)
            self.assertAlmostEqual(metrics["p95"], 14.95 if group == "a" else 14.81, places=2)

    def test_replay_checks_answer(self):
        batch = copy.deepcopy(self.data["ac1"])
        batch["rows"]["g01"]["answer"][1]["city"] = "elsewhere"
        self.assertEqual(evaluate("ac1", batch)["ok"], 16)

    def test_refuse_bad_clocks_or_spare_trace(self):
        for overrides in ({"pause_us": -1}, {"spare": [[8, 1199999]]}, {"spare": [[7, 1260000]]},
                          {"turns": [[16, 5], [11, 5]]}, {"park": 3}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                evaluate("bw1", {**self.data["bw1"], **overrides})
        for k, v in (("hash", "-"), ("headers", float("inf")), ("arrival", 2), ("hit", True)):
            run = copy.deepcopy(self.data["ac1"])
            run["rows"]["g01"][k] = v
            with self.subTest(field=k), self.assertRaises(ValueError):
                evaluate("ac1", run)
        with self.assertRaises(ValueError):
            paired({k: v for k, v in self.data.items() if k != "bc1"})

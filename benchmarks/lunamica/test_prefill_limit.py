"""A fast completion cannot make a missing guest or a wrong answer disappear."""
import copy
import json
from pathlib import Path
import unittest

from prefill_limit import read_pair, score, workload


class PrefillLimit(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).resolve().parents[2] / "docs/research/ht06/limit.json"
        self.pair = read_pair(fixture.read_text())

    def test_observed(self):
        self.assertEqual(len(list(workload())), 13)
        for rows in self.pair.values():
            r = score(rows)
            self.assertEqual(r["correct"], 13)
            self.assertTrue(r["cold"])
            self.assertEqual(r["early"], 8)
            self.assertGreater(r["last_wait"], r["first_eight_max"])

    def test_progress_window_trace(self):
        fixture = Path(__file__).resolve().parents[2] / "docs/research/ht07/limit.json"
        pair = read_pair(fixture.read_text())
        for label, expected in (("control", 8), ("fast", 9)):
            result = score(pair[label])
            self.assertEqual(result["correct"], 13)
            self.assertTrue(result["cold"])
            self.assertEqual(result["early"], expected)
        self.assertEqual(pair["control"]["early8"]["reply"], pair["fast"]["early8"]["reply"])
        self.assertLess(score(pair["fast"])["last_wait"], score(pair["control"])["last_wait"])

    def test_wrong_answers_count(self):
        rows = self.pair["control"]
        rows["edge"]["reply"] += " "
        rows["early0"]["done"] = 2
        rows["early4"]["args"] = rows["early4"]["args"].replace("false", "0")
        rows["early7"]["hit"] = 1
        rows["over"]["status"] = 200
        rows["after"]["id_present"] = False
        r = score(rows)
        self.assertEqual(r["correct"], 8)
        self.assertFalse(r["cold"])
        self.assertIsNone(r["input_per_second"])

    def test_reject_mismatched_work_or_timing(self):
        for key, field, value in (
            ("edge", "n", 196000), ("edge", "first", float("nan")),
            ("edge", "arrival", 1.0), ("early8", "arrival", 138),
            ("early4", "bodyhash", "different"), ("early8", "wall", -1),
            ("over", "arrival", 20), ("after", "arrival", 2),
        ):
            rows = copy.deepcopy(self.pair["fast"])
            rows[key][field] = value
            with self.assertRaises(ValueError):
                score(rows)
        del self.pair["fast"]["early8"]
        with self.assertRaises(ValueError):
            score(self.pair["fast"])
        with self.assertRaises(ValueError):
            read_pair('{"fast": {}, "control": {}, "fast": {}}')
        with self.assertRaises(ValueError):
            read_pair(json.dumps({"control": {}}))

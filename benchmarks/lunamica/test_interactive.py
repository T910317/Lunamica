"""Offline replay of all four recorded batches. Keep failed answers visible."""
import copy
import json
from pathlib import Path
import unittest

from interactive import read_runs, score


class Interactive(unittest.TestCase):
    def setUp(self):
        self.data = read_runs((Path(__file__).resolve().parents[2] /
                               "docs/research/ht05/burst.json").read_text())

    def test_measured(self):
        expected = {"off0": (4, 28.0258), "off1": (4, 27.9581),
                    "on0": (8, 6.8724), "on1": (8, 6.8767)}
        for label, batch in self.data.items():
            r = score(batch)
            self.assertEqual((r["correct"], r["cold"]), (10, True))
            self.assertEqual((r["completed_early"], r["worst_guest_s"]), expected[label])

    def test_failures_are_counted(self):
        rows = self.data["on0"]
        rows["copy6"]["reply"] += " "
        rows["num7"]["done"] = 2
        rows["num0"]["status"] = 500
        rows["copy1"]["hit"] = 3
        self.assertEqual(score(rows)["correct"], 7)
        self.assertFalse(score(rows)["cold"])
        rows["tool"]["args"] = rows["tool"]["args"].replace("false", "0")
        self.assertEqual(score(rows)["correct"], 6)

    def test_invalid_traces(self):
        for key, val in (("bodyhash", "other"), ("arrival", -1), ("arrival", 0.95),
                         ("wall", float("inf")), ("first", -0.1), ("first", 999)):
            batch = copy.deepcopy(self.data["off0"])
            batch["num7"][key] = val
            with self.assertRaises(ValueError):
                score(batch)
        with self.assertRaises(ValueError):
            read_runs('{"on0": {}, "on0": {}}')
        del self.data["on0"]["short61"]
        with self.assertRaises(ValueError):
            score(self.data["on0"])
        with self.assertRaises(ValueError):
            read_runs(json.dumps({"on0": self.data["on0"]}))

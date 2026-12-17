"""Reject mismatched inputs and keep failed requests in the denominator."""
import json
from pathlib import Path
import unittest
from staggered import summarize


class Staggered(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).resolve().parents[2] / "docs/research/ht03/late.json"
        self.data = json.loads(fixture.read_text())["eight"]

    def test_sample(self):
        r = summarize(self.data)
        self.assertEqual((r["exact"], r["on_time"], r["worst"]), (8, 8, 3.7656))
        self.assertTrue(r["long_ok"])

    def test_failed_output(self):
        self.data["s0"]["done"] = 0
        self.data["s1"]["reply"] += "多寫一句"
        self.data["s2"]["finish"] = "length"
        self.data["s3"]["wall"] = 31
        self.data["s4"]["status"] = 503
        self.data["s5"]["alias_ok"] = False
        result = summarize(self.data)
        self.assertEqual((result["exact"], result["on_time"], result["worst"]), (3, 2, 31))

    def test_changed_workload(self):
        for key, value in (("bodyhash", "different"), ("arrival", 0), ("wall", float("nan"))):
            with self.subTest(key=key):
                old = self.data["s7"][key]
                self.data["s7"][key] = value
                with self.assertRaises(ValueError):
                    summarize(self.data)
                self.data["s7"][key] = old
        del self.data["s4"]
        with self.assertRaises(ValueError):
            summarize(self.data)

    def test_cold_and_correct(self):
        self.data["long"]["hit"] = 1
        self.assertFalse(summarize(self.data)["long_ok"])

    def test_noise_and_cache(self):
        self.data["s0"]["reply"] += " "
        self.data["s1"]["hit"] = 1
        self.data["s2"]["n"] = 43
        r = summarize(self.data)
        self.assertEqual((r["exact"], r["all_short_cold"]), (7, False))

    def test_overlap(self):
        self.data["long"]["wall"] = 52
        self.assertFalse(summarize(self.data)["all_arrived_during_long"])
        self.assertEqual(summarize(self.data)["finished_before_long"], 7)

    def test_malformed_comparison(self):
        from staggered import read_pair
        for raw in ('{"three":{},"eight":{},"three":{}}', '{"one":{},"two":{}}'):
            with self.assertRaises(ValueError):
                read_pair(raw)


if __name__ == "__main__":
    unittest.main()

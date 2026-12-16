"""Regression checks for paired local measurements. No inference or network."""
import copy
import unittest

import ht33_report as ht


def run(arm, trial, ttft, rate):
    return {"arm": arm, "trial": trial, "commit": "1" * 40, "binary": "f" * 64,
            "flags": [] if arm == "A" else list(ht.FLAGS), "profile": "e" * 64, "model": "2" * 64, "adapter": ht.MLFIX,
            "kv": 16, "scale": 1, "context": 196608, "request": "3" * 64, "result": "4" * 64,
            "short_n": 9100, "short_first": 6.0, "short_hit": 0, "n": 38000, "first": ttft, "hit": 0,
            "again_hit": 37999, "again_first": 0.018, "branch_hit": 37965, "branch_first": 0.115,
            "server_decode": [rate, rate], "decode": [rate, rate], "decode_tokens": [192, 192], "failed": ["code0"],
            "cases": 30, "tools": 12, "tool_pass": 12}


class HT33Report(unittest.TestCase):
    def setUp(self):
        self.samples = [run("A",1,25,65),run("B",1,20,78),
                        run("B",2,20,78),run("A",2,25,65)]

    def test_pairs(self):
        report = ht.compare(self.samples)
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(report["changed_pairs"], [])
        self.assertEqual(report["shared_failures"], ["code0"])
        self.assertAlmostEqual(report["relative"]["read_speed_pct"], 25)
        self.assertAlmostEqual(report["relative"]["ttft_saved_pct"], 20)
        self.assertAlmostEqual(report["relative"]["decode_speed_pct"], 20)
        self.assertEqual(report["A"]["tools"], [24,24])
        self.assertEqual(report["B"]["score"], [54,56])

    def test_invalid_mates_are_not_silently_dropped(self):
        for subset in [[], self.samples[1:], self.samples+self.samples]:
            with self.assertRaises(ValueError):
                ht.compare(subset)
        for key, value in [("hit",1),("short_hit",1),("again_hit",99),("branch_hit",0),("request","0"*64),
                           ("scale",0.5),("adapter","0"*64),("kv",8),("context",8192),("model","0"*64),
                           ("commit","a"*40), ("binary","f"*63+"b"), ("profile","b"*64),
                           ("flags",list(ht.FLAGS)[:-1]), ("scale",True), ("failed",["fake"]),
                           ("failed",["fixed0"]), ("failed",["code0","code0"]),
                           ("server_decode",[4,float("inf")]),("n",37000),("first",float("nan")),("short_first",0),
                           ("decode",[80,0]),("decode_tokens",[191,192]),("arm","A"),("tool_pass",13)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.samples)
                rows[1][key] = value
                ht.compare(rows)

    def test_regressions_remain_visible(self):
        self.samples[1].update(result="0"*64, failed=["code0","tool4auto"], tool_pass=11)
        report = ht.compare(self.samples)
        self.assertEqual(report["changed_pairs"], [1])
        self.assertEqual(report["new_failures"], {"1":["tool4auto"]})
        self.assertEqual(report["B"]["tools"], [23,24])

    def test_evidence(self):
        doc = ht.read_summary()
        self.assertEqual(doc["summary"], ht.compare(doc["runs"]))

"""Control what can change within each paired mixed-queue comparison."""
from pathlib import Path
import unittest

from bursts import digest, read
from mixed_queue import cases, evaluate, paired


class MixedQueue(unittest.TestCase):
    def test_recorded(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht16/matrix.json"
        data = read(path.read_text(encoding="utf-8"))
        pairs = paired(data)
        self.assertEqual(len(pairs), 8)
        for key, (a, b) in pairs.items():
            with self.subTest(key=key):
                self.assertEqual((a["ok"], b["ok"]), (9, 9))
                self.assertEqual((a["early"], b["early"]), (7 if key == "sc1" else 8, 8))
                self.assertEqual((a["rounds"], b["rounds"]), (2 if key == "sw1" else 3, 2))
                self.assertEqual(a["invites"], 0)
        self.assertEqual(sum(b["invites"] for a, b in pairs.values()), 10)

    def setUp(self):
        self.batch = dict(turns=[4, 3, 1], invites=0, rows={})
        for j, (name, body, answer) in enumerate(cases("aic1")):
            self.batch["rows"][name] = dict(hash=digest(body), answer=answer, valid=True,
                                            arrival=.04 * j, wall=12 if not j else j,
                                            hit=0, headers=.5 * j)

    def test_fresh_host_and_order(self):
        m = evaluate("aic1", self.batch)
        self.assertEqual((m["ok"], m["early"], m["worst"], m["rounds"]), (9, 8, 8, 3))
        self.assertEqual(m["order"], "37012456")
        self.assertEqual(list(cases("aic1")), list(cases("bic1")))
        self.assertEqual(list(cases("aic1")), list(cases("aiw1")))
        with self.assertRaises(ValueError):
            evaluate("asc1", self.batch)
        with self.assertRaises(ValueError):
            evaluate("aic2", self.batch)

    def test_late_and_failed(self):
        self.batch["rows"]["g07"]["valid"] = False
        self.batch["rows"]["g02"]["answer"][1]["available_only"] = 1
        self.batch["rows"]["g01"]["wall"] = 20
        m = evaluate("aic1", self.batch)
        self.assertEqual((m["ok"], m["early"], m["worst"]), (7, 5, 20))

    def test_invalid_or_unmatched(self):
        for key, value in [("turns", [4, 3]), ("turns", [8]), ("invites", 1)]:
            with self.assertRaises(ValueError):
                evaluate("aic1", {**self.batch, key: value})
        with self.assertRaises(ValueError):
            paired({"aic1": self.batch})
        self.batch["rows"]["g01"]["headers"] = 1e4
        with self.assertRaises(ValueError):
            evaluate("aic1", self.batch)

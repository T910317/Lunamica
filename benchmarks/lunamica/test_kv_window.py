import unittest
from pathlib import Path

from bursts import read
from kv_window import compare


class Window(unittest.TestCase):
    def runs(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht21/window-pair.json"
        return read(path.read_text(encoding="utf-8"))

    def test_verify_both(self):
        data = self.runs()
        results = compare(data)
        self.assertEqual(results["baseline"]["correct"], 17)
        self.assertEqual(results["range"]["correct"], 17)
        data["range"]["rows"]["g07"]["answer"] = None
        self.assertEqual(compare(data)["range"]["correct"], 16)
        del data["baseline"]
        with self.assertRaises(ValueError):
            compare(data)

    def test_incomplete_or_inconsistent(self):
        for key in ("extend", "window", "resumes", "clocks", "rows"):
            data = self.runs()
            data["range"][key].clear()
            with self.assertRaises(ValueError):
                compare(data)
        data = self.runs()
        data["range"]["extend"][0][0] += 1
        with self.assertRaises(ValueError):
            compare(data)
        data = self.runs()
        data["baseline"]["rows"]["g01"]["hash"] = "bad"
        with self.assertRaises(ValueError):
            compare(data)

from copy import deepcopy
from pathlib import Path
import unittest

from bursts import read
from early_credit import measure


class EarlyCredit(unittest.TestCase):
    def trial(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht20/credit.json"
        return read(path.read_text(encoding="utf-8"))

    def test_counts(self):
        data = self.trial()
        self.assertEqual(set(data), {"a0", "b0", "b00", "a00", "final"})
        for label, record in data.items():
            result = measure(label, record)
            self.assertEqual(result["correct"], 17)
            self.assertEqual(result["timed"], int(label == "final"))
            if label.startswith("a"):
                self.assertEqual(result["borrowed"], 0)
            wrong = deepcopy(record)
            wrong["rows"]["g13"]["answer"] = None
            self.assertEqual(measure(label, wrong)["correct"], 16)

    def test_earned(self):
        data = self.trial()["b0"]
        self.assertGreater(measure("b0", data)["borrowed"], 0)
        with self.assertRaises(ValueError):
            measure("a0", data)
        for key, value in [(1, 8), (2, 1750000), (5, 0)]:
            row = deepcopy(data)
            first = next(q for q in row["checkpoints"] if q["invites"])
            first["invites"][0][key] = value
            with self.assertRaises(ValueError):
                measure("b0", row)

    def test_fail_closed(self):
        data = self.trial()["b0"]
        for key, value in [("attempts", 8), ("resumed", 8), ("spent", -1), ("waiting", 0)]:
            row = deepcopy(data)
            row["checkpoints"][2][key] = value
            with self.assertRaises(ValueError):
                measure("b0", row)

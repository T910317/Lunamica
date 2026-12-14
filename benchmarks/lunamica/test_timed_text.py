from pathlib import Path
import unittest

from bursts import read
from timed_text import measure


class TimedText(unittest.TestCase):
    def trial(self):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht19/priority.json"
        return read(path.read_text(encoding="utf-8"))

    def test_compare(self):
        data = self.trial()
        self.assertEqual(set(data), {"a9", "b9", "b12", "b0", "b09", "a09"})
        for arm, record in data.items():
            result = measure(arm, record)
            self.assertEqual(result["timed"], {"a9": 0, "b9": 1, "b12": 4, "b0": 0, "a09": 0, "b09": 1}[arm])
            self.assertEqual(result["correct"], 17)
            record["rows"]["g00"]["answer"] = None
            self.assertEqual(measure(arm, record)["correct"], 16)

    def test_park_is_not_completion(self):
        record = self.trial()["b0"]
        self.assertEqual(measure("b0", record)["early"], 14)
        record["resumed"] = []
        with self.assertRaises(ValueError):
            measure("b0", record)

    def test_shape_and_replay(self):
        for key, value in [("start", 1.1), ("wall", float("inf")), ("hit", -1), ("hash", "")]:
            row = self.trial()["b9"]
            row["rows"]["g02"][key] = value
            with self.assertRaises(ValueError):
                measure("b9", row)
        for key, value in [("served", 10), ("waiting", 7), ("resumed", 100), ("pause_ms", -3),
                           ("attempts", 1), ("spent", 0)]:
            row = self.trial()["b9"]
            row["checkpoints"][0][key] = value
            with self.assertRaises(ValueError):
                measure("b9", row)

    def test_loan_type_and_limit(self):
        for index, value in [(0, "long-queue"), (1, 3), (2, 2000001), (3, 513), (4, 65), (5, 1)]:
            row = self.trial()["b9"]
            target = next(i for t in row["checkpoints"] for i in t["invites"] if i[0] == "timed-text")
            target[index] = value
            with self.assertRaises(ValueError):
                measure("b9", row)

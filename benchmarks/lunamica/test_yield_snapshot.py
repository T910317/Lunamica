from copy import deepcopy
from pathlib import Path
import unittest

from bursts import read
from yield_snapshot import measure, audit


class YieldSnapshot(unittest.TestCase):
    def runs(self, name):
        path = Path(__file__).resolve().parents[2] / "docs/research/ht21" / (name + ".json")
        return read(path.read_text(encoding="utf-8"))

    def test_all_runs(self):
        for name in ("snapshots", "last"):
            data = self.runs(name)
            for label, stats in audit(name, data).items():
                self.assertEqual(stats["correct"], 17)
                altered = deepcopy(data[label])
                altered["rows"]["g05"]["answer"] = None
                self.assertEqual(measure(label, altered)["correct"], 16)
            data.pop(next(iter(data)))
            with self.assertRaises(ValueError):
                audit(name, data)

    def test_final_turn_only(self):
        record = self.runs("last")["b000"]
        self.assertEqual(measure("b000", record)["short_loans"], 1)
        with self.assertRaises(ValueError):
            measure("a000", record)
        for index, us in ((-1, 999999), (-2, 1150000)):
            wrong = deepcopy(record)
            wrong["checkpoints"][-1]["invites"][index][2] = us
            with self.assertRaises(ValueError):
                measure("b000", wrong)
        wrong = deepcopy(record)
        wrong["checkpoints"][-1]["invites"][-1][1] = 2
        with self.assertRaises(ValueError):
            measure("b000", wrong)

    def test_ownership(self):
        data = self.runs("snapshots")
        self.assertEqual(measure("a0", data["a0"])["evictions"], 4)
        self.assertEqual(measure("b0", data["b0"])["evictions"], 0)
        for op, key, value in (("save", 1, 6), ("tag", 2, 0), ("drop", 1, 42),
                               ("drop", 2, 0), ("resume", 1, 4096)):
            record = deepcopy(data["b0"])
            next(e for e in record["events"] if e[0] == op)[key] = value
            with self.assertRaises(ValueError):
                measure("b0", record)
        with self.assertRaises(ValueError):
            measure("a0", data["b0"])
        with self.assertRaises(ValueError):
            measure("b0", data["a0"])

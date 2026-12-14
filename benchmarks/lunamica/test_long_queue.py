import copy
from pathlib import Path
import unittest

from bursts import digest, read
from long_queue import attachment, measure


class LongQueue(unittest.TestCase):
    def test_host_fixture(self):
        self.assertEqual(digest(attachment()),
                         "79ee6b9acb2268f09e13ec55cf24a3c1fef4b32cf2a2af1b292ae98377f87d1a")

    def trial(self):
        return read((Path(__file__).resolve().parents[2] / "docs/research/ht18/long.json")
                    .read_text(encoding="utf-8"))

    def test_exact_inputs_and_replies(self):
        data = self.trial()
        self.assertEqual(set(data), {"qa", "qb"})
        for name, record in data.items():
            self.assertEqual(measure(name, record)["ok"], 17)
            corrupt = copy.deepcopy(record)
            corrupt["rows"]["main"]["answer"][1]["limit"] = 3
            self.assertEqual(measure(name, corrupt)["ok"], 16)
            corrupt["rows"]["g01"]["answer"][1]["city"] = "elsewhere"
            self.assertEqual(measure(name, corrupt)["ok"], 15)

    def test_reject_inconsistent_record(self):
        for group, key, field, new in [
            ("rows", "main", "hit", 1), ("rows", "g04", "start", 5),
            ("rows", "g02", "hash", "bad"), ("rows", "g01", "headers", True),
            ("checkpoints", 0, "pos", -1), ("checkpoints", 1, "spent", 0),
            ("checkpoints", 1, "resumed", 34), ("checkpoints", 1, "waiting", 16),
            ("checkpoints", 0, "bonus", [[8, 2000000]]),
        ]:
            sample = self.trial()["qb"]
            sample[group][key][field] = new
            with self.subTest(field=field), self.assertRaises(ValueError):
                measure("qb", sample)

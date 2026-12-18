import copy
import json
import unittest

from ht33_edits import DATA, check_pair, summarize


class EditEvidence(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((DATA / "edits.json").read_text(encoding="utf-8"))

    def test_cold_controls_and_one_token_probe_are_retained(self):
        rows = summarize(self.doc)
        self.assertEqual(len(rows), 12)
        self.assertEqual(rows[1]["cached"], 0)
        self.assertEqual(rows[2]["generated"], 1)
        self.assertEqual(rows[-1]["generated"], 20)

    def test_reject_guest_count_mismatch(self):
        self.doc["pairs"][-1]["short_between"] = 1
        with self.assertRaisesRegex(ValueError, "guest count"):
            summarize(self.doc)

    def test_reject_missing_control(self):
        del self.doc["pairs"][1]
        with self.assertRaises(ValueError):
            summarize(self.doc)

    def test_reject_provenance_and_boundary_changes(self):
        for field, value in (("context", 192000), ("kv_bits", 4), ("scale", True), ("adapter", "x")):
            changed = dict(self.doc)
            changed[field] = value
            with self.assertRaises(ValueError):
                summarize(changed)
        for i, field, value in ((0, "hit", 123), (0, "saved_at", []), (0, "early_hit", 1),
                                (0, "first_s", 0), (0, "first_s", float("nan")),
                                (2, "tokens", 20), (2, "n", 196608), (3, "result_sha256", "f" * 64),
                                (3, "request_sha256", "e" * 64), (4, "last_tool_ok", False)):
            with self.subTest(index=i, field=field), self.assertRaises(ValueError):
                case = copy.deepcopy(self.doc["pairs"][i])
                case["on"][field] = value
                check_pair(case)

import copy
import unittest

import ht33_validation as ht


class ValidateHT33(unittest.TestCase):
    def setUp(self):
        self.doc, self.q, self.arms, self.build = ht.inputs()

    def run_validation(self):
        return ht.verify(self.doc, self.q, self.arms, self.build)

    def test_real_synthetic_records(self):
        scores = self.run_validation()
        self.assertEqual([scores[key][2] for key in ("TW", "PY", "TK")], [8, 8, 8])

    def test_tampering_and_changed_denominator(self):
        self.arms[0]["PY03"][2] += "x"
        with self.assertRaisesRegex(ValueError, "holdout content"):
            self.run_validation()
        self.doc["hold"]["cases"] += 1
        with self.assertRaisesRegex(ValueError, "denominator"):
            self.run_validation()

    def test_tool_arguments_and_reply_are_separately_checked(self):
        q = next(item for item in self.q if item["id"] == "TK01")
        fn = q["expected"]
        # A fixture must be accepted, then changing just the JSON type must be caught.
        r = copy.deepcopy(self.arms[0])
        r["TK01"] = [200, None, "", "tool_calls", 1, 300, 90, True,
                     [[fn["name"], dict(fn["arguments"])]]]
        r["TK01reply"] = [200, None, q["code"], "stop", 1, 300, 6, True, []]
        self.assertTrue(ht.grade(self.q, r)["TK01reply"])
        r["TK01reply"][2] = str(int(q["code"]))
        self.assertTrue(ht.grade(self.q, r)["TK01"])
        self.assertFalse(ht.grade(self.q, r)["TK01reply"])
        r["TK01reply"][2] = q["code"]
        r["TK01"][-1][0][1]["power"] = 1
        self.assertFalse(ht.grade(self.q, r)["TK01"])
        self.assertFalse(ht.grade(self.q, r)["TK01reply"])

    def test_missing_return_keeps_its_slot(self):
        self.assertEqual(self.doc["hold"]["unissued"], ["TK03reply"])
        grade = ht.grade(self.q, self.arms[0])
        self.assertEqual(len(grade), 24)
        self.assertFalse(grade["TK03"])
        self.assertFalse(grade["TK03reply"])
        del self.arms[0]["TK01reply"]
        with self.assertRaisesRegex(ValueError, "valid call has no return"):
            ht.grade(self.q, self.arms[0])

    def test_lost_abort_checkpoint(self):
        self.doc["cancel"]["fast"]["later_hit"]["fresh"] -= 32
        with self.assertRaisesRegex(ValueError, "replay after cancellation"):
            self.run_validation()

    def test_reject_changed_last_request(self):
        self.doc["mixnew"]["wave_b"][-1]["timeline"][1]["end_s"] = 9000
        with self.assertRaisesRegex(ValueError, "guest max"):
            self.run_validation()

    def test_missing_measurement_and_incomplete_stream(self):
        self.doc["mixnew"]["wave_a"].pop()
        with self.assertRaisesRegex(ValueError, "waves"):
            self.run_validation()
        self.arms[1]["TW01"][4] = 0
        with self.assertRaisesRegex(ValueError, "stream"):
            ht.grade(self.q, self.arms[1])

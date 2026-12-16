import copy
import unittest

import ht33_study as study


class StudyTests(unittest.TestCase):
    def test_diagnostics(self):
        data = study.load("diagnostics")
        study.verify_diagnostics(data)
        for mutate in (lambda x: x["arms"][0]["records"].pop(),
                       lambda x: x.update(cap=111),
                       lambda x: x["arms"][1]["records"][0].update(saw_reasoning=False),
                       lambda x: x["arms"][0].update(tw=0)):
            changed = copy.deepcopy(data)
            mutate(changed["cases"][-1])
            with self.assertRaises(ValueError):
                study.verify_diagnostics(changed)

    def test_profiles(self):
        report = study.verify(study.load("study"))
        self.assertEqual([report[p]["passed"] for p in study.PROFILES], [9, 17, 25, 29])
        self.assertEqual([report[p]["cases"] for p in study.PROFILES], [24, 24, 32, 32])
        self.assertEqual([report[p]["calls"] for p in study.PROFILES], [3, 1, 5, 7])

    def test_fields_and_replay(self):
        plain = study.questions("plain")
        clear = study.questions("clear")
        self.assertEqual(plain[:16], clear[:16])
        for row in plain[16:]:
            for spec in row["tools"]:
                spec["function"]["parameters"]["properties"]["site"]["description"] = study.NOTE
        self.assertEqual(plain, clear)
        primary = study.request(clear[0], "clear")
        self.assertNotIn("answer", primary)
        self.assertTrue(primary["chat_template_kwargs"]["enable_thinking"])
        for case in clear[16:]:
            inquiry = study.request(case, "clear")
            self.assertEqual(inquiry["reasoning_effort"], "none")
            self.assertNotIn("expected", inquiry)
            self.assertNotIn("code", inquiry)
            self.assertNotIn("answer", inquiry)
            ret = study.request(case, "clear", reply=True)
            self.assertEqual(ret["tool_choice"], "none")
            turns = ret["messages"]
            self.assertEqual(turns[-2]["tool_call_id"], turns[-3]["tool_calls"][0]["id"])
        with self.assertRaises(ValueError):
            study.request(clear[0], "plain", reply=True)
        with self.assertRaises(ValueError):
            study.questions("unknown")

    def test_reject_false_gain(self):
        base = study.load("study")
        for mutate in (lambda d: d["cases"]["clear"]["failed"].pop(),
                       lambda d: d["cases"]["plain"]["outputs"].pop("C05"),
                       lambda d: d["cases"]["none"]["arms"][0].update(C01=float("nan")),
                       lambda d: d["cases"]["low"].update(input_sha256="0" * 64),
                       lambda d: d["cases"].pop("low"), lambda d: d.update(kv_bits=8),
                       lambda d: d["cases"]["clear"]["outputs"]["TK01"][-1][0][1].update(power=1)):
            altered = copy.deepcopy(base)
            mutate(altered)
            with self.assertRaises(ValueError):
                study.verify(altered)


if __name__ == "__main__":
    unittest.main()

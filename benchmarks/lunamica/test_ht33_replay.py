import unittest

from ht33_replay import DATA, TRIALS, rebuild


class Reproduction(unittest.TestCase):
    def test_request_fingerprints_for_all_builds(self):
        for name, trials in TRIALS.items():
            for i in range(1, len(trials) + 1):
                with self.subTest(series=name, pair=i):
                    requests, _ = rebuild(DATA, name, i)
                    self.assertEqual(len(requests), 32)
                    self.assertEqual(list(requests)[::31], ["short437", "short438"])
                    self.assertEqual(requests["fixed1"]["max_tokens"], 192)
                    self.assertEqual(requests["1250cold"], requests["1250again"])
                    self.assertNotEqual(requests["1250branch"], requests["1250again"])

    def test_inputs_for_each_edit_pair(self):
        for i in range(1, 13):
            with self.subTest(pair=i):
                steps, _ = rebuild(DATA, "edits", i)
                self.assertEqual(list(steps)[-1], "postTool")
                self.assertEqual(steps["postTool"]["tool_choice"], "required")
                if i == 3:
                    self.assertEqual(steps["oneMore"]["max_tokens"], 1)
                    self.assertNotIn("edit", steps)
                else:
                    self.assertNotEqual(steps["original"], steps["edit"])
                if i == 12:
                    self.assertEqual(len(steps), 12)
                    self.assertEqual(list(steps)[2:9], ["short607", *[f"short{j}" for j in range(610, 616)]])

    def test_pair_is_one_based(self):
        with self.assertRaisesRegex(ValueError, "unknown series"):
            rebuild(DATA, "unknown", 1)
        for series in ["paired", "edits"]:
            with self.assertRaisesRegex(ValueError, "unknown pair"):
                rebuild(DATA, series, 0)

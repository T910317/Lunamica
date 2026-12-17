import unittest

import tw_report


class Report(unittest.TestCase):
    def test_summary_and_denominators(self):
        data = tw_report.load()
        table = tw_report.score(*data)
        self.assertEqual(table["arms"]["revised"]["pass"], 25)
        self.assertEqual(table["arms"]["base"]["new"], 5)
        self.assertEqual(table["votes"]["m"]["?"], 8)
        self.assertEqual(table["flags"]["base"], 13)
        self.assertEqual(table["plain"]["off"]["wrong"], 10)
        self.assertEqual(table["stream"]["on"]["wrong"], 0)

    def test_reject_missing_or_duplicated_cases(self):
        for idx in range(4):
            data = tw_report.load()
            rows = data[idx]
            if idx in (1, 2):
                rows = next(iter(rows.values()))
            rows[-1] = rows[0]
            with self.assertRaises(ValueError):
                tw_report.score(*data)

    def test_keep_incomplete_in_denominator(self):
        data = tw_report.load()
        data[0][0]["revised"]["finish"] = "length"
        self.assertEqual(tw_report.score(*data)["arms"]["revised"]["pass"], 24)
        data[1]["m"][0]["pref"] = "invalid"
        with self.assertRaises(ValueError):
            tw_report.score(*data)

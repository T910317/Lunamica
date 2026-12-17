import unittest

from short_completion import score


def fixture():
    # Host, three code updates, then one tool per client.
    return [dict(slot=j, start=0 if not j else 0.1 if j <= 3 else 2,
                 wall=10 if not j else 1, correct=True, cached=0) for j in range(7)]


class HasTheClientFinished(unittest.TestCase):
    def test_deadline_is_host_completion_not_an_invitation(self):
        wave = fixture()
        wave[5].update(wall=8, cached=240)
        wave[4].update(correct=False)
        result = score(wave)
        self.assertEqual(result["early"], 5)
        self.assertEqual(result["early_correct"], 4)
        self.assertEqual(result["correct"], 6)
        self.assertEqual(result["longest_chain"], 9.9)
        self.assertEqual(result["tool_hits"], 1)

    def test_rejects_missing_out_of_order_and_impossible_measurements(self):
        with self.assertRaises(ValueError):
            score(fixture()[:6])
        for key, bad in (("wall", -1), ("wall", float("nan")), ("slot", 4),
                         ("cached", -1), ("correct", 1), ("start", 0.5)):
            rows = fixture()
            rows[6][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(rows)
        rows = fixture()
        rows[2]["start"] = 1.1
        with self.assertRaises(ValueError):
            score(rows)

    def test_priming_cost_is_part_of_the_end_to_end_measurement(self):
        from short_completion import summarize
        a, b = fixture(), fixture()
        a[4]["wall"] = 9
        b[4]["cached"] = 120
        report = summarize([dict(rows=a, lead=0), dict(rows=b, lead=1.5)])
        self.assertEqual(report["all_short_early_and_correct"], 1)
        self.assertEqual(report["execution_seconds"], [11, 11.5])
        self.assertEqual(report["guest_median"], 1)
        self.assertEqual(report["guest_p95"], 9)

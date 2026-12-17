import unittest
from queue_retirement import workload, score, digest


class Cancellations(unittest.TestCase):
    def fixture(self):
        plan = workload(1)
        records = []
        for i, (body, answer) in enumerate(plan["live"]):
            records.append(dict(hash=digest(body), status=200, done=1, error=False, valid=True, answer=answer,
                                start=0.2 + i / 100, wall=1 + i, index=i))
        return dict(records=records, main_end=6.0, closed=8, retired=8)

    def test_separate_completion_from_correctness(self):
        case = self.fixture()
        case["records"][0].update(error=True, answer=None)
        case["records"][1]["answer"] = case["records"][2]["answer"]
        case["records"][3]["answer"][1]["available_only"] = 1
        s = score(1, case)
        self.assertEqual((s["early"], s["early_ok"], s["correct"]), (5, 2, 3))
        self.assertEqual(s["worst"], 6)

    def test_round_trip_identities(self):
        self.assertEqual(score(1, self.fixture())["correct"], 6)
        for key, replacement in [("index", 1), ("hash", "bad"), ("wall", float("nan"))]:
            case = self.fixture()
            case["records"][0][key] = replacement
            with self.assertRaises(ValueError):
                score(1, case)
        case = self.fixture()
        case["records"].pop()
        with self.assertRaises(ValueError):
            score(1, case)

    def test_no_claim_of_early_completion_for_cancelled_host(self):
        case = self.fixture()
        case["main_end"] = None
        with self.assertRaises(ValueError):
            score(1, case)
        self.assertTrue(workload(2)["cancel"])
        self.assertEqual(workload(4)["delay"], 2.1)
        self.assertTrue(all("tools" in x for x in workload(1, late=True)["dead"]))

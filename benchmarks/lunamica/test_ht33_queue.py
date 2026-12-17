import copy
import unittest

from ht33_queue import load, verify_loans, verify_order


class QueueEvidenceTests(unittest.TestCase):
    def test_order(self):
        data, overlap = load("queues"), load("overlap")
        self.assertEqual(verify_order(data, overlap), [[9, 6], [9, 4], [9, 1, 0], [9, 5, 0]])
        for change in (lambda arm: arm.update(inversions=8),
                       lambda arm: arm["events"][0].update(serial=0),
                       lambda arm: arm["events"][1].update(wait_us=90000000),
                       lambda arm: arm.update(result="lost"),
                       lambda arm: arm["waves"][-1].update(succeeded=16)):
            copy_of = copy.deepcopy(data)
            change(copy_of["groups"][-1]["arms"][-1])
            with self.assertRaises(ValueError):
                verify_order(copy_of, overlap)
        overlap[0]["abort"]["ticket"]["req"] = 7
        with self.assertRaises(ValueError):
            verify_order(data, overlap)

    def test_low_loan(self):
        data = load("loans")
        off, on = verify_loans(data)
        self.assertGreater(off["C04"], on["C04"])
        self.assertLess(off["long406"], on["long406"])
        for change in (lambda t: t["pby"].update(low=False),
                       lambda t: t["pay"].update(mix_outputs="wrong"),
                       lambda t: t["pax"]["jobs"]["C04"].update(wall=0),
                       lambda t: t["egy"]["restored"].pop(),
                       lambda t: t["egy"]["jobs"]["cap112"].update(out=111),
                       lambda t: t["egx"].update(failed=[]),
                       lambda t: t["abortlow"]["disconnect"].update(resumed=True)):
            copy_of = copy.deepcopy(data)
            change(copy_of["runs"])
            with self.assertRaises(ValueError):
                verify_loans(copy_of)


if __name__ == "__main__":
    unittest.main()

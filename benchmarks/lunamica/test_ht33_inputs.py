import hashlib
import json
import unittest

from ht33_inputs import retrieval


class HT33Inputs(unittest.TestCase):
    def test_recorded_body_digests(self):
        # The private run log hashes the canonical JSON, not transport-specific headers.
        for rows, trial, digest in (
            (310, 41, "1f261f6df29e6b34e4d4245223f2e9316b5de1739a78ee828f3edcedbae44c5a"),
            (6390, 11, "32675f980a576e618dc7e87cdbdcb7972d2b9b2e032e69dcfc5d158d0b9b6a37"),
        ):
            _, body, _ = next(retrieval(rows, trial))
            actual = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            self.assertEqual(actual, digest)

    def test_repeat_and_branch(self):
        cold, repeat, branch = retrieval(1250, 41)
        self.assertEqual(cold[1:], repeat[1:])
        self.assertEqual(cold[2], "846731|223696|408761")
        self.assertEqual(branch[2], "408761|223696|846731")
        self.assertEqual(cold[1]["messages"][:-1], branch[1]["messages"][:-1])
        self.assertNotEqual(cold[1]["messages"][-1], branch[1]["messages"][-1])
        self.assertNotIn(cold[2], json.dumps(cold[1], ensure_ascii=False))
        repeat[1]["messages"][0]["content"] = ""
        self.assertTrue(cold[1]["messages"][0]["content"])

    def test_invalid_dimensions(self):
        for rows in (0, 6, 10000):
            with self.assertRaises(ValueError):
                next(retrieval(rows, 41))

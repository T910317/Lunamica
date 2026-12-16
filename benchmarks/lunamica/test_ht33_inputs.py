import hashlib
import json
import unittest

from ht33_inputs import edit_retrieval, retrieval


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

    def test_tail_edit_then_early_control(self):
        fixture = {name: (body, answer) for name, body, answer in edit_retrieval(1250, 81)}
        self.assertEqual(fixture["edit"], fixture["editRepeat"])
        self.assertEqual(fixture["original"][1], "500030|815732|713658")
        self.assertEqual(fixture["edit"][1], "500030|815732|848485")
        self.assertEqual(fixture["editBranch"][1], "848485|815732|500030")
        self.assertEqual(fixture["earlyChange"][1], "634857|815732|848485")
        for key, digest in (
            ("edit", "2242cc550b846c775e1111304ab8450891c269d48a16414bed9d5a1ee276a07b"),
            ("earlyChange", "97f12e1184aeeee7a511579c97f6f8c65298fe1a5b58bc69de351a764a61e03c"),
        ):
            canonical = json.dumps(fixture[key][0], sort_keys=True).encode()
            self.assertEqual(hashlib.sha256(canonical).hexdigest(), digest)

    def test_boundary_replay_does_not_claim_full_answer(self):
        with self.assertRaises(ValueError):
            next(edit_retrieval(6390, 12, padded=True))
        bodies = edit_retrieval(6390, 11, padded=True)
        _, full, expected = next(bodies)
        _, one, digit = next(bodies)
        self.assertEqual(digit, expected[0])
        self.assertEqual((full["max_tokens"], one["max_tokens"]), (64, 1))
        self.assertEqual(one["messages"][1]["content"], full["messages"][1]["content"] + " delta" * 63)

    def test_invalid_dimensions(self):
        for rows in (0, 6, 10000):
            with self.assertRaises(ValueError):
                next(retrieval(rows, 41))

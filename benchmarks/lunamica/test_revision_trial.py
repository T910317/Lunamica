import unittest

from revision_trial import plan, prepare, record, run_one
from test_handoff_trial import wire


class Revisions(unittest.TestCase):
    def test_paired_cases_include_all_filters(self):
        pairs = list(plan())
        self.assertEqual(len(pairs), 36)
        self.assertEqual(set(pairs), {(i, k) for i in range(12) for k in range(3)})
        conditions = set()
        for i in range(12):
            c = record(i)
            self.assertNotEqual(c['kind'], c['oldkind'])
            conditions.add((c['kind'], c['pending'], c['current'] is None))
        self.assertEqual(len(conditions), 12)

    def test_known_missing_even_if_model_returns_call(self):
        def respond(tag, body):
            self.assertEqual(body['tool_choice'], 'none')
            return 200, wire(dict(record(0), current=record(0)['old']))

        result = run_one(0, 2, 'test', respond)
        self.assertTrue(result['stale'] and result['refused'])
        self.assertFalse(result['released'] or result['correct_reply'])

    def test_missing_end_is_a_failure(self):
        for k in range(3):
            with self.assertRaises(ValueError):
                run_one(6, k, 'test', lambda *_: (200, wire(record(6))[:-1]))

    def test_no_unknown_arm_or_fixture(self):
        with self.assertRaises(ValueError):
            prepare(-1, 'test')
        with self.assertRaises(ValueError):
            run_one(6, -1, 'test', None)

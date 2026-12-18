import unittest
from copy import deepcopy

from advance_turns import ORDERS
from prompt_retention import measure, paired
from test_advance_turns import demo


def fixture(phase, w, arm):
    row = demo()
    row.update(phase=phase, wave=w, arm=arm, saves=[])
    cases = {c['case']: c for c in row['chains']}
    row['chains'] = [cases[i] for i in ORDERS[w]]
    for index, c in enumerate(row['chains']):
        for s in c['steps']:
            s['start'] = round(s['start'] + .043 * (index - (c['case'] - 6)), 4)
            if s['extended']:
                row['saves'].append(dict(req=s['req'], n=s['prompt'], cached=s['hit'],
                                         stored=1, plain=1, clean=1, skip=int(arm == 'fast')))
    return row


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.data = [fixture(p, w, a) for p, orders in [('cold', range(6)), ('warm', (1, 2))]
                     for w in orders for a in ('control', 'fast')]

    def test_an_accepted_capture_is_not_a_hit(self):
        report = paired(self.data)['summary']
        self.assertEqual(report['cold_fast']['skip'], 30)
        self.assertEqual(report['cold_fast']['hits_568'], 0)
        self.assertEqual(report['warm_control']['waves'], 2)

    def test_reject_incomplete_pairs(self):
        for rows in (self.data[:-1], self.data[1:] + self.data[-1:], self.data * 2):
            with self.assertRaises(ValueError):
                paired(rows)
        row = deepcopy(self.data[0])
        row['chains'][0]['steps'][1]['hit'] = row['saves'][0]['cached'] = 428
        with self.assertRaises(ValueError):
            measure(row)

    def test_trace_must_match_live_turn(self):
        for key, value in [('cached', 1), ('req', -1), ('n', 577), ('clean', 2),
                           ('plain', 0), ('stored', 0), ('skip', 0)]:
            row = deepcopy(self.data[1])
            row['saves'][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                measure(row)
        for arm in ('control', 'fast'):
            row = fixture('cold', 0, arm)
            row['saves'].append(row['saves'][0])
            with self.assertRaises(ValueError):
                measure(row)

    def test_a_parked_turn_can_never_skip(self):
        row = deepcopy(self.data[1])
        row['chains'][0]['steps'][1]['parked_us'] = 10
        with self.assertRaises(ValueError):
            measure(row)
        row['saves'].pop(0)
        self.assertEqual(measure(row)['parked'], 1)

    def test_failed_capture_retains_output(self):
        row = deepcopy(self.data[1])
        row['saves'][0].update(stored=0, skip=0)
        self.assertEqual(measure(row)['skip'], 4)

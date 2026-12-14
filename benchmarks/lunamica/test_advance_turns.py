import unittest
from copy import deepcopy

from advance_turns import evaluate, report, lifetime
from test_tool_turns import block


def demo():
    row = block('fifo', 1)
    row.update(wave=0, mode='splitA')
    row['grants'] = [dict(round=i + 1, cut=cut, resumed=cut, attempts=count, pause_us=us, handoff=1)
                     for i, (cut, count, us) in enumerate([(2048, 3, 800000), (4096, 6, 3100000),
                                                          (6144, 8, 3800000), (8192, 10, 4800000)])]
    row['advanced'] = [dict(cut=8192, turn=i, us=us, offered=1, done=1, cutoff=12)
                       for i, us in [(9, 1190000), (10, 690000)]]
    for c in row['chains']:
        for s in c['steps']:
            s.update(timed=1, guest=1, through=s['serial'])
    return row


class AdvanceTest(unittest.TestCase):
    def test_upper_bound_is_not_an_observed_deadline(self):
        row = demo()
        result = evaluate(row)
        self.assertEqual(result['turns'], 10)
        self.assertEqual(result['early'], 1)
        self.assertEqual(result['four_step_max_s'], 9.2)
        row['grants'][-1]['pause_us'] = 5010000
        self.assertEqual(evaluate(row)['excess_us'], 10000)

    def test_reject_unverified_advances(self):
        for key, val in [('turn', 9), ('cut', 6144), ('us', 399999), ('us', 1300000),
                         ('offered', 0), ('done', 0), ('cutoff', 11)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                row = demo()
                row['advanced'][1][key] = val
                evaluate(row)
        for key, val in [('resumed', 8191), ('attempts', 11), ('pause_us', -1), ('handoff', 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                row = demo()
                row['grants'][-1][key] = val
                evaluate(row)

    def test_lifetime_pairs_keep_both_cold_waves(self):
        data = []
        for mode, w in [('cross', 6), ('cross', 0), ('expire', 0)] + [
                (v + ('A' if w == 0 else 'B'), w) for v in ('small', 'same') for w in range(3)]:
            row = demo()
            if w == 6:
                row = block('fifo', 0)
                row.update(grants=[dict(round=1, cut=2048, resumed=2048, attempts=1,
                                        pause_us=1000000, handoff=1)], advanced=[])
                row['chains'][0]['steps'][0].update(guest=1, timed=1)
            elif w:
                row['chains'] = block('fifo', 2*w+1)['chains']
                for c in row['chains']:
                    for s in c['steps']:
                        s.update(timed=1, guest=1, through=s['serial'])
            row.update(mode=mode, wave=w)
            if mode == 'expire':
                row['dropped'] = dict(req=0, serial=13, guest=0, priority=1, timed=0)
                for a in row['advanced']:
                    a['cutoff'] = 13
            data.append(row)
        self.assertEqual(len(lifetime(data)), 9)
        bad = deepcopy(data)
        bad[2]['dropped']['guest'] = 1
        with self.assertRaises(ValueError):
            lifetime(bad)
        with self.assertRaises(ValueError):
            lifetime(data[:-1])
        with self.assertRaises(ValueError):
            lifetime(data + [data[0]])

    def test_no_free_ticket(self):
        row = demo()
        for mode in ['fifoA', 'earlyA']:
            with self.assertRaises(ValueError):
                evaluate(dict(row, mode=mode))
        with self.assertRaises(ValueError):
            report([row, deepcopy(row)])
        with self.assertRaises(ValueError):
            evaluate(dict(row, advanced=[]))
        row['chains'][0]['steps'][1]['hit'] = 569
        with self.assertRaises(ValueError):
            evaluate(row)

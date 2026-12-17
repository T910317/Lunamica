import unittest
from copy import deepcopy

from tool_turns import measure, summarize


def block(mode, wave):
    large = wave % 2
    order = [6, 7, 8] if large else [0, 1, 2]
    k = wave // 2
    host = dict(ok=True, prompt=68842 if large else 12343, hit=0, wall=9., req=2)
    chains = []
    num = 3
    for pos, i in enumerate(order[k:] + order[:k]):
        steps = []
        for j, stage in enumerate(['update', 'choose'] if i == 7 else ['update', 'choose', 'place', 'recall']):
            size = [118, 568, 655, 310][j]
            extra = int(mode != 'base' and size > 512)
            steps.append(dict(stage=stage, start=.21 + pos * .043 + j * 2.5, wall=1.7, wait_us=800000,
                              parked_us=-1, prompt=size, limit=192, guest=0, timed=0, extended=extra,
                              through=0, serial=num if size < 512 or extra else 0, req=num, hit=0))
            num += 1
        chains.append(dict(case=i, ok=True, failed=None, steps=steps))
    return dict(mode=mode, wave=wave, host=host, chains=chains)


class ToolTurns(unittest.TestCase):
    def setUp(self):
        self.rows = [block(m, w) for m in ('base', 'wide', 'fifo') for w in range(6)]

    def test_complete(self):
        report = summarize(self.rows)
        s = report["wide"]["68842"]
        self.assertEqual((s["correct"], s["early"], s["requests"]), (9, 3, 30))
        self.assertEqual(s["wait_median_s"], 3.2)
        self.assertEqual(s["max_s"], 9.2)
        self.assertEqual(s["four_step_early"], 0)
        self.assertEqual(s["four_step_median_s"], 9.2)
        self.assertEqual(s["two_step_early"], 3)
        self.assertEqual(s["two_step_median_s"], 4.2)
        self.assertIsNone(report["base"]["12343"]["two_step_median_s"])
        self.assertEqual(report["base"]["12343"]["early"], 0)

    def test_bad_pairing(self):
        for modification in ('missing', 'duplicate', 'order', 'cache', 'switch', 'nonfinite',
                             'timing', 'reused', 'overlap', 'host', 'clock'):
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                data = deepcopy(self.rows)
                row = data[0]
                steps = row['chains'][0]['steps']
                if modification == 'missing':
                    data.pop()
                if modification == 'duplicate':
                    data[-1] = data[0]
                if modification == 'order':
                    row['chains'].reverse()
                if modification == 'cache':
                    row['host']['hit'] = 10
                if modification == 'switch':
                    steps[1]['extended'] = 1
                if modification == 'nonfinite':
                    steps[0]['wall'] = float('nan')
                if modification == 'timing':
                    steps[1]['start'] = 1.2
                if modification == 'reused':
                    steps[1]['req'] = steps[0]['req']
                if modification == 'overlap':
                    row['host']['wall'] = .22
                if modification == 'host':
                    row['host']['ok'] = False
                if modification == 'clock':
                    steps[2]['parked_us'] = 1600000
                summarize(data)

    def test_parked_is_not_early(self):
        row = self.rows[0]
        s = row['chains'][0]['steps'][0]
        s.update(guest=1, timed=1, parked_us=120000)
        a = measure(row)[0]
        self.assertFalse(a['early'])
        self.assertEqual(a['wait'], 3.2)
        self.assertEqual(a['park'], .12)
        self.assertEqual(a['accepted'], 1)

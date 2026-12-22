"""Run using python3 -B tests/ht35_placement.py. No hardware access."""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/lunamica'))
import ht35_placement as hp


def survey(top=700, rest=500):
    layers = []
    for layer in range(40):
        left = 2048*8 - top - rest
        q, r = divmod(left, 254)
        layers.append([layer, 0, 2048, top, rest] + [q+1]*r + [q]*(254-r))
    return layers


class Placement(unittest.TestCase):
    def test_bounds(self):
        for args in [(512, 0, 1), (112, 113, 1), (63, 1, 1), (768, 1, 4),
                     (512, 12, 0), (512, 12, 9), (513, 1, 1), (4096, 2, 1)]:
            with self.assertRaises(ValueError):
                hp.limits(*args)
        for rows in (64, 80, 128, 384, 512, 1024, 1536, 2048):
            hp.limits(rows, rows, 8)

    def test_replay(self):
        train = survey()
        test = survey(900, 512)
        res = hp.compare(train, test, 512, 32, 8)
        hot, fit = res['hot'], res['fitted']
        self.assertEqual(hot['pairs'], [[k, 0] for k in range(8)])
        self.assertEqual(fit['pairs'], [[k, 1] for k in range(8)])
        self.assertEqual(hot['validation']['rows'], 0)
        self.assertEqual(hot['validation']['overflow_buckets'], 8)
        self.assertEqual(fit['validation']['rows'], 8*512)
        self.assertEqual(fit['validation']['pair_fraction'], 0.00625)
        self.assertTrue(fit['probe'].startswith('shadow/512/32/'))
        self.assertNotIn('split', str(res))
        # Training choices remain frozen when a previously useful expert overflows.
        changed = hp.compare(train, survey(300, 513), 512, 32, 8)
        self.assertEqual(changed['fitted']['pairs'], fit['pairs'])
        self.assertEqual(changed['fitted']['validation']['rows'], 0)
        self.assertFalse(hp.compare(train, test, 128, 128, 8)['fitted']['pairs'])

    def test_blocks(self):
        r = hp.compare(survey(1537), survey(1536), 2048, 1536, 1)['fitted']
        self.assertEqual(r['train']['blocks'], 4)
        self.assertEqual(r['validation']['blocks'], 3)
        self.assertEqual(r['validation']['core_capacity'], 1536)
        self.assertEqual(r['validation']['gpu_rows'], 2048*8*40-1536)

    def test_bad_census(self):
        for i, val in ((0, 2), (1, 1), (2, 0), (3, -1), (3, 200.2), (4, 513)):
            data=survey()
            data[0][i]=val
            with self.assertRaises(ValueError):
                hp.validate_census(data)
        for s in ([], survey()[:-1], [survey()[0]]*40, survey() + [survey()[1]]):
            with self.assertRaises(ValueError):
                hp.validate_census(s)

    def test_raw(self):
        raw = ['[ht35] counts ' + ' '.join(map(str, line)) for line in survey()]
        for bad in ([*raw], [*raw,'[ht35] retired','[ht35] batch_done'],
                    ['[ht35] batch_done'], [*raw,'[ht35] batch_done',raw[0]],
                    [*raw,'[ht35] batch_done','[ht35] split count=7']):
            with self.assertRaises(ValueError):
                hp.load_rows(bad, 'counts')
        self.assertEqual(hp.load_rows([*raw, '[ht35] batch_done'], 'counts'), survey())

    def test_error(self):
        a = dict(layer=6, expert=35, tokens=2048, slot=0, count=15, evaluated=15,
                 compared=15, placed=0, gpu_rows=2048*8, ref=100, sq=1, weighted=.01,
                 total_norm=10000, peak=.004, blocks=1)
        model=hp.errors([a])[0]
        self.assertTrue(model['within_screen'])
        self.assertAlmostEqual(model['weighted_relative'], .001)
        self.assertAlmostEqual(model['relative'], .1)
        self.assertFalse(hp.errors([dict(a, peak=.02)])[0]['within_screen'])
        for kw in [dict(placed=1),dict(sq=math.nan),dict(ref=0),dict(compared=14),
                   dict(expert=256),dict(weighted=-1),dict(gpu_rows=200),dict(peak=math.inf)]:
            with self.assertRaises(ValueError):
                hp.errors([dict(a, **kw)])
        empty = dict(layer=6, expert=35, tokens=2048, slot=0, count=0, evaluated=0,
                     compared=0, placed=0, gpu_rows=2048*8, blocks=0)
        self.assertFalse(hp.errors([empty])[0]['within_screen'])


if __name__=='__main__':
    unittest.main()

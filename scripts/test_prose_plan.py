import unittest
from prose_plan import build_keep


class TestKeep(unittest.TestCase):
    def test_distinct_terms_and_wrappers(self):
        terms = build_keep({'Display': ['clock', 'clock']}, folders=['a-1'],
                           images=['BG2.webp'], names=['Nico'])
        for token in ('Display', '<Display', 'clock', '{{URL}}', '.webp',
                      'a-1', '/a-1', 'img', 'BG2.webp', 'Nico'):
            self.assertIn(token, terms)
        self.assertEqual(len(set(terms)), len(terms))
        self.assertNotIn('a-1', build_keep({'Display': ['clock']}))

    def test_count(self):
        words = ['word' + str(i) for i in range(128)]
        self.assertEqual(build_keep({}, names=words + [words[-1]]), tuple(words))
        self.assertIsNone(build_keep({}, names=words + ['more']))
        wide = [str(i).zfill(32) for i in range(128)]
        self.assertEqual(build_keep({}, names=wide), tuple(wide))
        self.assertIsNone(build_keep({}, names=wide[:-1] + ['a' * 33]))

    def test_size_after_wrapping(self):
        self.assertEqual(build_keep({}, names=['🌙' * 16]), ('🌙' * 16,))
        self.assertIsNone(build_keep({}, names=['🌙' * 17]))
        self.assertEqual(build_keep({}, names=['漢' * 21 + 'a']), ('漢' * 21 + 'a',))
        self.assertIsNone(build_keep({}, names=['漢' * 22]))
        self.assertIsNone(build_keep({('x' * 64): []}))
        self.assertIsNone(build_keep({}, folders=['x' * 64]))

    def test_invalid_no_partial_terms(self):
        for sample in (None, [], {'name': 'clock'}, {'': []}, {'A': [5]},
                       {'A': ['foo\nbar']}, {'A': [' ']}, {'A': ['\ud800']}):
            self.assertIsNone(build_keep(sample))
        for names in ('abc', [None], {'name':1}, ['a', '']):
            self.assertIsNone(build_keep({}, names=names))
        self.assertIsNone(build_keep({}))


if __name__ == '__main__':
    unittest.main()

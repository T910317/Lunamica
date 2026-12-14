"""Only explicitly marked, replaceable reference material may leave the active window."""
import copy
import unittest

if __package__:
    from .reference_plan import fit, NoFit
else:
    from reference_plan import fit, NoFit


def msg(role, content):
    return {'role': role, 'content': content}


class ReferencePlan(unittest.TestCase):
    def setUp(self):
        self.turns = [msg('user', 'Notice 1'), msg('assistant', 'OK'),
                      msg('user', 'X' * 100), msg('assistant', 'OK'),
                      msg('user', 'Correction 2'), msg('assistant', 'OK')]
        self.body = dict(messages=[msg('system', 'rules')] + copy.deepcopy(self.turns)
                         + [msg('user', 'Latest?')], max_tokens=20, model='synthetic')
        self.expected = copy.deepcopy(self.body)
        self.cost = lambda obj: sum(len(m['content']) for m in obj['messages'])
        self.plan = dict(history=self.turns, question='Latest?', references=(2,),
                         window=100, count=self.cost)

    def test_exact_boundary_no_change(self):
        self.plan['window'] = self.cost(self.body) + 20
        out, removed = fit(self.body, **self.plan)
        self.assertEqual((out, removed), (self.body, ()))
        out['messages'][1]['content'] = 'other'
        self.assertEqual(self.body, self.expected)

    def test_only_declared_reference_replaced(self):
        out, removed = fit(self.body, **self.plan)
        self.assertEqual(removed, (2,))
        self.assertNotIn('XXXXX', str(out))
        self.assertIn('省略', out['messages'][3]['content'])
        out['messages'][3] = self.expected['messages'][3]
        self.assertEqual(out, self.expected)
        self.assertEqual(self.body, self.expected)
        self.assertEqual(self.turns[2]['content'], 'X' * 100)

    def test_no_space_or_no_manifest(self):
        for overrides in [dict(window=22), dict(references=()), dict(references=(0,)),
                          dict(question='different'), dict(history=self.turns[:-2])]:
            with self.subTest(overrides=overrides), self.assertRaises(NoFit):
                fit(self.body, **{**self.plan, **overrides})
        self.assertEqual(self.body, self.expected)

    def test_changed_source_is_not_a_match(self):
        self.body['messages'][3]['content'] += ' new decision'
        with self.assertRaises(NoFit):
            fit(self.body, **self.plan)

    def test_unapproved_and_malformed(self):
        for refs in [(True,), (-1,), (3,), (2, 2), (6,), (2.0,)]:
            with self.subTest(refs=refs), self.assertRaises(NoFit):
                fit(self.body, **{**self.plan, 'references': refs})
        for fields in [dict(max_tokens=True), dict(max_tokens=0), dict(max_completion_tokens=9),
                       dict(tools=[{}]), dict(messages=[])]:
            with self.subTest(fields=fields), self.assertRaises(NoFit):
                fit(dict(self.body, **fields), **self.plan)
        for value in [1.1, 0, -5, True, None]:
            with self.assertRaises(NoFit):
                fit(self.body, **dict(self.plan, count=lambda _: value))

    def test_edited_envelope_or_hidden_payload(self):
        for idx in (0, 1, 3, 7):
            data = copy.deepcopy(self.body)
            data['messages'][idx]['name'] = 'extra'
            with self.assertRaises(NoFit):
                fit(data, **self.plan)
        with self.assertRaises(NoFit):
            fit(self.body, **dict(self.plan, window=True))

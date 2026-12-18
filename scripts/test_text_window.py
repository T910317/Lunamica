import copy
import random
import unittest

from text_window import tail


def message(text, role='user'):
    return {'role': role, 'content': text}


def reference(messages, limit=32000):
    result = []
    for item in reversed(messages[-40:]):
        if not item['content'].strip():
            continue
        result.append(message(item['content'][-limit:], item['role']))
        limit -= len(item['content'])
        if limit <= 0:
            break
    return result[::-1]


class TestWindow(unittest.TestCase):
    def test_default_and_no_mutation(self):
        for n in [0, 1, 39, 40, 41, 45]:
            h = [message(str(i) * 812) for i in range(n)]
            saved = copy.deepcopy(h)
            self.assertEqual(tail(h), reference(h))
            result = tail(h, stride=1024)
            if result:
                result[0]['content'] = 'changed'
            self.assertEqual(h, saved)

    def test_edited_deleted_retry_and_switch(self):
        first = message('甲' * 31970 + '1234')
        second = message('答' * 100, 'assistant')
        h = [first, second, message('哪個號碼')]
        before = tail(h, stride=1024)
        for initial in [message('乙' * 31970 + '2345'), message('改成新號碼'), message('')]:
            b = tail([initial] + h[1:], stride=1024)
            self.assertNotIn('1234', str(b))
            self.assertNotIn('甲', str(b))
        self.assertEqual(tail(h[1:], stride=1024), h[1:])
        self.assertEqual(tail(h, stride=1024), before)
        self.assertEqual(tail(h+[message('繼續')], stride=1024)[:2], before[:2])

    def test_limits(self):
        for n in [31999, 32000, 32001, 33023, 33024, 33025, 34048]:
            h = [message('😀' * (n-5)), message('甲乙丙丁戊')]
            got = tail(h, stride=1024)
            self.assertEqual(sum(len(x['content']) for x in got),
                             n - max(0, n-32000)//1024*1024)
        h = [message('ignore'), message('💡' * 34000)]
        self.assertEqual(tail(h, stride=1024), reference(h))
        self.assertEqual(tail([message('old')]+[message(' ')]*40, stride=1024), [])

    def test_guard(self):
        for k in [True, 0, 1.5, -1, 1025]:
            with self.assertRaises(ValueError):
                tail([], stride=k)
        for x in [None, {}, message(None), message('data', 'tool'), message('data', 'system'),
                  dict(message('data'), tool_calls=[])]:
            with self.assertRaises(ValueError):
                tail([x], stride=1024)

    def test_arbitrary_input(self):
        rng = random.Random(454)
        for _ in range(350):
            h = [message(str(i)+'文'*rng.randrange(10, 2500), rng.choice(('user','assistant')))
                 for i in range(rng.randrange(1, 66))]
            for j in range(0,len(h),7):
                h[j] = message('  ')
            strict = reference(h)
            self.assertEqual(tail(h),strict)
            got = tail(h, stride=1024)
            self.assertEqual(len(got),len(strict))
            self.assertEqual(got[1:],strict[1:])
            if not got:
                continue
            self.assertEqual(got[0]['role'],strict[0]['role'])
            self.assertTrue(got[0]['content'].endswith(strict[0]['content']))
            self.assertLessEqual(sum(len(x['content']) for x in got),33023)
            src = [m for m in h[-40:] if m['content'].strip()][-len(got)]
            self.assertTrue(src['content'].endswith(got[0]['content']))
            self.assertEqual((len(src['content'])-len(got[0]['content']))%1024,0)


if __name__ == '__main__':
    unittest.main()

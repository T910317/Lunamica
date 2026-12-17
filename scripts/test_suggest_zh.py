import json
import unittest
from suggest_zh import encode_lines, make_prompt


class Replies(unittest.TestCase):
    def test_retry_does_not_ask_the_player_to_echo_codes(self):
        turns = [dict(role='system',content='任務'), dict(role='assistant',content='代碼 XY-A03'),
                 dict(role='user',content='選單')]
        body = dict(messages=turns, stream=False)
        retry = make_prompt(body, retry=True)
        self.assertIn('不複誦', retry['messages'][-1]['content'])
        self.assertNotIn('不複誦', make_prompt(body)['messages'][-1]['content'])
        self.assertEqual(retry['messages'][1], turns[1])
        with self.assertRaises(ValueError):
            encode_lines("代碼是 XY-A03。\n我想看看。\n等一下。")

    def test_three(self):
        data = ['我來幫忙。','等我一下。','明天再說。']
        self.assertEqual(json.loads(encode_lines('\n\n'.join(data))),data)
        self.assertEqual(json.loads(encode_lines('前兩天\n月台那邊\n留在家裡')),['前兩天','月台那邊','留在家裡'])

    def test_reject(self):
        cases = ['A', '早上كيف', '語句Bagaimana', '咦カ', '中文한', '這边', '这么快',
                 '怎么走', '哪里有', '师傅', '***', '乙', ' <車票/>', '丁'*100,
                 '甲\n丁', '1. 你好', '名字小安', '第一行\\n第二行', '甲\x00', '甲\u202e']
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                encode_lines(value+'\n乙\n丙', speaker='小安')
        for bad in ('','甲\n乙','甲\n乙\n丙\n丁',None):
            with self.assertRaises(ValueError):
                encode_lines(bad)

    def test_scope(self):
        base = dict(messages=[dict(role='system',content='場景'),dict(role='user',content='選項')],stream=False)
        for key in ['tools','tool_choice','response_format']:
            with self.assertRaises(ValueError):
                make_prompt(dict(base,**{key:[]}))
        self.assertEqual(make_prompt(base)['lunamica_prose']['latin_penalty'],6)
        self.assertEqual(make_prompt(base,retry=True)['temperature'],0)
        self.assertEqual(base['messages'][0]['content'],'場景')


    def test_markers(self):
        for bad in ('甲\x1e乙\x1e丙', '甲�\n乙\n丙', '甲\u2800\n乙\n丙',
                    '我同意\n我同意\ufe0f\n我同意\u0301', '①我來吧\n２．我考慮\n（三）不行',
                    '甲'*61+'\n乙\n丙', '（一）明天\n前天\n昨天', '我要走!\n我要走！\n我要去。'):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                encode_lines(bad)
        self.assertEqual(len(json.loads(encode_lines('外面有小雨，帶傘吧。\r\n明天呢？\r\n我想回家',speaker='小雨'))),3)
        with self.assertRaises(ValueError):
            encode_lines('小雨，等一下。\n明天呢？\n我想回家',speaker='小雨')

    def test_isolation(self):
        h=[dict(role='system',content='題目'),dict(role='assistant',content='甲'),dict(role='user',content='問題')]
        body=dict(messages=h,stream=False)
        a=make_prompt(body)
        b=make_prompt(body,retry=True)
        a['messages'][1]['content']='乙'
        self.assertEqual(h[1]['content'],'甲')
        self.assertEqual(b['messages'][1]['content'],'甲')
        for item in [dict(role='tool',content='值'),dict(role='system',content='另有規定'),
                     dict(h[1],tool_calls=[]),dict(h[-1],name='account')]:
            with self.assertRaises(ValueError):
                make_prompt(dict(body,messages=h[:1]+[item]+h[-1:]))


if __name__ == '__main__':
    unittest.main()

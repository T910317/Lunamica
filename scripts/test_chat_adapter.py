import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from chat_adapter import Adapter
from text_window import tail


def prepare(rooms, payload):
    base, action = rooms[payload['contentId']]
    h = payload['history']
    system = base + '\n' + ('menu' if h[-1]['content'] == 'menu' else action)
    return dict(messages=[dict(role='system',content=system)] + tail(h),
                stream=False, model='lab', max_tokens=384)


class TestAdapter(unittest.TestCase):
    def setUp(self):
        self.rooms = {'a': ('rule', 'Display(time)'), 'b': ('other', 'no tags')}
        self.calls = []
        def post(conn,path,obj):
            self.calls.append((conn,path,dict(obj)))
            return dict(model='lab',reply=conn,finish_reason='stop')
        self.good = '嗨。\n慢點。\n謝謝。'
        self.a = Adapter(prepare,post,lambda:self.good,model='lab',action='menu',
                         stride=1024,prose={'a': ('Display','time')})

    def req(self, room='a', ask='menu', last='甲'):
        return self.a.prepare(self.rooms,dict(contentId=room, history=[
            dict(role='user',content=last*32000),dict(role='assistant',content='準備'),
            dict(role='user',content=ask)]))

    def test_prose(self):
        v=self.req(ask='讀取')
        self.assertEqual(v.view()['messages'][1]['content'],'甲'*32000)
        self.assertEqual(v.view()['lunamica_prose']['keep'],['Display','time'])
        self.assertNotIn('lunamica_prose',self.req('b','再見').view())
        self.assertEqual(self.a.post('純文字','/infer',v)['reply'],'純文字')

    def test_large_room(self):
        for n in (64, 65, 128):
            terms = ['name' + str(i) for i in range(n)]
            self.a.prose['a'] = tuple(terms)
            mode = self.req(ask='讀取').view()['lunamica_prose']
            key = 'keep' if n == 64 else 'schema_keep'
            self.assertEqual(mode, {key:terms, 'latin_penalty':6})
        self.assertNotIn('lunamica_prose', self.req('b','讀取').view())

    def test_skipped_room_and_preserved_explicit_policy(self):
        def configured(*args):
            return dict(prepare(*args), lunamica_prose={'latin_penalty':0})
        self.a._prepare = configured
        self.assertEqual(self.req(ask='讀取').view()['lunamica_prose'], {'latin_penalty':0})
        self.a = Adapter(prepare, None, None, model='lab', action='menu', prose={'a':None})
        self.assertNotIn('lunamica_prose', self.req(ask='讀取').view())

    def test_request_scope(self):
        a=self.req()
        b=self.req('b',last='乙')
        self.assertNotIn('甲',json.dumps(b.view(),ensure_ascii=False))
        self.assertNotIn('retry',json.dumps(a.view()))
        result=self.a.post('甲\n乙','/infer',a)
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.calls[1][2]['temperature'],0)
        self.assertIn('甲',self.calls[1][2]['messages'][1]['content'])
        self.assertNotIn('乙',self.calls[1][2]['messages'][1]['content'])
        self.assertEqual(json.loads(result['reply']),self.good.splitlines())
        with self.assertRaises(ValueError):
            self.a.post(self.good,'/wrong',a)

    def test_reject(self):
        data=dict(contentId='a',history=[dict(role='user',content='menu')])
        for bad in [dict(model='other',reply=self.good,finish_reason='stop'),
                    dict(model='lab',reply=self.good,finish_reason='length'),
                    dict(model='lab',reply='壞\n壞\n壞',finish_reason='stop')]:
            m=Adapter(prepare,lambda *args:bad,lambda:None,model='lab',action='menu')
            with self.assertRaises(ValueError):
                m.post(None,'/infer',m.prepare(self.rooms,data))

    def test_concurrent(self):
        def trial(n):
            c=chr(0x5300+n)
            body=self.req(last=c)
            self.assertEqual(body.view()['messages'][1]['content'],c*32000)
            out=self.a.post(self.good,'/infer',body)
            return json.loads(out['reply'])
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(trial,range(32))),[self.good.splitlines()]*32)


    def test_retry_isolation(self):
        a = self.req(last='甲')
        view = a.view()
        view['messages'][1]['content'] = '乙'
        with self.assertRaises(ValueError):
            self.a.post(self.good,'/wrong',view)
        with self.assertRaises(ValueError):
            self.a.post(self.good,'/infer',view)
        self.a.post('壞','/infer',a)
        self.assertEqual([q[2]['messages'][1]['content'] for q in self.calls],['甲'*32000]*2)

    def test_nested_isolation(self):
        shared = dict(stop=['<END>'],chat_template_kwargs={'enable_thinking':False})
        self.a._prepare=lambda b,p:dict(prepare(b,p),**shared)
        a,b = self.req(),self.req()
        copy=a.view()
        copy['stop'][0]='changed'
        copy['chat_template_kwargs']['enable_thinking']=True
        self.assertEqual(b.view()['stop'],['<END>'])
        self.assertTrue(not b.view()['chat_template_kwargs']['enable_thinking'])
        shared['stop'][0]='changed2'
        self.a.post('壞','/infer',a)
        self.assertEqual([q[2]['stop'][0] for q in self.calls],['<END>']*2)

    def test_error_even_with_content(self):
        v=self.req()
        seen=[]
        def bad(conn,path,payload):
            seen.append(True)
            return dict(model='lab',finish_reason='stop',error='failed',reply=self.good)
        self.a._post=bad
        with self.assertRaises(ValueError):
            self.a.post(None,'/infer',v)
        self.assertEqual(len(seen),1)

    def test_retry_private_label(self):
        identity='本回合的玩家人設如下。\n{"name":"測試名","description":"短髮"}'
        h=[dict(role='assistant',content='我把書還給你。'),
           dict(role='user',content=identity),dict(role='user',content='menu')]
        original=json.dumps(h)
        v=self.a.prepare(self.rooms,dict(contentId='a',history=h))
        self.a.post('好。\n測試名，謝謝你。\n待會來拿。','/infer',v)
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.calls[0][2]['messages'][-2]['content'],identity)
        retry=self.calls[1][2]['messages']
        self.assertIn('短髮',retry[-2]['content'])
        self.assertNotIn('測試名',retry[-2]['content'])
        self.assertEqual(retry[1]['content'],'我把書還給你。')
        self.assertEqual(json.dumps(h),original)

if __name__=='__main__':
    unittest.main()

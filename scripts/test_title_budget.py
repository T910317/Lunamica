import unittest
from title_budget import generate_title


class TestTitle(unittest.TestCase):
    def setUp(self):
        self.v=dict(messages=[{'role':'system','content':'rule'},{'role':'user','content':'question'}],
                    model='lab',stream=False,max_tokens=512)
        self.ok=dict(model='lab',choices=[dict(finish_reason='stop',message={'content':'{"title":"書櫃"}'})])
        self.cut=dict(model='lab',choices=[dict(finish_reason='length',message={'content':'{"title":"書'})])
        self.calls=[]

    def test_full_retry(self):
        def work(req,timeout):
            self.calls.append((req['max_tokens'],timeout))
            return self.cut if len(self.calls)==1 else self.ok
        ticks=iter([0,0,3,3,5])
        self.assertEqual(generate_title(self.v,work,clock=lambda:next(ticks)),self.ok)
        self.assertEqual(self.calls,[(64,30),(512,27)])
        self.assertEqual(self.v['max_tokens'],512)

    def test_errors(self):
        for bad in (self.cut,dict(self.ok,model='other'),dict(self.ok,error='bad'),None,
                    dict(model='lab',choices=[dict(finish_reason='stop',message={'content':'','tool_calls':[{}]})])):
            with self.assertRaises(ValueError):
                generate_title(self.v,lambda *a:bad)
        with self.assertRaises(TimeoutError):
            generate_title(self.v,lambda *a:self.ok,clock=iter([0,0,31]).__next__)

    def test_scoped(self):
        def good(req,deadline):
            self.calls.append(req['max_tokens'])
            return self.ok
        for fields in (dict(stream=True),dict(tools=[]),dict(max_tokens=0),dict(tool_choice='auto')):
            with self.assertRaises(ValueError):
                generate_title(dict(self.v,**fields),good)
        generate_title(dict(self.v,max_tokens=33),good)
        self.assertEqual(self.calls,[33])


if __name__=='__main__':
    unittest.main()

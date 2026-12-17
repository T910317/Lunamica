import unittest
import json
from threading import Event
from unittest.mock import patch
from handoff_trial import decode
from concurrent.futures import ThreadPoolExecutor

from handoff_trial import catalog, fixture
from lookup_gate import LookupSlot, with_lookup_reminder
from test_handoff_trial import wire


def body():
    return dict(model='test', stream=True, stream_options={'include_usage': True}, tools=catalog(), tool_choice='auto',
                messages=[dict(role='system', content='照指示'), dict(role='user', content='查詢')])


class TestLookupSlot(unittest.TestCase):
    def test_untrusted_hint_never_changes_permissions(self):
        original = body()
        out = with_lookup_reminder(original)
        self.assertNotEqual(original, out)
        out['messages'][0] = original['messages'][0].copy()
        self.assertEqual(original, out)
        for patch in [dict(stream_options=None), dict(stream_options={'include_usage': 1}),
                      dict(lunamica_digits=6), dict(lunamica_prose={}), dict(functions=[]),
                      dict(function_call='auto'), dict(stream_options={}), dict(tools=[]), dict(tool_choice='none'), dict(tool_choice='required'),
                      dict(messages=[dict(role='user', content='照指示')]), dict(response_format={}),
                      dict(tools=catalog() + [catalog()[0]])]:
            with self.assertRaises(ValueError):
                with_lookup_reminder(dict(original, **patch))

    def test_no_record_and_no_evidence_are_different(self):
        empty, unknown = LookupSlot(), LookupSlot()
        empty.replace(fixture(3), revision=1)
        raw = wire(fixture(0))
        for slot, choice in [(empty, 'none'), (unknown, 'auto')]:
            ticket, request = slot.begin(body())
            self.assertEqual(request['tool_choice'], choice)
            with self.assertRaises(ValueError):
                slot.finish(ticket, 200, raw)
        for choice in ['none', 'required', dict(type='function')]:
            with self.assertRaises(ValueError):
                unknown.begin(dict(body(), tool_choice=choice))

    def test_replacement_and_replay(self):
        slot, other = LookupSlot(), LookupSlot()
        c = fixture(0)
        raw = wire(c)
        slot.replace(c, revision=1)
        old, _ = slot.begin(body())
        slot.replace(dict(c, person='乙', place='新地點'), revision=2)
        new, _ = slot.begin(body())
        with self.assertRaises(ValueError):
            slot.finish(old, 200, raw)
        with self.assertRaises(ValueError):
            other.finish(new, 200, raw)
        def attempt(_):
            try:
                return json.loads(slot.finish(new, 200, raw)[1]['content'])['地點'] == '新地點'
            except ValueError:
                return False
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(attempt, range(16))), 1)
        with self.assertRaises(ValueError):
            slot.begin(body())
        slot.replace(dict(c, current='000090'), revision=3)
        ticket, _ = slot.begin(body())
        with self.assertRaises(ValueError):
            slot.finish(ticket, 200, raw)

    def test_revoke_partial_cancel_and_bad_arguments(self):
        c = fixture(0)
        raw = wire(c)
        for v in [raw[:-2], wire(dict(c, pending=int(c['pending']))),
                  wire(dict(c, limit=str(c['limit']))), wire(dict(c, current=c['old'])),
                  wire(dict(c, name='lookup_order'))]:
            slot = LookupSlot()
            slot.replace(c, revision=1)
            ticket, _ = slot.begin(body())
            with self.assertRaises(ValueError):
                slot.finish(ticket, 200, v)
            with self.assertRaises(ValueError):
                slot.finish(ticket, 200, raw)
        for revoke in ('revoke', 'cancel'):
            slot = LookupSlot()
            slot.replace(c, revision=1)
            ticket, _ = slot.begin(body())
            if revoke == 'revoke':
                slot.replace(dict(c, current=None), revision=2)
            else:
                slot.cancel(ticket)
            with self.assertRaises(ValueError):
                slot.finish(ticket, 200, raw)

    def test_bad_replacement_invalidates_inflight(self):
        for patch in (dict(current='０００１２３'), dict(limit=True), dict(pending=1),
                      dict(name='bad'), dict(place='')):
            c = fixture(0)
            slot = LookupSlot()
            slot.replace(c, revision=1)
            ticket, _ = slot.begin(body())
            with self.assertRaises(ValueError):
                slot.replace(dict(c, **patch), revision=2)
            with self.assertRaises(ValueError):
                slot.finish(ticket, 200, wire(c))

    def test_revoke_during_decode_and_late_replace(self):
        c = fixture(0)
        raw = wire(c)
        for operation in ('replace', 'cancel'):
            slot = LookupSlot()
            slot.replace(c, revision=1)
            old, _ = slot.begin(body())
            started, proceed = Event(), Event()

            def delayed(*args):
                started.set()
                if not proceed.wait(3):
                    raise TimeoutError()
                return decode(*args)

            with ThreadPoolExecutor(1) as pool:
                with patch('lookup_gate.decode', delayed):
                    task = pool.submit(slot.finish, old, 200, raw)
                    try:
                        self.assertTrue(started.wait(3))
                        if operation == 'replace':
                            slot.replace(dict(c, person='乙', place='新地點'), revision=2)
                            with self.assertRaises(ValueError):
                                slot.replace(c, revision=1)
                        else:
                            slot.cancel(old)
                        new, _ = slot.begin(body())
                    finally:
                        proceed.set()
                    with self.assertRaises(ValueError):
                        task.result(3)
                _, row = slot.finish(new, 200, raw)
                expected = '新地點' if operation == 'replace' else c['place']
                self.assertEqual(json.loads(row['content'])['地點'], expected)

    def test_missing_role_frame_and_usage_option(self):
        slot = LookupSlot()
        slot.replace(fixture(0), revision=1)
        req = body()
        del req['stream_options']
        with self.assertRaises(ValueError):
            slot.begin(req)
        ticket, _ = slot.begin(body())
        parts = wire(fixture(0)).split(b'\n\n')
        del parts[1]
        with self.assertRaises(ValueError):
            slot.finish(ticket, 200, b'\n\n'.join(parts))

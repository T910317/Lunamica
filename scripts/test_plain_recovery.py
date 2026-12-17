"""Test observable delivery, history and call counts for a cached text agent."""
import threading
import unittest

if __package__:
    from .plain_recovery import PlainSession, RecoveryPending
else:
    from plain_recovery import PlainSession, RecoveryPending


def pair(q, a):
    return [dict(role='user', content=q), dict(role='assistant', content=a)]


class TestPlainRecovery(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.start = pair('舊代碼', '已收到') + pair('更正', '已更新')
        self.blocked = False
        self.answer = '503 unavailable'
        self.changes = {}
        self.session = PlainSession(self.start, self.generate, lambda: self.blocked)

    def generate(self, question, history):
        self.calls.append((question, history))
        messages = history + pair(question, self.answer)
        messages[-2].update(timestamp=10, message_uid='id')
        messages[-1].update(timestamp=11, finish_reason='stop', reasoning='unpublished')
        result = dict(completed=True, messages=messages, final_response=self.answer)
        result.update(self.changes)
        return result

    def send(self):
        t = self.session.start('請核對')
        result = t.get(timeout=2)
        self.assertTrue(t.wait_worker(2))
        return result

    def test_valid_error_words_are_content_and_metadata_stays_out(self):
        self.assertEqual(self.send(), ('ok', self.answer))
        want = self.start + pair('請核對', self.answer)
        copy = self.session.history()
        copy[0].clear()
        self.calls[0][1].clear()
        self.assertEqual(self.session.history(), want)
        self.assertEqual(self.send(), ('ok', self.answer))
        self.assertEqual(self.calls[1][1], want)

    def test_failed_turn_does_not_keep_refreshing_cooldown(self):
        self.changes = {'completed': False, 'error': self.answer}
        self.assertEqual(self.send()[0], 'err')
        self.blocked = True
        for _ in range(3):
            with self.assertRaises(RecoveryPending):
                self.session.start('下一句')
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.session.history(), self.start)
        self.blocked = False
        self.changes.clear()
        self.assertEqual(self.send()[0], 'ok')
        self.assertEqual(self.calls[1][1], self.start)

    def test_missing_correction_and_false_success_are_never_published(self):
        for change in [dict(messages=self.start[:2] + pair('請核對', self.answer)),
                       dict(interrupted=True), dict(partial=True), dict(failed=True),
                       dict(user_intervened=True), dict(response_reused=True),
                       dict(completed=1), dict(final_response='altered'), dict(error='503')]:
            self.changes = change
            self.assertEqual(self.send()[0], 'err')
            self.assertEqual(self.session.history(), self.start)

    def test_rejects_tool_history_and_non_text_before_dispatch(self):
        for invalid in [self.start + [dict(role='tool', content='42')],
                        [dict(self.start[0], tool_calls=[]), self.start[1]],
                        [self.start[1], self.start[0]]]:
            with self.assertRaises(ValueError):
                PlainSession(invalid, self.generate, lambda: False)
        with self.assertRaises(ValueError):
            self.session.start('   ')
        self.assertFalse(self.calls)

    def test_rejects_truncation_tools_and_mutated_prefix(self):
        def changed(mutation):
            def call(q, h):
                result = self.generate(q, h)
                mutation(result['messages'])
                return result
            return call
        for mutation in [lambda m: m[-1].update(finish_reason='length'),
                         lambda m: m[-1].update(tool_calls=[]),
                         lambda m: m[-2].update(content='wrong'),
                         lambda m: m[2].update(content='wrong')]:
            self.session = PlainSession(self.start, changed(mutation), lambda: False)
            self.assertEqual(self.send()[0], 'err')
            self.assertEqual(self.session.history(), self.start)

    def test_falsey_malformed_status_is_not_success(self):
        for data in [dict(error={}), dict(failed=[]), dict(partial=0)]:
            self.changes = data
            self.assertEqual(self.send()[0], 'err')
            self.assertEqual(self.session.history(), self.start)

    def test_immediate_followup_after_published_reply(self):
        # Hold the old thread after publication but before its final signal.
        gate, seen = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def delayed(q, h):
            seen.set()
            gate.wait(3)
            return self.generate(q, h)

        self.session = PlainSession(self.start, delayed, lambda: False)
        first = self.session.start('第一句')
        self.assertTrue(seen.wait(2))
        signal = first._ended.set
        release = threading.Event()
        self.addCleanup(release.set)
        first._ended.set = lambda: (release.wait(3), signal())
        gate.set()
        self.assertEqual(first.get(timeout=2), ('ok', self.answer))
        self.assertEqual(self.send(), ('ok', self.answer))
        release.set()
        self.assertTrue(first.wait_worker(2))

    def test_cancel_does_not_release_a_live_agent_or_commit_late_output(self):
        gate, seen = threading.Event(), threading.Event()
        self.addCleanup(gate.set)

        def delay(q, h):
            seen.set()
            gate.wait(3)
            return self.generate(q, h)

        self.session = PlainSession(self.start, delay, lambda: False)
        t = self.session.start('撤回')
        self.assertTrue(seen.wait(2))
        self.assertTrue(t.cancel())
        with self.assertRaises(RuntimeError):
            self.session.start('搶先')
        gate.set()
        self.assertTrue(t.wait_worker(2))
        self.assertEqual(t.get(timeout=2), ('err', 'cancelled'))
        self.assertEqual(self.session.history(), self.start)
        self.assertEqual(self.send(), ('ok', self.answer))
        self.assertEqual(self.calls[1][1], self.start)

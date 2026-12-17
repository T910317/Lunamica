"""Opt-in local delivery for one cached, tool-free plain text agent."""
if __package__:
    from .turn_commit import TurnSlot
else:
    from turn_commit import TurnSlot


class RecoveryPending(RuntimeError):
    """No request was made. The host still reports a blocked primary."""


def _valid_text(value):
    return type(value) is str and bool(value.strip())


def _validate(history):
    if type(history) is not list or len(history) % 2:
        raise ValueError('expected complete pairs')
    for i, row in enumerate(history):
        if (type(row) is not dict or set(row) != {'role', 'content'}
                or row['role'] != ('user', 'assistant')[i % 2]
                or not _valid_text(row['content'])):
            raise ValueError('expected plain text history')


def _checked_reply(result, question, before):
    if (type(result) is not dict or result.get('completed') is not True
            or any(result.get(k) is not None and result[k] is not False
                   for k in ('failed', 'error', 'interrupted', 'partial',
                             'user_intervened', 'response_reused'))):
        raise ValueError('incomplete turn')
    rows = result.get('messages')
    text = result.get('final_response')
    if (type(rows) is not list or len(rows) != len(before) + 2
            or rows[:-2] != before or not _valid_text(text)):
        raise ValueError('changed history or missing reply')
    user, reply = rows[-2:]
    if (type(user) is not dict or type(reply) is not dict
            or not user.keys() <= {'role', 'content', 'message_uid', 'timestamp'}
            or not reply.keys() <= {'role', 'content', 'timestamp', 'finish_reason', 'reasoning'}
            or user.get('role') != 'user' or user.get('content') != question
            or reply.get('role') != 'assistant' or reply.get('content') != text
            or reply.get('finish_reason') != 'stop'):
        raise ValueError('unexpected turn shape')
    return text


class PlainSession:
    """One in-memory conversation with one dedicated agent, without partial delivery.

    run(question, history) is synchronous and cannot publish or perform actions.
    primary_blocked() reads the agent's own recovery policy. After any uncommitted
    attempt, only explicit False permits another user turn. No timers or retries.
    Keep the session until the worker exits, even on cancellation.
    """

    def __init__(self, history, run, primary_blocked):
        _validate(history)
        self._history = [m.copy() for m in history]
        self._run = run
        self._blocked = primary_blocked
        self._slot = TurnSlot()
        self._worker = None
        self._recovering = False

    def history(self):
        with self._slot.transaction():
            return [m.copy() for m in self._history]

    def start(self, question):
        if not _valid_text(question):
            raise ValueError('expected a text question')
        with self._slot.transaction():
            if self._worker is not None and not self._worker.wait_worker(0):
                raise RuntimeError('agent still running')
            if self._recovering and self._blocked() is not False:
                raise RecoveryPending('primary unavailable')
            before = self._history

            def generate():
                result = self._run(question, [m.copy() for m in before])
                return _checked_reply(result, question, before)

            def finish(status, text):
                # Only cancellation can publish before the agent returns.
                # Normal delivery can precede the worker's last event signal.
                if (status, text) != ('err', 'cancelled'):
                    self._worker = None
                if status == 'ok':
                    self._history = before + [dict(role='user', content=question),
                                              dict(role='assistant', content=text)]
                    self._recovering = False

            self._recovering = True
            self._worker = self._slot.start(generate, finish, lambda: None)
            return self._worker

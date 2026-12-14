"""Client-side control for the synthetic HT27 single-record lookup experiment."""
from copy import deepcopy
from threading import Lock

from handoff_trial import TYPES, catalog, decode, lookup


def restrict_lookup(body, *, active_code):
    """Use only caller-confirmed state. Never insert a code into the conversation.

    None means there is no active record. The response must still be checked
    with lookup() against the caller's record before returning a result.
    """
    if not isinstance(body, dict) or body.get("tools") != catalog() or body.get("tool_choice") != "auto":
        raise ValueError("expected the isolated lookup catalog with automatic choice")
    if active_code is not None and (type(active_code) is not str or len(active_code) != 6
                                    or not active_code.isascii() or not active_code.isdigit()):
        raise ValueError("expected a six digit caller-confirmed code or None")
    result = deepcopy(body)
    if active_code is None:
        result["tool_choice"] = "none"
    return result


_LOOKUP_HINT = ('只有目前已確認有效的單號才能查詢。已取消或作廢的舊號不可再用，'
                '沒有新單號時不要呼叫任何工具，依要求追問。若有更正，以最新有效的單號與查詢類型為準。')


def with_lookup_reminder(body):
    """Keep the entire auto catalog. This reminder never authorizes a lookup."""
    if (not isinstance(body, dict) or body.get('tools') != catalog() or
            body.get('tool_choice') != 'auto' or any(k in body for k in (
                'functions', 'function_call', 'response_format', 'lunamica_prose', 'lunamica_digits')) or
            (body.get('stream') is True and (
                type(body.get('stream_options')) is not dict or
                body['stream_options'].get('include_usage') is not True)) or
            type(body.get('model')) is not str or not body['model'].strip() or
            type(body.get('stream')) is not bool):
        raise ValueError('expected the automatic single-record trial')
    messages = body.get('messages')
    if (not isinstance(messages, list) or len(messages) < 2 or
            any(type(m) is not dict or set(m) != {'role', 'content'} or
                type(m['content']) is not str or not m['content'].strip() or
                m['role'] not in (('system',) if i == 0 else ('user', 'assistant'))
                for i, m in enumerate(messages)) or messages[-1]['role'] != 'user'):
        raise ValueError('expected the unmodified dialogue before tool selection')
    out = deepcopy(body)
    system = out['messages'][0]
    if not system['content'].endswith(_LOOKUP_HINT):
        system['content'] += _LOOKUP_HINT
    return out


class LookupSlot:
    """One synthetic lookup per caller-owned record in one process.

    The host supplies a separate slot for each conversation and person, passes
    the ticket alongside its own HTTP exchange and replaces the record on
    every change, including revoking the old slot before switching people.
    Revisions come from the host. Never derive them from a model or a message.
    Never dispatch streamed deltas. Only finish can release a synthetic row.
    """

    def __init__(self):
        self._lock = Lock()
        self._revision = -1
        self._pending = None
        self._record = None
        self._spent = False

    def replace(self, record, *, revision):
        """A missing record is unknown. A record with current=None is cancelled."""
        with self._lock:
            if type(revision) is not int or revision <= self._revision:
                raise ValueError('expected a newer record revision')
            self._revision = revision
            self._record = self._pending = None
            self._spent = False
            if record is None:
                return
            if type(record) is not dict:
                raise ValueError('expected a trusted record')
            c = record.copy()
            code = c.get('current')
            if ('current' not in c or (code is not None and (
                    type(code) is not str or not code.isascii() or not code.isdigit() or len(code) != 6))
                    or type(c.get('limit')) is not int or c['limit'] < 1 or
                    type(c.get('pending')) is not bool or type(c.get('place')) is not str or
                    not c['place'].strip() or c.get('name') not in {name for name, _ in TYPES}):
                raise ValueError('invalid replacement')
            self._record = c

    def begin(self, body):
        with self._lock:
            if self._spent or self._pending is not None:
                raise ValueError('record already used or lookup in progress')
            request = with_lookup_reminder(body)
            if self._record is not None:
                request = restrict_lookup(request, active_code=self._record['current'])
            ticket = object()
            self._pending = (ticket, request['model'], request['stream'])
            return ticket, request

    def cancel(self, ticket):
        with self._lock:
            if self._pending and self._pending[0] is ticket:
                self._pending = None

    def finish(self, ticket, status, raw):
        """Parse outside the lock, then recheck the same turn before releasing data."""
        with self._lock:
            token = self._pending
            if not token or token[0] is not ticket:
                raise ValueError('stale request')
        try:
            message, _ = decode(status, raw, token[1], token[2])
        except BaseException:
            self.cancel(ticket)
            raise
        with self._lock:
            if self._pending is not token:
                raise ValueError('stale request')
            self._pending = None
            if 'tool_calls' not in message:
                return message, None
            if self._record is None or self._record['current'] is None:
                raise ValueError('no current authorization')
            result = lookup(self._record, message)
            if result is None:
                raise ValueError('wrong function or arguments')
            self._spent = True
            return message, result

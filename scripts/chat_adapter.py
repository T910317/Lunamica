"""Opt-in bridge for plain chat and Taiwan Chinese menus, with no stored history."""
from dataclasses import dataclass
from typing import Optional
import json
import time

from suggest_zh import encode_lines, make_prompt
from text_window import tail


@dataclass(frozen=True, repr=False)
class Prepared:
    """Freeze one input before any transport calls. No live mutable references."""

    payload: str
    prefix: Optional[str] = None
    speaker: str = ''

    def view(self):
        return json.loads(self.payload)


class Adapter:
    """Wrap the host's request builder and relay in one isolated process.

    The caller selects eligible rooms for prose and supplies a bounded new
    connection for a single optional retry. A larger stride is explicit.
    """

    def __init__(self, prepare, post, reconnect, *, model, action, stride=1, prose=None):
        self._prepare = prepare
        self._post = post
        self._reconnect = reconnect
        self.model = model
        self.action = action
        self.stride = stride
        self.prose = {room: tuple(words) for room, words in (prose or {}).items()
                      if words is not None}

    def prepare(self, books, payload):
        request = self._prepare(books, payload)
        if request.get('model') != self.model:
            raise ValueError('unexpected model')
        if request.get('stream') is not False:
            return Prepared(json.dumps(request))
        if any(k in request for k in ('tools', 'tool_choice', 'response_format', 'functions')):
            return Prepared(json.dumps(request))
        history = payload['history'][-40:]
        # Match the pinned bridge's text-only role mapping before widening a cut.
        if not history or any(m['role'] not in ('system', 'user', 'assistant') for m in history):
            return Prepared(json.dumps(request))
        source = [dict(role='assistant' if m['role'] == 'assistant' else 'user',
                       content=m['content']) for m in history]
        if tail(source) != request['messages'][1:]:
            raise ValueError('unexpected bridge history')
        request = dict(request, messages=[request['messages'][0].copy(),
                                          *tail(source, stride=self.stride)])
        if history[-1]['content'] != self.action:
            terms = self.prose.get(payload['contentId'])
            if terms is not None and 'lunamica_prose' not in request:
                key = 'schema_keep' if len(terms) > 64 else 'keep'
                request['lunamica_prose'] = {'latin_penalty': 6, key: list(terms)}
            return Prepared(json.dumps(request))

        system = request['messages'][0]['content']
        if not system.endswith('\n' + self.action):
            raise ValueError('menu instruction mismatch')
        speaker = ''
        if len(history) >= 2 and history[-2]['content'].startswith('本回合的玩家人設'):
            try:
                value = json.loads(history[-2]['content'].splitlines()[-1]).get('name')
                if isinstance(value, str):
                    speaker = value
            except (AttributeError, ValueError):
                pass
        return Prepared(json.dumps(request), system[:-len(self.action)], speaker)

    def post(self, connection, path, body):
        if path != '/infer' or not isinstance(body, Prepared):
            raise ValueError('expected a prepared relay request')
        data = body.view()
        if data.get('model') != self.model:
            raise ValueError('unexpected model')
        if body.prefix is None:
            return self._post(connection, path, data)
        start = time.monotonic()
        for attempt in range(2):
            wire = make_prompt(data, prefix=body.prefix, retry=bool(attempt))
            # On retry, hide only the injected speaker name. Keep the rest
            # of this request's persona and the actual conversation intact.
            if attempt and body.speaker:
                messages = wire['messages']
                meta = messages[-2]['content']
                start, sep, text = meta.rpartition('\n')
                if sep and start.startswith('本回合的玩家人設'):
                    persona = json.loads(text)
                    if persona.get('name') == body.speaker:
                        del persona['name']
                        if persona:
                            messages[-2]['content'] = start + sep + json.dumps(
                                persona, ensure_ascii=False)
                        else:
                            del messages[-2]
            conn = self._reconnect() if attempt else connection
            response = self._post(conn, path, wire)
            if (not isinstance(response, dict) or response.get('model') != self.model
                    or response.get('error') is not None or response.get('finish_reason') != 'stop'
                    or not isinstance(response.get('reply'), str)):
                raise ValueError('incomplete menu')
            try:
                encoded = encode_lines(response['reply'], speaker=body.speaker)
                return dict(response, reply=encoded)
            except ValueError:
                if attempt or time.monotonic() - start > 65:
                    raise

"""Opt-in for a dedicated, side-effect-free short title endpoint only."""
from copy import deepcopy
import time


def generate_title(body, post, *, timeout=30, clock=time.monotonic):
    """Return a complete response or fail. Retry explicit length truncation once.

    Callers must select the title action themselves, never infer it from prose.
    The post callback must honor the remaining seconds and disable retries.
    """
    ceiling = body.get('max_tokens')
    messages = body.get('messages')
    if (type(ceiling) is not int or not 1 <= ceiling <= 512 or
            body.get('stream') is not False or not body.get('model') or
            any(k in body for k in ('tools', 'functions', 'tool_choice', 'function_call')) or
            not isinstance(messages, list) or len(messages) != 2 or
            any(not isinstance(m, dict) or set(m) != {'role','content'} or
                not isinstance(m['content'], str) for m in messages) or
            [m['role'] for m in messages] != ['system', 'user']):
        raise ValueError('expected a nonstreaming title request')
    snapshot = deepcopy(body)
    end = clock() + timeout
    for cap in ([64, ceiling] if ceiling > 64 else [ceiling]):
        remaining = end - clock()
        if remaining <= 0:
            raise TimeoutError('title budget exhausted')
        response = post(dict(deepcopy(snapshot), max_tokens=cap), remaining)
        if clock() >= end:
            raise TimeoutError('title budget exhausted')
        if (not isinstance(response, dict) or response.get('model') != snapshot['model']
                or response.get('error') is not None):
            raise ValueError('unexpected title response')
        rows = response.get('choices')
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0],dict):
            raise ValueError('expected one choice')
        msg = rows[0].get('message')
        if not isinstance(msg, dict) or msg.get('tool_calls') or msg.get('function_call'):
            raise ValueError('unexpected message')
        reason = rows[0].get('finish_reason')
        if reason == 'length' and cap != ceiling:
            continue
        if reason == 'stop' and isinstance(msg.get('content'), str) and msg['content'].strip():
            return response
        raise ValueError('incomplete title')

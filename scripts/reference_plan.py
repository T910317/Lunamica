"""Opt-in, single-request view over plain chat. The owning client keeps the full history.

The caller must supply the independently trusted history and zero-based indices
of expendable reference messages for this question. Never derive those indices
from words, model output or untrusted request fields. A failure must be handled
locally without forwarding a truncated request or committing the reduced view.
"""
from copy import deepcopy


class NoFit(ValueError):
    """Request does not fit, or the caller cannot prove which view is allowed."""


def fit(body, *, history, question, references, window, count):
    """Return a deep copy for transport and the indices shortened, or raise NoFit.

    count must be a pure, model-matched function returning the full prompt length.
    Supported shape is one system message, alternating user/assistant history
    and a final user question. No tools, images or other content are projected.
    """
    allowed = {'messages', 'model', 'max_tokens', 'max_completion_tokens', 'stream',
               'stream_options', 'reasoning_effort'}
    if (type(body) is not dict or not body.keys() <= allowed
            or type(window) is not int or window < 1
            or type(history) is not list or len(history) % 2
            or type(question) is not str or not question.strip()
            or type(references) not in (tuple, list)):
        raise NoFit('unsupported request')
    limits = [body[k] for k in ('max_tokens', 'max_completion_tokens') if k in body]
    if len(limits) != 1 or type(limits[0]) is not int or not 0 < limits[0] < window:
        raise NoFit('invalid output reservation')
    view = deepcopy(body)
    messages = view.get('messages')
    if type(messages) is not list or len(messages) != len(history) + 2:
        raise NoFit('history length mismatch')
    for i, m in enumerate(messages):
        role = 'system' if i == 0 else 'user' if i % 2 else 'assistant'
        if (type(m) is not dict or m.keys() != {'role', 'content'} or m['role'] != role
                or type(m['content']) is not str):
            raise NoFit('expected plain chat')
    if messages[1:-1] != history or messages[-1]['content'] != question:
        raise NoFit('unrecognised turn')
    if (any(type(i) is not int or i < 0 or i >= len(history) or i % 2 for i in references)
            or len(set(references)) != len(references)):
        raise NoFit('invalid reference list')

    def fits():
        tokens = count(view)
        if type(tokens) is not int or tokens <= 0:
            raise NoFit('missing token count')
        return tokens <= window - limits[0]

    if fits():
        return view, ()
    if not references:
        raise NoFit('no approved references to shorten')
    for i in references:
        messages[1+i] = dict(role='user', content='〔本次已省略參考附件，原文仍保留。〕')
    if not fits():
        raise NoFit('still over budget')
    return view, tuple(references)

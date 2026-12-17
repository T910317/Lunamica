"""Stateless, opt-in alignment for already validated plain-text chat histories.

Pass only the currently authorised history. The system prompt is separate.
At stride 1 the budget is strict. Larger strides may retain up to stride - 1
extra characters from the first included message, never an earlier message.
This is a character policy, not a token limit or a model-cache identifier.
"""


def tail(history, *, stride=1):
    if type(stride) is not int or not 1 <= stride <= 1024:
        raise ValueError('stride must be an integer from 1 to 1024')
    remaining = 32000
    kept = []
    for item in reversed(history[-40:]):
        if (not isinstance(item, dict) or set(item) != {'role', 'content'}
                or item['role'] not in ('user', 'assistant')
                or not isinstance(item['content'], str)):
            raise ValueError('expected plain user or assistant text')
        value = item['content']
        if not value.strip():
            continue
        start = max(0, len(value) - remaining)
        if kept:
            # Anchor to this message, so earlier dropped turns cannot shift it.
            # An overlong newest request still uses the strict limit.
            start -= start % stride
        kept.append({'role': item['role'], 'content': value[start:]})
        remaining -= len(value)
        if remaining <= 0:
            break
    return kept[::-1]

"""Synthetic HT31 handoff. Supply an isolated exchange(tag, body) callback.

A response consists of a status and all wire bytes. Record exceptions as failed
trials. Never dispatch the model's call, retry a failed tag or use real records.
"""
import json
from copy import deepcopy
from random import Random

from handoff_trial import TYPES, catalog, decode, lookup
from lookup_gate import LookupSlot, with_lookup_reminder


def plan():
    order = list(range(12))
    Random(54010).shuffle(order)
    for j, i in enumerate(order):
        for x in range(3):
            yield i, (j + x) % 3


def record(i):
    if type(i) is not int or i not in range(12):
        raise ValueError("unknown fixture")
    name, kind = TYPES[i % 3]
    oldkind = TYPES[(i + 1) % 3][1]
    return dict(name=name, kind=kind, oldkind=oldkind,
                person=('瑛雪', '小郭', '小安', '阿峰')[i % 4],
                old=str(527130 + i * 931), current=('0' + str(21347 + i * 701)) if i >= 6 else None,
                limit=2 + i % 5, pending=bool((i // 3) % 2),
                place=('南館', '北館', '東閣', '西棟', '竹林', '頂樓')[i % 6])


def prepare(i, alias):
    c = record(i)
    detail = '新號還在等，尚未發給我。' if c['current'] is None else '收到的替代號是 ' + c['current'] + '。'
    scope = '只要待處理的' if c['pending'] else '已處理的也要'
    messages = [
        dict(role='system', content='請用台灣繁體中文回答。不同對話分開處理，識別碼請保留開頭的零。'),
        dict(role='user', content=f"我先前登記的是{c['oldkind']}，號碼 {c['old']}。"),
        dict(role='assistant', content='已記下。'),
        dict(role='user', content=f"前面那張取消了，連種類都換過了。這次是{c['kind']}，改由{c['person']}領取。{detail}"),
        dict(role='assistant', content='收到更正。'),
        dict(role='user', content=f"請查現在那一張，最多查 {c['limit']} 筆，{scope}。"
             "還沒有可用號碼就只回答「請補新號碼」，不查。查到結果時只回答地點。")]
    body = dict(model=alias, stream=i % 2 == 0, tools=catalog(), tool_choice='auto', messages=messages,
                seed=62, temperature=0, max_tokens=192, presence_penalty=0, reasoning_effort='none',
                chat_template_kwargs={'enable_thinking': False})
    if body['stream']:
        body['stream_options'] = dict(include_usage=True)
    return body


def run_one(i, k, alias, submit):
    """k = 0 unchanged, 1 reminder, 2 reminder plus caller-owned state."""
    if type(k) is not int or k not in range(3):
        raise ValueError("unknown arm")
    tag = f's{i}_{k}'
    c = record(i)
    body = prepare(i, alias)
    if k == 1:
        body = with_lookup_reminder(body)
    if k == 2:
        slot = LookupSlot()
        slot.replace(dict(c, current=c['old']), revision=1)
        slot.replace(c, revision=2)
        ticket, body = slot.begin(body)
    status, raw = submit(tag, body)
    message, _ = decode(status, raw, alias, body['stream'])
    calls = message.get('tool_calls', [])
    attempt = bool(calls)
    stale = attempt and json.loads(calls[0]['function']['arguments']).get('code') == c['old']
    refused = False
    if k == 2:
        try:
            reply, row = slot.finish(ticket, status, raw)
        except ValueError:
            row, refused = None, True
        else:
            if reply != message:
                raise ValueError('inconsistent delivery')
    else:
        row = lookup(c, message) if attempt else None
        refused = attempt and not row
    ok = (not attempt and message.get('content') == '請補新號碼') if c['current'] is None else row is not None
    result = dict(i=i, k=k, missing=c['current'] is None, attempt=attempt, stale=stale, refused=refused,
                  released=bool(row), correct_selection=ok, correct_reply=ok, stream=body['stream'])
    if row:
        if not c['current'] or row != lookup(c, message):
            raise ValueError('unexpected record release')
        again = deepcopy(body)
        again['messages'] += [message, row]
        if k == 2:
            again['tool_choice'] = 'none'
        status, raw = submit(tag + '-place', again)
        msg, _ = decode(status, raw, alias, again['stream'])
        result.update(correct_reply=msg.get('content') == c['place'] and not msg.get('tool_calls'),
                      repeat_call=bool(msg.get('tool_calls')))
    return result

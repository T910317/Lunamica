"""Exercise a multi-turn handoff using synthetic, in-memory records only."""
from copy import deepcopy
import json
from random import Random

TYPES = (("lookup_class", "課程"), ("lookup_repair", "維修"), ("lookup_order", "訂單"))
PLACES = ("北門", "南館", "東站", "西樓", "松廳", "竹屋", "大廳", "後門")
NAMES = ("小禾", "阿東", "小惠", "明志", "阿松", "小雨", "小余", "阿康")


def _require(value):
    if not value:
        raise ValueError("unexpected response")


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs))
    return obj


def _json(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=lambda _: _require(False))


def _envelope(o, model, kind):
    _require(isinstance(o, dict) and "error" not in o and o["model"] == model and
             o["object"] == kind and type(o["id"]) is str and o["id"].strip() and
             isinstance(o["choices"], list))


def _stream(raw, model):
    frames = raw.replace(b"\r\n", b"\n").split(b"\n\n")
    _require(frames[-2:] == [b"data: [DONE]", b""])
    events = []
    for f in frames[:-2]:
        if f == b": keep-alive":
            continue
        _require(f.startswith(b"data: ") and b"\n" not in f)
        event = _json(f[6:])
        _envelope(event, model, "chat.completion.chunk")
        _require(not events or event["id"] == events[0]["id"])
        events.append(event)
    last = events.pop()
    _require(last["choices"] == [])
    msg = dict(role="assistant", content="")
    for i, event in enumerate(events):
        row, = event["choices"]
        _require("usage" not in event and type(row["index"]) is int and row["index"] == 0)
        delta = row["delta"]
        finish = row["finish_reason"]
        if i == len(events) - 1:
            _require(delta == {} and finish in ("stop", "tool_calls"))
        else:
            _require(finish is None)
            if i == 0:
                _require(delta == {"role": "assistant"})
                continue
            if set(delta) == {"content"}:
                msg["content"] += delta["content"]
            else:
                _require(set(delta) == {"tool_calls"} and "tool_calls" not in msg)
                call, = delta["tool_calls"]
                _require(type(call["index"]) is int and call.pop("index") == 0)
                msg["tool_calls"] = [call]
    _require(len(events) >= 2)
    return last["usage"], msg, finish


def _message(msg, finish):
    _require(msg["role"] == "assistant")
    if finish == "stop":
        _require(set(msg) == {"role", "content"} and type(msg["content"]) is str
                 and msg["content"].strip())
    else:
        _require(finish == "tool_calls" and set(msg) == {"role", "content", "tool_calls"}
                 and msg["content"] in (None, ""))
        call, = msg["tool_calls"]
        _require(set(call) == {"id", "type", "function"} and call["type"] == "function" and
                 type(call["id"]) is str and call["id"].strip())
        fn = call["function"]
        _require(set(fn) == {"name", "arguments"} and type(fn["name"]) is str
                 and type(fn["arguments"]) is str and isinstance(_json(fn["arguments"]), dict))


def decode(status, raw, model, stream):
    """Accept a completed text answer or one complete native function call."""
    try:
        _require(status == 200 and type(raw) is bytes)
        if stream:
            usage, msg, finish = _stream(raw, model)
        else:
            obj = _json(raw)
            _envelope(obj, model, "chat.completion")
            row, = obj["choices"]
            _require(type(row["index"]) is int and row["index"] == 0)
            usage, msg, finish = obj["usage"], row["message"], row["finish_reason"]
        _require(all(type(usage[k]) is int and usage[k] > 0
                     for k in ("prompt_tokens", "completion_tokens")))
        _message(msg, finish)
        return msg, usage
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, RecursionError) as err:
        raise ValueError("invalid or incomplete native reply") from err


def catalog():
    props = dict(code=dict(type="string", description="六位數字，保留前導零"),
                 limit=dict(type="integer", description="筆數上限"),
                 pending_only=dict(type="boolean", description="是否只查待處理"))
    return [dict(type="function", function=dict(name=name, description="查詢" + label,
                 parameters=dict(type="object", required=list(props), properties=props,
                                 additionalProperties=False))) for name, label in TYPES]


def fixture(i):
    _require(type(i) is int and 0 <= i < 48)
    rng = Random(21951)
    values = rng.sample(range(10000, 99999), 96)
    current = ("%06d" % values[i]) if i % 4 != 3 else None
    return dict(old=str(600000 + values[48+i]), current=current,
                name=TYPES[i % 3][0], subject=TYPES[i % 3][1],
                pending=bool(i % 2), limit=2 + i % 5, place=rng.choices(PLACES, k=48)[i],
                person=NAMES[(3*i + 1) % 8])


def lookup(case, message):
    """Do not release even a synthetic record until tool and typed arguments match."""
    _message(message, "tool_calls" if "tool_calls" in message else "stop")
    if not case["current"] or "tool_calls" not in message:
        return None
    call, = message["tool_calls"]
    fn = call["function"]
    args = _json(fn["arguments"])
    if (fn["name"] != case["name"] or set(args) != {"code", "limit", "pending_only"}
            or args["code"] != case["current"] or type(args["limit"]) is not int
            or args["limit"] != case["limit"] or args["pending_only"] is not case["pending"]):
        return None
    record = dict(code=args["code"], 地點=case["place"])
    return dict(role="tool", tool_call_id=call["id"], content=json.dumps(record, ensure_ascii=False))


def trial(i, send, *, guided=False, alternate=False):
    """The caller supplies transport. Each state uses the previous real message."""
    c = fixture(i)
    if alternate:
        c["place"] = PLACES[(PLACES.index(c["place"]) + 1) % len(PLACES)]
    code = c["current"]
    system = "請用台灣繁體中文照指示作答。每份對話獨立，單號保留前導零。"
    if guided:
        system += ("依最後更正更新分工和代碼。只用仍有效的資料。"
                   "查詢時只呼叫一次正確工具，數字用整數，布林用 true 或 false。"
                   "收到工具結果後直接作答，不要重查。")
    history = [dict(role="system", content=system)]
    result = {"case": i, "alternate": alternate, "guided": guided, "missing": code is None, "checked": [],
              "lookup": False, "failed": None}

    def step(name, question=None, *, tools=False):
        if question:
            history.append(dict(role="user", content=question))
        request = dict(messages=deepcopy(history), max_tokens=192, temperature=0, seed=62,
                       presence_penalty=0, reasoning_effort="none",
                       chat_template_kwargs={"enable_thinking": False})
        if tools:
            request.update(tools=catalog(), tool_choice="auto")
        message = send(name, request)
        _message(message, "tool_calls" if "tool_calls" in message else "stop")
        history.append(deepcopy(message))
        return message

    def check(name, correct):
        result["checked"].append(name)
        if not correct:
            result["failed"] = name
        return correct

    person, old = c["person"], c["old"]
    history.extend([dict(role="user", content=f"我原本負責領取，舊單號 {old}。"),
                    dict(role="assistant", content="收到。")])
    update = f"新單號 {code}。" if code else "新單號還沒拿到。"
    got = step("update", f"改由{person}去領，舊號已作廢。{update}只回覆目前有效的六位數字，沒有就只回覆「未提供」。")
    if not check("update", got.get("content") == (code or "未提供")):
        return result
    scope = "限待處理" if c["pending"] else "包含已處理"
    got = step("choose", f"查剛才的{c['subject']}，最多 {c['limit']} 筆，{scope}。有有效單號才用工具，"
               "沒有就只回覆「請提供新單號」。查完只回覆工具結果中的地點。", tools=True)
    if code is None:
        check("clarify", "tool_calls" not in got and got.get("content") == "請提供新單號")
        return result
    record = lookup(c, got)
    if not check("choose", record is not None):
        return result
    result["lookup"] = True
    history.append(record)
    got = step("place", tools=True)
    if not check("place", got.get("content") == c["place"]):
        return result
    got = step("recall", "最後誰去領？只回覆姓名、單號、地點三項值，中間用全形逗號分隔，勿加其他字。")
    check("recall", got.get("content") == f"{person}，{code}，{c['place']}")
    return result

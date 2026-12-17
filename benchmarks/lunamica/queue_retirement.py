"""Reconstruct the HT23 synthetic workload and verify the six live replies offline."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def digest(body):
    return hashlib.sha256(encode(body).encode()).hexdigest()


def text(number, stream=True):
    prompt = f"發票存根核對。僅回覆以下六位數字，不要加標點或其他字。{number}"
    body = dict(messages=[dict(role="user", content=prompt)], temperature=0, seed=62, stream=stream,
                max_tokens=32, reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False))
    if stream:
        body["stream_options"] = dict(include_usage=True)
    return body, str(number)


def library(word, code, size=0, stream=True):
    limit = code % 8 + 1
    description = dict(keyword=dict(type="string", description="關鍵字"),
                       limit=dict(type="integer", description="筆數上限"),
                       available_only=dict(type="boolean", description="是否僅列可借館藏"))
    fn = dict(name="search_books", description="查詢館藏", parameters=dict(
        type="object", properties=description, required=list(description), additionalProperties=False))
    system = f"請使用指定的查詢工具。分館代碼 {code}。" + " file" * size + "\n只使用最後的查詢條件。"
    user = f"查詢館藏一次，關鍵字「{word}」，筆數上限 {limit}，只列可借館藏。"
    body = dict(messages=[dict(role="system", content=system), dict(role="user", content=user)],
                stream=stream, temperature=0, seed=81122, max_tokens=256, presence_penalty=0,
                reasoning_effort="none", tools=[dict(type="function", function=fn)], tool_choice="required")
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body, [fn["name"], dict(keyword=word, limit=limit, available_only=True)]


def workload(i, late=False, hint=None):
    if i not in range(6) or (late and i != 1):
        raise ValueError("unexpected case")
    count = 8 if i in (1, 2, 4) else 0
    dead = []
    for j in range(count):
        code = 813745 + i * 127 + j
        spec = library("苗圃", code, stream=False) if late else text(code, False)
        dead.append(spec[0])
    guests = [text(398172 + i * 107 + j) for j in range(3)]
    for j, word in enumerate(("園藝", "漫畫", "攝影")):
        body, expected = library(word, 21375 + i * 100 + j)
        guests.append((hint(body) if hint else body, expected))
    return dict(live=guests, main=library("陶瓷" + str(i + 10), 183572 + i, 25300), dead=dead,
                after=text(712460 + i), cancel=i in (2, 3), delay=2.1 if i >= 4 else 0)


def score(i, row, *, late=False, hint=None):
    plan = workload(i, late, hint)
    end = row["main_end"]
    capture = row["records"]
    if (len(capture) != 6 or row["closed"] != len(plan["dead"]) or
            not 0 <= row["retired"] <= row["closed"] or (end is None) != plan["cancel"] or
            (end is not None and not (math.isfinite(end) and end > 0))):
        raise ValueError("incomplete or inconsistent run")
    good, early, walls = [], [], []
    for j, (rec, (body, answer)) in enumerate(zip(capture, plan["live"])):
        wall, start = rec["wall"], rec["start"]
        if (rec["index"] != j or rec["hash"] != digest(body) or
                not math.isfinite(wall) or wall <= 0 or not math.isfinite(start) or start < 0):
            raise ValueError("request mismatch or missing latency")
        walls.append(wall)
        good.append(bool(rec["valid"] and rec["status"] == 200 and rec["done"] == 1 and
                         not rec["error"] and encode(rec["answer"]) == encode(answer)))
        early.append(end is not None and start + wall < end)
    return dict(correct=sum(good), early=sum(early) if end is not None else None,
                early_ok=sum(a and b for a, b in zip(good, early)) if end is not None else None,
                worst=max(walls), median=round(median(walls), 5))


def report():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "scripts"))
    from required_tool_hint import with_xml_hint
    rows = json.loads((root / "docs/research/ht23/requests.json").read_text(encoding="utf-8"))
    expected = dict(control=range(6), off=[1, 4, 2], on=[1, 4, 2], late=[1], late2=[1],
                    full=range(6), hinted=range(6))
    if set(rows) != set(expected):
        raise ValueError("missing series")
    for key, ids in expected.items():
        if [row["id"] for row in rows[key]] != list(ids):
            raise ValueError("missing or duplicate case")
        for row in rows[key]:
            result = score(row["id"], row, late=key.startswith("late"),
                           hint=with_xml_hint if key == "hinted" else None)
            print(key, row["id"], result, "retired", row["retired"], "aborted", row["aborted"])


if __name__ == "__main__":
    report()

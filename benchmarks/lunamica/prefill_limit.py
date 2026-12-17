"""Rebuild and score the isolated HT06 cold-read pair offline. No API access."""
import hashlib
import json
import math
from pathlib import Path
import sys

from interactive import matches, unique


FIXTURES = Path(__file__).resolve().parents[2] / "docs/research/ht06"
ARRIVALS = (0.45, 2, 9, 20, 44, 61, 89, 107, 119)
OVER = "Prompt length (196609) exceeds max_seq_len (196608)"


def workload():
    tasks = json.loads((FIXTURES / "tools.json").read_text(), object_pairs_hook=unique)

    def request(text, cap, stream=True):
        obj = dict(model="max/qwen4-lab", temperature=0, seed=62, max_tokens=cap,
                   stream=stream, reasoning_effort="none",
                   chat_template_kwargs={"enable_thinking": False},
                   messages=[dict(role="user", content=text)])
        if stream:
            obj["stream_options"] = {"include_usage": True}
        return obj

    def tool(key, name):
        task = tasks[name]
        body = request(task["prompt"], 288)
        body.update(tools=task["tools"], tool_choice="required")
        return key, body, task["expected"]

    doc = ("排程專用編目測試。第甲筆是 931654。" + " paper" * 98148 +
           "\n第乙筆是 698425。" + " tree" * 98148 +
           "\n第丙筆是 228065。請依甲、乙、丙順序，只回覆三個六位數字，以半形逗號隔開，沒有空格。")
    yield "edge", request(doc, 120), "931654,698425,228065"
    for i in range(len(ARRIVALS)):
        key = f"early{i}"
        value = str(691023 + i * 19)
        if i == 4:
            yield tool(key, "library")
        elif i in (1, 3, 6):
            value = f"第{value}號包裹已經送到一樓，請在今天下午五點前帶著識別證來簽收。"
            payload = request("逐字抄錄這段通知，只回原文，不加引號。\n" + value,
                              1500 if i == 6 else 384, False)
            yield key, payload, value
        else:
            yield key, request("只回覆以下六位數字，不得增加任何文字、空白、標點或說明。\n" + value, 64), value
    yield "over", request(" delta" * 196586, 1, False), OVER
    yield "short42", request("請只回覆六位數字，不要加標點。281715", 32, False), "281715"
    yield tool("after", "gallery")


def read_pair(text):
    pair = json.loads(text, object_pairs_hook=unique)
    if not isinstance(pair, dict) or set(pair) != {"control", "fast"}:
        raise ValueError("need exactly one control and one candidate")
    return pair


def score(rows):
    tasks = list(workload())
    if not isinstance(rows, dict) or set(rows) != {k for k, *_ in tasks}:
        raise ValueError("incomplete batch")
    correct = 0
    cold = True
    ends, waits = [], []
    for key, body, expected in tasks:
        row = rows[key]
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if row.get("bodyhash") != digest:
            raise ValueError("request changed: " + key)
        at, wall, first = row["arrival"], row["wall"], row.get("first")
        for t in (at, wall, first if first is not None else 0):
            if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
                raise ValueError("invalid time: " + key)
        if wall <= 0 or (first is not None and not 0 < first <= wall):
            raise ValueError("invalid duration: " + key)
        if key == "edge":
            if at != 0 or row["n"] != 196390:
                raise ValueError("unexpected host")
            host = wall
        elif key.startswith("early"):
            if at >= host or abs(at - ARRIVALS[len(waits)]) > 0.15:
                raise ValueError("different overlap: " + key)
            waits.append(wall)
            ends.append(at + wall)
        else:
            if at + 0.001 < max([host] + ends):
                raise ValueError("recovery out of order: " + key)
            ends.append(at + wall)
        if key == "over":
            correct += row["status"] == 400 and row.get("error") == expected
            continue
        cold &= type(row.get("hit")) is int and row["hit"] == 0
        framing = ((type(row.get("done")) is int and row["done"] == 1 and first is not None)
                   if body["stream"] else row.get("done") is None and first is None)
        correct += (row["status"] == 200 and row["alias_ok"] is True and framing
                    and row["stream"] is body["stream"] and matches(row, expected))
    ttft = rows["edge"]["first"]
    return dict(correct=correct, cold=cold, first=ttft, wall=host,
                input_per_second=196390 / ttft if cold and correct == len(tasks) else None,
                early=sum(t < host for t in ends[:9]), first_eight_max=max(waits[:8]),
                last_wait=waits[-1])


if __name__ == "__main__":
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURES / "limit.json"
    for name, rows in read_pair(file.read_text()).items():
        print(name, json.dumps(score(rows), sort_keys=True))

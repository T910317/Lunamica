"""Rebuild the HT05 burst from synthetic inputs and score reduced traces offline."""
import hashlib
import json
import math
from pathlib import Path
import sys


FERRY = {
    "id": "tool04",
    "kind": "tool",
    "prompt": "請找從「南風碼頭」開往「月沙島」的船班，搭乘日是 2027-05-03，最多回傳 4 班。不要限制為直達船班，轉乘也可以。請只呼叫一次提供的查詢工具，不要附加文字。",
    "terms": [],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "list_ferry_routes",
                "description": "查詢兩地之間指定日期的船班。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "origin": {
                            "type": "string",
                            "description": "出發地全名。"
                        },
                        "destination": {
                            "type": "string",
                            "description": "目的地全名。"
                        },
                        "travel_date": {
                            "type": "string",
                            "description": "搭乘日期，格式為 YYYY-MM-DD。"
                        },
                        "max_trips": {
                            "type": "integer",
                            "description": "最多回傳的班次數。"
                        },
                        "direct_only": {
                            "type": "boolean",
                            "description": "是否只列出直達船班。"
                        }
                    },
                    "required": [
                        "origin",
                        "destination",
                        "travel_date",
                        "max_trips",
                        "direct_only"
                    ],
                    "additionalProperties": False
                }
            }
        }
    ],
    "expected": {
        "name": "list_ferry_routes",
        "arguments": {
            "origin": "南風碼頭",
            "destination": "月沙島",
            "travel_date": "2027-05-03",
            "max_trips": 4,
            "direct_only": False
        }
    }
}


def workload():
    def request(text, cap, stream=True):
        obj = dict(model="max/qwen4-lab", temperature=0, seed=62, max_tokens=cap,
                   stream=stream, reasoning_effort="none",
                   chat_template_kwargs={"enable_thinking": False},
                   messages=[dict(role="user", content=text)])
        if stream:
            obj["stream_options"] = {"include_usage": True}
        return obj

    host = "合成測試，請記下庫位代號 472839。" + " atlas" * 32000 + "\n只回覆庫位的六位數字。"
    yield "long", request(host, 120), "472839"
    for i, cap in enumerate([64, 384, 288, 64, 1500, 64, 384, 64]):
        if cap == 288:
            payload = request(FERRY["prompt"], cap)
            payload.update(tools=FERRY["tools"], tool_choice="required")
            yield "tool", payload, FERRY["expected"]
        elif cap == 64:
            value = str(134512 + i * 7)
            yield f"num{i}", request("請只回覆下列六位數字，不加解釋或標點。" + value, cap), value
        else:
            value = f"第{371481 + i * 13}號包裹已經送到一樓，請在今天下午五點前帶著識別證來簽收。"
            yield f"copy{i}", request("逐字抄錄這段通知，只回原文，不加引號。\n" + value, cap), value
    yield "short61", request("請只回覆六位數字，不要加標點。282076", 32, False), "282076"


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key")
        obj[key] = value
    return obj


def read_runs(text):
    data = json.loads(text, object_pairs_hook=unique)
    if not isinstance(data, dict) or set(data) != {"off0", "off1", "on0", "on1"}:
        raise ValueError("need four distinct batches")
    return data


def matches(row, expected):
    if isinstance(expected, str):
        return row["finish"] == "stop" and row["reply"] == expected and row["calls"] == 0
    if row["finish"] != "tool_calls" or row["reply"] != "" or row["calls"] != 1:
        return False
    try:
        args = json.loads(row["args"], object_pairs_hook=unique)
    except (KeyError, TypeError, ValueError):
        return False
    return (row.get("id_present") is True and row.get("tool") == expected["name"] and
            json.dumps(args, sort_keys=True) == json.dumps(expected["arguments"], sort_keys=True))


def score(rows):
    if not isinstance(rows, dict) or set(rows) != {key for key, *_ in workload()}:
        raise ValueError("need one host, eight guests, and a recovery request")
    ends = []
    correct = 0
    cold = True
    worst = 0
    for key, payload, expected in workload():
        row = rows[key]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if row.get("bodyhash") != digest:
            raise ValueError("different request: " + key)
        for field in ("arrival", "wall", "first"):
            value = row.get(field)
            if field == "first" and value is None:
                continue
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid time: " + key)
        if row["wall"] <= 0 or (row.get("first") or 0) > row["wall"]:
            raise ValueError("invalid duration")
        if key == "long":
            if row["arrival"] != 0 or row["n"] != 32049:
                raise ValueError("unexpected host")
        elif key == "short61":
            if row["arrival"] + 0.001 < max(ends + [rows["long"]["wall"]]):
                raise ValueError("probe overlaps work")
        else:
            if not 0.43 < row["arrival"] < min(0.9, rows["long"]["wall"]):
                raise ValueError("arrival outside burst")
            ends.append(row["arrival"] + row["wall"])
            worst = max(worst, row["wall"])
        cold &= type(row["hit"]) is int and row["hit"] == 0
        framing = ((type(row.get("done")) is int and row["done"] == 1 and row.get("first") is not None)
                   if payload["stream"] else row.get("done") is None)
        correct += (row["status"] == 200 and row["alias_ok"] is True and framing
                    and matches(row, expected))
    return dict(correct=correct, cold=cold, completed_early=sum(t < rows["long"]["wall"] for t in ends),
                host_s=rows["long"]["wall"], worst_guest_s=worst,
                batch_s=max(ends + [rows["long"]["wall"]]))


if __name__ == "__main__":
    for label, data in read_runs(Path(sys.argv[1]).read_text()).items():
        print(label, json.dumps(score(data), sort_keys=True))

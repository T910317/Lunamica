"""Reconstruct the staggered 32K inputs and score a reduced trace offline."""
import hashlib
import json
import math
from pathlib import Path
import sys


def workload():
    times = (0.5, 7.7, 15.4, 23.1, 30.8, 38.5, 46.2, 53.9)

    def body(text, cap):
        return dict(
            model="max/qwen4-lab", temperature=0, seed=62, max_tokens=cap,
            stream=True, stream_options={"include_usage": True},
            messages=[{"role": "user", "content": text}], reasoning_effort="none",
            chat_template_kwargs={"enable_thinking": False},
        )

    q = "合成測試，請記下庫位代號 472839。" + " atlas" * 32000 + "\n只回覆庫位的六位數字。"
    yield "long", 0, body(q, 120), "472839"
    for i, at in enumerate(times):
        token = str(643521 + 11 * i)
        yield f"s{i}", at, body("請只回覆下列六位數字，不加解釋或標點。" + token, 64), token


def summarize(rows):
    cases = list(workload())
    if set(rows) != {name for name, *_ in cases}:
        raise ValueError("expected one long request and all eight short requests")
    exact = on_time = 0
    worst = 0.0
    cold = overlap = True
    before_end = 0
    for key, offset, payload, expected in cases:
        row = rows[key]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if row.get("bodyhash") != digest:
            raise ValueError("different request: " + key)
        for field in ("arrival", "wall"):
            v = row.get(field)
            if type(v) not in (float, int) or not math.isfinite(v) or v < 0:
                raise ValueError("invalid time: " + key)
        if abs(offset - row["arrival"]) > 0.25:
            raise ValueError("outside replay timing tolerance: " + key)
        ok = (
            row.get("status") == 200 and row.get("alias_ok") is True
            and row.get("finish") == "stop" and row.get("done") == 1
            and row.get("reply") == expected
        )
        if key == "long":
            long_ok = ok and row.get("hit") == 0 and row.get("n") == 32049
            long_end = row["arrival"] + row["wall"]
        else:
            exact += int(ok)
            on_time += int(ok and row["wall"] <= 30)
            worst = max(worst, row["wall"])
            cold &= row.get("hit") == 0 and row.get("n") == 42
            overlap &= rows["long"]["arrival"] <= row["arrival"] < long_end
            before_end += int(row["arrival"] + row["wall"] < long_end)
    return dict(long_ok=long_ok, long_s=rows["long"]["wall"], exact=exact,
                all_short_cold=cold, all_arrived_during_long=overlap, finished_before_long=before_end,
                on_time=on_time, worst=worst)


def read_pair(text):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate key")
        return obj

    pair = json.loads(text, object_pairs_hook=unique)
    if not isinstance(pair, dict) or set(pair) != {"three", "eight"}:
        raise ValueError("expected three and eight")
    return pair


if __name__ == "__main__":
    for label, rows in read_pair(Path(sys.argv[1]).read_text()).items():
        print(label, json.dumps(summarize(rows), sort_keys=True))

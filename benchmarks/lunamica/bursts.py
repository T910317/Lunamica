"""Rebuild HT15 synthetic inputs and score redacted per-request records offline."""
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median
import sys


def read(text):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate key")
        return obj
    return json.loads(text, object_pairs_hook=unique)


def digest(body):
    # The server alias is excluded. The private runner checks it independently.
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def bare(text, cap, **overrides):
    body = dict(temperature=0, seed=62, max_tokens=cap, stream=True, reasoning_effort="none",
                messages=[dict(role="user", content=text)], chat_template_kwargs={"enable_thinking": False},
                stream_options={"include_usage": True})
    body.update(overrides)
    return body


def host(i):
    rng = random.Random(141000 + i)
    codes = rng.sample(range(100000, 999999), 4)
    lines = ["資料檢核。只有最後確認的資料有效。", f"海芋暫用編號 {codes[0]}，但尚未確認。"]
    for j in range(410):
        lines.append(f"展區{j:03d} 第{rng.randrange(20):02d}館，位置 {rng.randrange(100000, 999999):06d}，容量 {rng.randrange(70)} 人。")
        if j == 76:
            lines.append(f"通知。含笑最終編號 {codes[1]}。")
        if j == 163:
            lines.append(f"更正。海芋更改為 {codes[2]}，舊編號作廢，這是最後確認。")
        if j == 266:
            lines.append(f"通知。木棉最終編號 {codes[3]}。")
    lines.append("依序回覆含笑、海芋、木棉最後確認的三個編號。用半形逗號相隔，不加空格或其他文字。")
    return bare("\n".join(lines), 80, presence_penalty=0), ",".join(map(str, codes[1:]))


def tool(name, description, **fields):
    props = {key: dict(type=t, description=d) for key, (t, d) in fields.items()}
    params = dict(type="object", properties=props)
    if fields:
        params.update(required=list(fields), additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


def guest(i, j, plain):
    if plain or j % 4 == 3:
        code = str(321675 + i * 41 + 17 * j if plain else 341705 + 30 * i + 12 * j)
        return bare("請只回覆這六位數字，不加標點或說明。" + code, 48), code
    if j % 4 == 0:
        messages = [dict(role="system", content="依需求作答。"),
                    dict(role="user", content=f"室內 {12+j+i} 度。只回覆「好」。")]
        return (dict(messages=messages, max_tokens=192, stream=True, stream_options={"include_usage": True},
                     seed=11279 + i * 16 + j, tools=[tool("get_room", "讀取教室")], tool_choice="required"),
                ["get_room", {}])
    if j % 4 == 1:
        city = ["高雄", "台中", "南投", "平溪"][j // 4]
        tools = [tool(fn, text, city=("string", "城市名稱")) for fn, text in
                 [("get_air_quality", "查詢空氣品質"), ("get_weather", "查詢天氣")]]
        choice = dict(type="function", function={"name": "get_weather"})
        prompt = f"請查詢「{city}」的天氣。城市名按原文。"
        answer = ["get_weather", {"city": city}]
    else:
        count = 4 + j + i
        tools = [tool("search_books", "查詢館藏", keyword=("string", "關鍵字"), limit=("integer", "筆數上限"),
                      available_only=("boolean", "是否僅列可借館藏"))]
        choice = "required"
        prompt = f"幫我找攝影相關書籍，最多列出 {count} 本，只看目前可借的。"
        answer = ["search_books", dict(keyword="攝影", limit=count, available_only=True)]
    body = bare(prompt, 256, seed=81122, presence_penalty=0, tools=tools, tool_choice=choice)
    del body["chat_template_kwargs"]
    return body, answer


TAGS = ("mixed16", "small16", "mixed8")


def workload(repeat, tag):
    if repeat not in range(3) or tag not in TAGS:
        raise ValueError("unknown repeat or group")
    i = 2 + 3 * repeat + TAGS.index(tag)
    yield "host", *host(i)
    for j in range(8 if tag == "mixed8" else 16):
        yield f"g{j:02d}", *guest(i, j, tag == "small16")


def score(repeat, tag, rows):
    cases = list(workload(repeat, tag))
    if set(rows) != {k for k, _, _ in cases}:
        raise ValueError("incomplete burst")
    early = guests = 0
    elapsed = []
    for key, body, answer in cases:
        row = rows[key]
        if row["hash"] != digest(body):
            raise ValueError("different payload " + key)
        at, wall = row["arrival"], row["wall"]
        if any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in (at, wall)) or wall == 0:
            raise ValueError("bad clock")
        ok = row["valid"] is True and json.dumps(answer, sort_keys=True) == json.dumps(row["answer"], sort_keys=True)
        if key == "host":
            if at:
                raise ValueError("bad host time")
            host_ok = ok and row["hit"] == 0
            host_s = wall
        else:
            if at >= host_s:
                raise ValueError("no overlap")
            early += int(ok and at + wall < host_s)
            guests += int(ok)
            elapsed.append(wall)
    elapsed.sort()
    return dict(host_ok=host_ok, host_s=host_s, guests=guests, early=early, median=median(elapsed),
                p95=elapsed[math.ceil(len(elapsed)*.95)-1], max=max(elapsed))


def summary(runs):
    for tag in TAGS:
        for arm in "abcd":
            scores = [score(i, tag, runs[f"{arm}{i+1}"][tag]) for i in range(3)]
            print(arm, tag, "hosts", sum(r["host_ok"] for r in scores),
                  "guests", sum(r["guests"] for r in scores),
                  *(f"{key}={median(r[key] for r in scores):.4f}" for key in
                    ("early", "host_s", "median", "p95", "max")))


if __name__ == "__main__":
    summary(read(Path(sys.argv[1]).read_text(encoding="utf-8")))

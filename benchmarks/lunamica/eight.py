"""Eight clients, short request joins third wave. Keep the generated history deterministic."""

import concurrent.futures as ft
import hashlib
import json
import threading
import time

import client as cl
from runner import log, write

counts = {}


def payload(i, j, kind, k):
    marker = 4312 + i * 100 + (1 if kind == "edit" else 0)
    ticket = 6321 + i * 71 + 7 * j
    logs = ["Record %05d: delay %d, status OK.\n" % (x, x % 7) for x in range(k)]
    logs[k // 2] = "*** 青松專案唯一的 batch 為 %d。***\n" % marker
    head = f"紀錄彙整 {chr(65 + i)}\n" + "".join(logs)
    tail = f'分組 {j + 1}，本組 ticket = {ticket}。請從中段 *** 標記找出青松專案 batch。只輸出一行純 JSON，禁止 Markdown 和反引號。格式範例 {{"batch":1234,"ticket":5678}}。請填入實際數字。'
    expected = {"batch": marker, "ticket": ticket}
    if kind == "follow":
        return [
            dict(role="user", content=head + tail),
            dict(role="assistant", content=json.dumps(expected, separators=(",", ":"))),
            dict(
                role="user",
                content="請按原格式重述青松專案 batch，本組 ticket 改為 %d，只輸出一行純 JSON。"
                % (ticket + 3),
            ),
        ], {"batch": marker, "ticket": ticket + 3}
    return head + tail, expected


def run(tag, phase, plan):
    i = counts.get(tag, 0)
    counts[tag] = i + 1
    k = 512 if plan in ("eight", "finalbench") else 1024
    samples = [(i, k, kind, 0.32) for kind in ["cold", "follow", "edit"]]
    if plan == "timing":
        samples = [
            (4 * i, 512, "edit", 0.32),
            (4 * i + 1, 512, "edit", 0.32),
            (4 * i + 2, 512, "edit", 1.05),
            (4 * i + 3, 640, "edit", 0.32),
        ]
    if plan == "rescue":
        import random

        samples = [
            (3 * i, 512, "edit", 0.32),
            (3 * i + 1, 1024, "edit", 0.1),
            (3 * i + 2, 1024, "edit", 2.5),
        ]
        random.Random(194 + i).shuffle(samples)
    for i, k, kind, arrival in samples:
        phase[0] = tag + " " + kind
        run_wave(tag, plan, i, k, kind, arrival)


def run_wave(tag, plan, i, k, kind, arrival):
    tasks = list(range(8))
    if kind == "follow":
        tasks.reverse()
    if kind == "edit":
        tasks.append(8)
    offset = [0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0, 1.5, arrival]
    bar = threading.Barrier(len(tasks) + 1)

    def one(j):
        if j == 8:
            p, exp = "只回覆四位數字 7639，請勿加字。", 7639
        else:
            p, exp = payload(i, j, kind, k)
        bar.wait(timeout=10)
        delay = offset[tasks.index(j)]
        time.sleep(delay)
        sent = time.monotonic() - start
        v = cl.invoke(
            p,
            "none",
            32 if plan in ("rescue", "finalbench", "timing") and j == 8 else 72,
        )
        try:
            obj = json.loads(v["answer"])
        except json.JSONDecodeError:
            obj = None
        valid = obj == exp and (
            type(obj) is int if j == 8 else all(type(x) is int for x in obj.values())
        )
        old = (
            kind == "edit"
            and isinstance(obj, dict)
            and obj.get("batch") == 4312 + i * 100
        )
        cross = (
            j != 8
            and isinstance(obj, dict)
            and obj.get("ticket")
            in [
                6321 + i * 71 + 7 * b + 3 * (kind == "follow")
                for b in range(8)
                if b != j
            ]
        )
        return dict(
            j=j,
            sent=sent,
            delay=delay,
            expected=exp,
            ok=valid,
            stale=old,
            cross=cross,
            sha=hashlib.sha256(json.dumps(p).encode()).hexdigest(),
            **v,
        )

    with ft.ThreadPoolExecutor(len(tasks)) as ex:
        jobs = [ex.submit(one, j) for j in tasks]
        start = time.monotonic()
        bar.wait(timeout=10)
        out = [r.result() for r in jobs]
        wall = time.monotonic() - start
    write(
        "eight.jsonl",
        dict(tag=tag, i=i, kind=kind, k=k, arrival=arrival, rows=out, wall=wall),
    )
    log(
        tag,
        i,
        kind,
        round(wall, 3),
        [
            r["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
            for r in out
        ],
        sum(r["ok"] for r in out),
    )
    if any(r["stale"] or r["cross"] for r in out):
        raise ValueError("possible cross-branch contamination")

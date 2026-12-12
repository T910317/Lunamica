"""System-level comparison, separate weight and launch configurations."""

import concurrent.futures as ft
import hashlib
import threading
import time

import client as cl
import eight
from runner import log, write

counts = {}


def case(tag, i, kind, q, n):
    v = cl.invoke(q, "none", n)
    write(
        "task.jsonl",
        dict(tag=tag, i=i, kind=kind, sha=hashlib.sha256(q.encode()).hexdigest(), **v),
    )
    log(tag, i, kind, v["visible"])


def run(tag, phase, plan):
    i = counts.get(tag, 0)
    counts[tag] = i + 1
    phase[0] = tag + " cold"
    rows = ["Record %05d: delay %d, status OK.\n" % (x, x % 7) for x in range(1024)]
    rows[393 + i * 50] = f"*** 目前的取件代碼為 {4157 + 13 * i}。***\n"
    q = (
        f"案例 {i} 記錄\n"
        + "".join(rows)
        + "請只回覆上文 *** 所標示的四位數字取件代碼，不要加字。"
    )
    case(tag, i, "cold", q, 32)
    phase[0] = tag + " replay"
    case(tag, i, "replay", q, 32)
    phase[0] = tag + " zh"
    topic = [
        "夏天為什麼會有午後雷陣雨",
        "玻璃杯為什麼會起霧",
        "手機為何偶爾變慢",
        "貓為什麼喜歡紙箱",
        "夏天家裡電費為什麼升高",
    ][i]
    case(
        tag,
        i,
        "zh",
        f"請用自然的台灣繁體中文向一般人解釋「{topic}」。請用生活化的比喻和三個例子，約四百字。",
        224,
    )
    phase[0] = tag + " independent"
    barrier = threading.Barrier(4)

    def independent(j):
        v0 = 5681 + 18 * i + 3 * j
        h = f"記錄 {chr(65 + j)} 案例 {i}\n" + "".join(
            "item %05d: hour %d, status OK.\n" % (x, (x + j) % 7) for x in range(128)
        )
        q = h + f"本題取件代碼是 {v0}。請只輸出這四位數字，不要加字。"
        r = cl.invoke(q, "none", 32, barrier)
        return dict(j=j, sha=hashlib.sha256(q.encode()).hexdigest(), **r)

    t = time.monotonic()
    with ft.ThreadPoolExecutor(4) as ex:
        out = list(ex.map(independent, range(4)))
    write("ind.jsonl", dict(i=i, tag=tag, wall=time.monotonic() - t, rows=out))
    eight.run(tag, phase, "finalbench")

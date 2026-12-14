"""Offline audit of HT19 synthetic mixed and all-tool arrivals."""
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from bursts import digest, guest, host, read


ARMS = {"a9": 9, "b9": 9, "b12": 12, "b0": 0, "b09": 9, "a09": 9}


def workload(n):
    body, answer = host(18)
    msg = body["messages"][0]
    msg["content"] = "請核對附件，略過連續的註記。\n" + msg["content"].replace("展區128", " note" * 58600 + "\n展區128")
    yield "main", body, answer
    tools = [j for j in range(16) if j % 4 != 3]
    for j in range(16):
        t = j - n
        if t < 0:
            pair = guest(5, j, True)
        elif t < len(tools):
            pair = guest(5, tools[t], False)
        else:
            pair = guest(12, 2 * (t - len(tools)), False)
        yield f"g{j:02d}", *pair


def scalar(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_turns(arm, turns, early, parked, resumed):
    used = timed = prev = spent = 0
    pause = 0.
    n = ARMS[arm]
    for t in turns:
        pos, count = t["pos"], t["served"]
        if (any(type(t[k]) is not int for k in ("pos", "resumed", "waiting", "served", "attempts", "spent"))
                or not prev + 2048 <= pos <= 70164 - 512 or t["resumed"] != pos
                or not scalar(t["pause_ms"]) or t["pause_ms"] <= 0
                or t["waiting"] != 16 - used or not 1 <= count <= min(7, 16 - used)):
            raise ValueError("invalid restore or handoff")
        if t["attempts"] != used + count or not spent < t["spent"] <= (pause * 1000 + t["pause_ms"]) * 1000 + 1:
            raise ValueError("clock or attempt mismatch")
        spent = t["spent"]
        prev = pos
        pause += t["pause_ms"] / 1000
        ordinary = min(4, max(0, pos // 32768 - 1))
        bonus = min(8, max(0, 2 * (pos // 4096 - 1)))
        begin = max(used, 8 + ordinary)
        if used + count > 8 + max(ordinary, bonus) or len(t["invites"]) != max(0, used + count - begin):
            raise ValueError("unexpected number of grants")
        for j, invite in enumerate(t["invites"], start=begin):
            kind, left, loan, prompt, limit, tools = invite
            if (any(type(x) is not int for x in invite[1:]) or left != 16 - j
                    or not 1200000 <= loan <= 2000000 or min(prompt, limit) <= 0):
                raise ValueError("bad loan")
            if j < n:
                if (arm.startswith("a") or kind != "timed-text" or prompt > 512 or limit > 64 or tools != 0):
                    raise ValueError("bad priority permit")
                timed += 1
            elif kind != "long-queue" or tools != 1:
                raise ValueError("bad tool permit")
        used += count
    for pair in parked + resumed:
        if len(pair) != 2 or any(type(x) is not int or x <= 0 for x in pair):
            raise ValueError("invalid parked position")
    if sorted(parked) != sorted(resumed) or not used or used != early + len(parked):
        raise ValueError("unexpected completion order")
    return timed, pause


def measure(arm, record):
    rows = record["rows"]
    tasks = list(workload(ARMS[arm]))
    names = [name for name, _, _ in tasks]
    if set(rows) != set(names) or rows["main"]["hit"] != 0 or rows["main"]["start"] != 0:
        raise ValueError("incomplete or warm")
    elapsed = []
    correct = early = hits = 0
    for name, prompt, answer in tasks:
        row = rows[name]
        start, wall = row["start"], row["wall"]
        if (digest(prompt) != row["hash"] or type(row["hit"]) is not int or row["hit"] < 0
                or not all(scalar(row[k]) for k in ("start", "wall", "headers"))
                or not 0 < row["headers"] <= wall):
            raise ValueError("bad request, clock or hit count")
        correct += int(json.dumps(row["answer"], sort_keys=True) == json.dumps(answer, sort_keys=True))
        if name == "main":
            duration = wall
            continue
        if (not 0 < start < min(1, duration)
                or abs(start - rows["g00"]["start"] - .015 * int(name[1:])) >= .035):
            raise ValueError("unexpected arrival time")
        early += int(start + wall < duration)
        hits += row["hit"]
        elapsed.append(wall)
    if sorted(names, key=lambda key: rows[key]["start"]) != names:
        raise ValueError("unexpected arrival order")
    timed, pause = check_turns(arm, record["checkpoints"], early, record["parked"], record["resumed"])
    return dict(correct=correct, early=early, timed=timed, parked=len(record["parked"]), main=duration, pause=pause, hits=hits,
                mean=mean(elapsed), median=median(elapsed), worst=max(elapsed),
                over30=sum(x > 30 for x in elapsed))


if __name__ == "__main__":
    data = read(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if set(data) != set(ARMS):
        raise ValueError("missing or unexpected arm")
    for label in ARMS:
        print(label, *(f"{k}={round(v, 6)}" for k, v in measure(label, data[label]).items()))

"""Summarize HT27 anonymous ratings and verified trial records."""
from collections import Counter
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import median


def ensure(ok):
    if not ok:
        raise ValueError("inconsistent or incomplete HT27 record")


def groups(items, fields):
    def key(row):
        return tuple(row[f] for f in fields)
    for k, v in groupby(sorted(items, key=key), key):
        yield k, list(v)


def timing(rows):
    ensure(all(type(x["wall"]) in (int, float) and 0 < x["wall"] < math.inf for x in rows))
    return dict(n=len(rows), median_s=round(median(x["wall"] for x in rows), 5),
                max_s=max(x["wall"] for x in rows))


def ratings(items):
    todo = {(b, i, a) for b, n, arms in (("retest", 16, "nbrs"), ("fresh", 24, "nbrs"),
                                         ("guard", 24, "rt"))
            for i in range(n) for a in arms}
    for x in items:
        k = x["batch"], x["case"], x["variant"]
        ensure(type(k[1]) is int and k in todo)
        todo.remove(k)
        ensure(type(x["votes"]) is list and len(x["votes"]) == 2
               and all(type(j) is int and 0 <= j <= 15 for j in x["votes"]))
        ensure(type(x["flags"]) is list and set(x["flags"]) <= {"script", "required", "literal", "empty", "incomplete"})
        ensure(type(x["hit"]) is int and x["hit"] >= 0 and type(x["tokens"]) is int and x["tokens"] >= 0)
        if k[0] == "retest":
            ensure(x["group"] == ("role" if k[1] < 8 else "work") and x["condition"] is None)
        else:
            ensure(x["group"] == ("swap" if k[1] < 12 else "promise") and type(x["condition"]) is bool)
    ensure(not todo)
    out = {}
    for (batch, arm), rows in groups(items, ("batch", "variant")):
        valid = [x for x in rows if not x["flags"] and not any(x["votes"]) and x["tokens"]]
        row = dict(timing(rows), passed=len(valid), with_hit=sum(x["hit"] > 0 for x in rows),
                   flagged=Counter(f for x in rows for f in x["flags"]),
                   facts=sum(any(v & 3 for v in x["votes"]) for x in rows),
                   passed_by_group=Counter(x["group"] for x in valid))
        if batch != "retest":
            row["passed_changed"] = sum(x["group"] == "swap" and x["condition"] for x in valid)
            row["passed_pending"] = sum(x["group"] == "promise" and not x["condition"] for x in valid)
        out[batch + "_" + arm] = row
    return out


def expected():
    for i in range(12):
        for guided in (True, False):
            yield "serial", i, guided, False, "base", None
        yield "mixed", i, False, False, "base", i // 3
    for gate in (True, False):
        for i in range(3, 48, 4):
            for guided in (True, False):
                yield "gate", i, guided, gate, "base", None
        for i in (12, 13, 14, 16):
            yield "gate", i, False, gate, "base", None
    for i in (0, 1, 2, 3, 7, 8):
        for mode in ("compact", "known"):
            yield "pilotb", i, False, False, mode, None
    for b, modes in (("paired", ("known", "base", "compact", "compact", "base", "known")),
                     ("caps", ("bounded", "compact", "bounded", "compact"))):
        for w, mode in enumerate(modes):
            for i in ((0, 1, 2) if w < len(modes)//2 else (6, 7, 8)):
                yield b, i, False, False, mode, w


def chains(items):
    todo = set(expected())
    for x in items:
        k = x["batch"], x["case"], x["guided"], x["gate"], x["mode"], x.get("wave")
        ensure(type(k[1]) is int and type(k[2]) is bool and type(k[3]) is bool and k in todo)
        todo.remove(k)
        ensure(x["missing"] is (x["case"] % 4 == 3))
        stages = ["update", "clarify"] if x["missing"] else ["update", "choose", "place", "recall"]
        n = x["requests"]
        ensure(type(n) is int and 1 <= n <= len(stages) and x["checked"] == stages[:n])
        ensure(x["failed"] == stages[n-1] or (x["failed"] is None and n == len(stages)))
        ensure(x["lookup"] is (n >= 3) and type(x["stream"]) is bool)
        ensure(type(x["calls"]) is list and set(x["calls"]) <= {"current", "stale", "other"})
        if x["lookup"]:
            ensure(x["calls"][:1] == ["current"])
        if x["failed"] is None:
            ensure(x["calls"] == ([] if x["missing"] else ["current"]))
        ensure(all(len(x[f]) == n for f in ("durations", "tokens", "hits")))
        for t, total, hit in zip(x["durations"], x["tokens"], x["hits"]):
            ensure(type(t) in (int, float) and 0 < t <= x["wall"] and
                   type(hit) is int and type(total) is int and 0 <= hit <= total and total > 0)
        if k[-1] is not None:
            ensure(type(k[-1]) is int and x["overlap"] is True and type(x["early"]) is bool)
    ensure(not todo)
    out = {}
    for k, rows in groups(items, ("batch", "mode", "guided", "gate", "missing")):
        label = "_".join(map(str, k))
        out[label] = dict(timing(rows), passed=sum(r["failed"] is None for r in rows),
                          failures=Counter(r["failed"] for r in rows if r["failed"]),
                          stale=sum(r["calls"].count("stale") for r in rows),
                          lookups=sum(r["lookup"] for r in rows))
    waves = []
    for (batch, w), rows in groups([x for x in items if "wave" in x], ("batch", "wave")):
        host = rows[0]["host"]
        ensure(len(rows) == 3 and all(x["host"] == host for x in rows))
        ordered = sorted(rows, key=lambda r: r["case"])
        waves.append(dict(timing(rows), batch=batch, wave=w, host=host, mode=ordered[0]["mode"],
                          passed=sum(r["failed"] is None for r in rows),
                          early_pass=sum(r["early"] and r["failed"] is None for r in rows),
                          durations_s=[r["wall"] for r in ordered]))
    return dict(groups=out, waves=waves)


def report(root):
    return dict(ratings=ratings(json.loads((root / "ratings.json").read_text(encoding="utf-8"))),
                trials=chains(json.loads((root / "trials.json").read_text(encoding="utf-8"))))


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parents[2] / "docs/research/ht27"),
                     indent=2, sort_keys=True))

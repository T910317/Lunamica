"""Recompute the HT18 mixed-burst comparison without a model."""
import math
from pathlib import Path
from statistics import median
import sys

from bursts import read, score, workload


def evaluate(key, batch):
    if len(key) != 3 or any(c not in opts for c, opts in zip(key, ("ab", "cw", "123"))):
        raise ValueError("unexpected condition")
    rep = int(key[-1]) - 1
    rows = batch["rows"]
    metric = score(rep, "mixed16", rows)
    names = [k for k, _, _ in workload(rep, "mixed16")]
    if sorted(rows, key=lambda k: rows[k]["arrival"]) != names or rows["g15"]["arrival"] >= 1:
        raise ValueError("unexpected submission order")
    for k, row in rows.items():
        t = row["headers"]
        if type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= row["wall"]:
            raise ValueError("bad header clock")
        if type(row["hit"]) is not int or row["hit"] < 0:
            raise ValueError("bad cache count")
        if k != "host" and abs(row["arrival"] - rows["g00"]["arrival"] - .015 * int(k[1:])) >= .035:
            raise ValueError("changed pacing")
    remaining = 16
    turns, spare, pause, parked = (batch[k] for k in ("turns", "spare", "pause_us", "park"))
    for n, count in turns:
        if type(n) is not int or n != remaining or type(count) is not int or not 1 <= count <= min(n, 7):
            raise ValueError("invalid turn")
        remaining -= count
    if len(spare) > 2 or (spare and (key[0] != "b" or len(turns) != 2 or 16 - remaining != 8 + len(spare))):
        raise ValueError("invalid spare count")
    for index, (left, us) in enumerate(spare):
        if type(left) is not int or left != 8 - index or type(us) is not int or not 1200000 <= us <= 2000000:
            raise ValueError("invalid spare time or remaining count")
    if not turns or 16 - remaining > 8 + len(spare) or type(pause) is not int or pause <= 0:
        raise ValueError("invalid total")
    if type(parked) is not int or parked != 0:
        raise ValueError("parked guests need separate analysis")
    order = sorted(names[1:], key=lambda k: rows[k]["headers"] + rows[k]["arrival"])
    return dict(ok=int(metric["host_ok"]) + metric["guests"], early=metric["early"],
                host=metric["host_s"], middle=metric["median"], worst=metric["max"],
                pause=pause / 1e6, invites=len(spare), hits=sum(rows[k]["hit"] for k in order),
                order=" ".join(k[1:] for k in order))


def paired(runs):
    keys = [mode + seed for seed in "123" for mode in "cw"]
    if set(runs) != {arm + k for k in keys for arm in "ab"}:
        raise ValueError("incomplete paired trials")
    return {k: tuple(evaluate(arm + k, runs[arm + k]) for arm in "ab") for k in keys}


def pooled(runs, arm):
    if arm not in ("a", "b"):
        raise ValueError("unknown arm")
    pairs = paired(runs)
    times = sorted(row["wall"] for key in pairs for name, row in runs[arm + key]["rows"].items()
                   if name != "host")
    n = len(times)
    index = (n - 1) * .95
    lo = math.floor(index)
    return dict(n=n, early=sum(p[int(arm == "b")]["early"] for p in pairs.values()),
                mean=sum(times) / n, lower=times[n // 2 - 1], upper=times[n // 2],
                median=median(times), p95=times[lo] + (times[lo + 1] - times[lo]) * (index - lo))


def summary(runs):
    pairs = paired(runs)
    print("arm ok early host_s middle_s worst_s pause_s extra hits header_order")
    for key, pair in pairs.items():
        for arm, m in zip("ab", pair):
            print(arm + key, m["ok"], m["early"], m["host"], round(m["middle"], 5),
                  m["worst"], m["pause"], m["invites"], m["hits"], m["order"])
    for arm in "ab":
        print("pooled", arm, *(f"{k}={round(v, 5)}" for k, v in pooled(runs, arm).items()))
    for group in ("c", "w", "all"):
        sample = [v for k, v in pairs.items() if group == "all" or k[0] == group]
        for field in ("host", "middle", "worst", "pause"):
            a, b = zip(*((x[field], y[field]) for x, y in sample))
            change = [y - x for x, y in zip(a, b)]
            print(group, field, len(a), "off/on/paired_delta", *(f"{median(v):.5f}" for v in (a, b, change)),
                  "improved", sum(x < 0 for x in change))


if __name__ == "__main__":
    summary(read(Path(sys.argv[1]).read_text(encoding="utf-8")))

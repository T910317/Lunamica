"""Offline HT16 mixed queue replay. Arrival order and start order differ."""
import math
from pathlib import Path
from statistics import median
import sys

from bursts import read, score, workload


def cases(key):
    if len(key) != 4 or any(k not in allowed for k, allowed in zip(key, ("ab", "is", "cw", "12"))):
        raise ValueError("unknown scenario")
    by_name = {name: (body, answer) for name, body, answer in workload(int(key[3]) - 1, "mixed8")}
    yield "host", *by_name["host"]
    for index in ("37012456" if key[1] == "i" else "37041526"):
        name = "g0" + index
        yield name, *by_name[name]


def evaluate(key, batch):
    rows = batch["rows"]
    expected = [name for name, _, _ in cases(key)]
    m = score(int(key[3]) - 1, "mixed8", rows)
    if sorted(rows, key=lambda n: rows[n]["arrival"]) != expected:
        raise ValueError("wrong submission order")
    for row in rows.values():
        h = row["headers"]
        if type(h) not in (float, int) or not math.isfinite(h) or not 0 <= h <= row["wall"]:
            raise ValueError("invalid header time")
        if type(row["hit"]) is not int or row["hit"] < 0:
            raise ValueError("invalid cache count")
    turns, invites = batch["turns"], batch["invites"]
    if not turns or any(type(t) is not int or not 1 <= t <= 7 for t in turns) or sum(turns) != 8:
        raise ValueError("expected eight successful turns")
    if type(invites) is not int or not 0 <= invites <= 2 or (invites and
            (key[0] == "a" or len(turns) < 2 or invites > turns[1] - 3)):
        raise ValueError("invalid extra invitations")
    actual = sorted(expected[1:], key=lambda n: rows[n]["arrival"] + rows[n]["headers"])
    return dict(ok=int(m["host_ok"]) + m["guests"], early=m["early"], host=m["host_s"],
                worst=m["max"], middle=m["median"], rounds=len(turns), invites=invites,
                hits=sum(rows[k]["hit"] for k in actual), order="".join(n[-1] for n in actual))


def paired(runs):
    keys = [i + c + r for r in "12" for i in "is" for c in "cw"]
    if set(runs) != {mode + k for mode in "ab" for k in keys}:
        raise ValueError("incomplete matrix")
    return {k: tuple(evaluate(mode + k, runs[mode + k]) for mode in "ab") for k in keys}


def summary(runs):
    pairs = paired(runs)
    print("run ok early host_s worst_s median_s turns extra hits header_order")
    for k, pair in pairs.items():
        for mode, m in zip("ab", pair):
            key = mode + k
            print(key, m["ok"], m["early"], m["host"], m["worst"], round(m["middle"], 4),
                  "+".join(map(str, runs[key]["turns"])), m["invites"], m["hits"], m["order"])
    for table in ("c", "w", "all"):
        sample = [p for k, p in pairs.items() if table == "all" or k[1] == table]
        for label in ("worst", "host", "middle"):
            a, b = zip(*((x[label], y[label]) for x, y in sample))
            delta = [y-x for x, y in zip(a, b)]
            print(table, label, len(sample), "off/on/paired_delta",
                  *(f"{median(seq):.4f}" for seq in (a, b, delta)), "improved", sum(d < 0 for d in delta))


if __name__ == "__main__":
    summary(read(Path(sys.argv[1]).read_text(encoding="utf-8")))

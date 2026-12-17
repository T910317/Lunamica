"""Offline comparison of the near-cap run with and without deferred KV."""
from pathlib import Path
from statistics import median
import json
import sys

from bursts import digest, read
from timed_text import scalar, workload


MAIN = "79ee6b9acb2268f09e13ec55cf24a3c1fef4b32cf2a2af1b292ae98377f87d1a"


def measure(record, enabled):
    spans, extensions = record["window"], record["extend"]
    if enabled:
        if len(spans) != 2 or len(extensions) != 1:
            raise ValueError("incomplete allocation trace")
        for i, (start, count, first, free) in enumerate(spans):
            if (start != (16637, 20733)[i] or first != 16384 or
                    start + count != 196287 or type(free) is not int or free < 0):
                raise ValueError("invalid first reservation")
        start, count, free = extensions[0]
        if (start != spans[1][0] + spans[1][2] or start + count != 196287
                or type(free) is not int or free < 0):
            raise ValueError("invalid continuation")
    elif spans or extensions:
        raise ValueError("unexpected window on control")
    rows = record["rows"]
    checks = {name: (digest(body), ans) for name, body, ans in workload(0)}
    checks["main"] = MAIN, ["search_books", dict(keyword="園藝", limit=9, available_only=True)]
    if set(rows) != set(checks):
        raise ValueError("unexpected requests")
    correct = 0
    previous = 0
    for name, (key, want) in checks.items():
        row = rows[name]
        t = row["start"]
        if (row["hash"] != key or not all(scalar(row[k]) for k in ("wall", "headers", "start"))
                or not 0 < row["headers"] <= row["wall"] or type(row["hit"]) is not int or row["hit"] < 0):
            raise ValueError("bad trace")
        if name == "main":
            if t or row["hit"]:
                raise ValueError("warm main")
        elif not previous < t < 1:
            raise ValueError("unexpected arrival order")
        previous = t
        correct += int(json.dumps(row["answer"], sort_keys=True) == json.dumps(want, sort_keys=True))
    if record["resumes"] != [2048, 4096, 6144, 8192, 12288, 16384, 20733] or len(record["clocks"]) != 7:
        raise ValueError("missing checkpoint")
    used = spent = 0
    for j, (idx, n, us) in enumerate(record["clocks"], 1):
        if (any(type(x) is not int for x in (idx, n, us)) or idx != j or
                not used < n <= 16 or not spent < us):
            raise ValueError("inconsistent metering")
        used, spent = n, us
    loans = record["loan"]
    if (len(loans) != int(used == 16) or
            any(type(x) is not int or not 1000000 <= x <= 2000000 or
                not record["clocks"][-2][2] <= 9500000 - x <= spent for x in loans)):
        raise ValueError("bad last loan")
    main = rows["main"]["wall"]
    guests = [v for k, v in rows.items() if k != "main"]
    ends = [v["start"] + v["wall"] for v in guests]
    return dict(correct=correct, early=sum(t < main for t in ends),
                hits=sum(v["hit"] > 0 for v in guests), hit_tokens=sum(v["hit"] for v in guests),
                median=median(v["wall"] for v in guests), worst=max(v["wall"] for v in guests),
                main=main, batch=max([main] + ends), pause_us=spent)


def compare(data):
    if set(data) != {"range", "baseline"}:
        raise ValueError("expected both arms")
    return {k: measure(data[k], k == "range") for k in ("baseline", "range")}


if __name__ == "__main__":
    for key, row in compare(read(Path(sys.argv[1]).read_text(encoding="utf-8"))).items():
        print(key, *(f"{k}={round(v, 6)}" for k, v in row.items()))

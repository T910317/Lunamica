"""Recompute paired timings of the isolated CPU fixture. Does not run the server."""
import csv
import math
import statistics
from pathlib import Path

COUNTS = {20: (2, 2560, 172), 4: (1, 512, 60)}
DELAYS = ["median", "p95", "worst"]
MEASURES = ["wall_s"] + [f"{q}_{m}_s" for q in ("short", "long") for m in DELAYS]


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(path=Path(__file__).with_name("queue.csv")):
    data = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        names = ["long_clients", "short_clients", "pair", "lock", "wall_s"]
        for kind in ("short", "long"):
            names += [kind + "_count", *(kind + "_" + d + "_s" for d in DELAYS), kind + "_over30"]
        check(reader.fieldnames == names, "header")
        for row in reader:
            size, i, lock = int(row["short_clients"]), int(row["pair"]), row["lock"]
            key = (size, i, lock)
            check(None not in row and size in COUNTS and key not in data, key)
            longs, short_n, long_n = COUNTS[size]
            check(int(row["long_clients"]) == longs, key)
            for field in MEASURES:
                value = float(row[field])
                check(math.isfinite(value) and value > 0, (key, field))
            for group, limit in (("long", long_n), ("short", short_n)):
                durations = [float(row[f"{group}_{m}_s"]) for m in DELAYS]
                check(durations == sorted(durations) and durations[-1] <= float(row["wall_s"]), key)
                count = int(row[f"{group}_count"])
                late = int(row[f"{group}_over30"])
                check(count == limit and 0 <= late <= count, key)
                check((durations[-1] > 30) == (late > 0), key)
            data[key] = row
    wanted = {(s, i, a) for s in COUNTS for i in range(1, 21) for a in ("Timed", "Turn")}
    check(set(data) == wanted, "incomplete pairs")
    return data


def results(data):
    for size in COUNTS:
        for m in MEASURES:
            before, after = ([float(data[size, i, a][m]) for i in range(1, 21)] for a in ("Timed", "Turn"))
            delta = statistics.median(y - x for x, y in zip(before, after))
            pct = 100 * statistics.median((y - x) / x for x, y in zip(before, after))
            wins = sum(y < x for x, y in zip(before, after))
            yield size, m, statistics.median(before), statistics.median(after), delta, pct, wins


def arrivals(path=Path(__file__).with_name("arrivals.csv")):
    groups = {"solo": 36, "burst": 176}
    data = {}
    columns = [group + "_" + m + "_ms" for group in ("short", "long") for m in ("med", "p95", "slowest")]
    burst = ["last_short_ms", "batch_ms", "jitter_max_ms"]
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == ["mode", "pair", "lock", "count"] + columns + burst, "arrival fields")
        for row in reader:
            k = (row["mode"], int(row["pair"]), row["lock"])
            check(k[0] in groups and k not in data and None not in row, k)
            check(int(row["count"]) == groups[k[0]], k)
            for column in columns + burst:
                if column in burst and k[0] == "solo":
                    check(row[column] == "", k)
                else:
                    v = float(row[column])
                    check(math.isfinite(v) and v > 0, (k, column))
            for group in ("short", "long"):
                q = [float(row[f"{group}_{m}_ms"]) for m in ("med", "p95", "slowest")]
                check(q == sorted(q), k)
            if k[0] == "burst":
                check(float(row["last_short_ms"]) <= float(row["batch_ms"]), k)
            data[k] = row
    check(set(data) == {(s, i, a) for s in groups for i in range(1, 21)
                        for a in ("Timed", "Turn")}, "incomplete arrivals")
    for group in groups:
        for m in columns + (burst if group == "burst" else []):
            x, y = ([float(data[group, i, a][m]) for i in range(1, 21)] for a in ("Timed", "Turn"))
            change = statistics.median(b - a for a, b in zip(x, y))
            yield group, m, statistics.median(x), statistics.median(y), change, sum(b < a for a, b in zip(x, y))


if __name__ == "__main__":
    rows = load()
    print("short_clients measure timed_s turn_s median_change_s change_pct turn_faster")
    for n, metric, x, y, diff, pct, count in results(rows):
        print(n, metric, f"{x:.6f}", f"{y:.6f}", f"{diff:+.6f}", f"{pct:+.2f}", count)
    for name in ("Timed", "Turn"):
        pool = [r for (_, _, arm), r in rows.items() if arm == name]
        for cls in ("short", "long"):
            print(name, cls, "over 30s", sum(int(r[cls + "_over30"]) for r in pool),
                  "of", sum(int(r[cls + "_count"]) for r in pool))
    print("mode measure timed_ms turn_ms paired_change_ms turn_faster")
    for group, m, x, y, d, w in arrivals():
        print(group, m, f"{x:.3f}", f"{y:.3f}", f"{d:+.3f}", w)

"""Validate the de-identified paired observations with Python 3.9+. No live inference."""
import csv
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {
    "stock": ("MoMetal", "Alpha", "Beta"),
    "standard": ("Alpha", "Beta"),
    "native": ("Alpha", "Beta"),
    "device": ("GPU", "Mixed"),
    "tile": ("Off", "On"),
    "revision": ("Alpha", "Beta"),
}
PAIRS = {"stock": 18, "device": 11, "standard": 20, "native": 20, "tile": 20, "revision": 20}
READS = {4, 16, 32, 64, 128, 192}
FIELDS = [f"read{k}" for k in sorted(READS | {8, 9})]
FIELDS += [f"next{k}" for k in sorted(READS)]
FIELDS += ["shared4", "shared8", "shared16", "distinct4", "distinct8", "distinct16",
           "shorts", "decode", "warm4", "warm16", "first_batch", "last_batch", "workflow"]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def expected(scenario, pair):
    if scenario == "revision":
        return {"first_batch", "last_batch", "workflow"}
    if scenario == "device":
        sizes = (READS | {8, 9}) - ({128, 192} if pair > 3 else set())
        return {"decode"} | {f"read{k}" for k in sizes}
    if scenario == "tile":
        return {"read16", "read32", "decode"}
    ks = READS if scenario != "native" else {4, 16, 32}
    return ({"decode", "warm4", "shorts"}
            | {f"read{k}" for k in ks}
            | {f"next{k}" for k in (READS if scenario == "standard" else {4, 16})}
            | {f"{op}{n}" for n in (4, 8, 16) for op in ("shared", "distinct")}
            | ({"warm16"} if scenario != "native" else set()))


def load(folder=HERE):
    rows = {}
    with (folder / "trials.csv").open(encoding="utf-8", newline="") as f:
        for q in csv.DictReader(f):
            sc, arm, i = q["trial"], q["arm"], int(q["pair"])
            key = (sc, arm, i)
            check(key not in rows and sc in ARMS and arm in ARMS[sc] and 1 <= i <= PAIRS[sc], key)
            check({k for k in FIELDS if q[k]} == expected(sc, i), key)
            for k in expected(sc, i):
                n = float(q[k])
                check(n > 0 and math.isfinite(n), (key, k))
            if sc == "revision":
                check(0 <= int(q["retained"]) <= 3, key)
                check(float(q["workflow"]) > float(q["first_batch"]) + float(q["last_batch"]), key)
            else:
                check(not q["retained"], key)
            check(0 <= int(q["exact_pass"]) <= int(q["exact_total"]), key)
            check(int(q["read_hits"]) == 0, (key, "cold input had cache hits"))
            rows[key] = q
    expected_keys = {(s, a, i) for s in ARMS for a in ARMS[s] for i in range(1, PAIRS[s] + 1)}
    check(set(rows) == expected_keys, "missing trials")
    return rows


def contrasts(rows):
    for scenario, arms in ARMS.items():
        for ref in arms[:-1]:
            new = arms[-1]
            for k in FIELDS:
                ids = sorted(i for s, a, i in rows if s == scenario and a == new and rows[s, a, i][k])
                if not ids:
                    continue
                x, y = ([float(rows[scenario, a, i][k]) for i in ids] for a in (ref, new))
                faster = k == "decode" or k.startswith("warm")
                r = [b / a if faster else a / b for a, b in zip(x, y)]
                yield (scenario, ref, new, k, len(ids), statistics.median(x), statistics.median(y),
                       statistics.median(r), sum(v > 1 for v in r), sorted(y)[math.ceil(.95 * len(ids)) - 1],
                       max(y))


def mixed_order(rows, folder=HERE):
    """Compare dispatch and first visible text. The denominator is the number of batches."""
    with (folder / "mixed.csv").open(encoding="utf-8", newline="") as f:
        entries = list(csv.DictReader(f))
    seen = {}
    for row in entries:
        arm, i = row["arm"], int(row["pair"])
        key = (arm, i)
        check(key not in seen and ("stock", arm, i) in rows, key)
        sent = [float(row[f"send{j}"]) for j in range(1, 4)]
        wait = [float(row[f"wait{j}"]) for j in range(1, 4)]
        end = float(row["last_from_batch"])
        check(0 < sent[0] < sent[1] < sent[2] and min(wait) > 0, key)
        check(all(math.isfinite(x) for x in sent + wait + [end]), key)
        check(max(wait) == float(rows["stock", arm, i]["shorts"]), key)
        at = [x + y for x, y in zip(sent, wait)]
        check(len(set(at)) == 3 and end + .000003 >= max(at), key)
        seen[key] = (tuple(sorted((1, 2, 3), key=lambda j: at[j - 1])), wait, end)
    ids = range(1, PAIRS["stock"] + 1)
    check(set(seen) == {(a, i) for a in ARMS["stock"] for i in ids}, "incomplete mixed batches")
    changes = []
    for i in ids:
        _, x, a = seen["Alpha", i]
        _, y, b = seen["Beta", i]
        changes.append([v - u for u, v in zip(x, y)] + [max(y) - max(x), b - a])
    return seen, [statistics.median(v) for v in zip(*changes)]


if __name__ == "__main__":
    data = load()
    print("scenario baseline candidate metric n base_median new_median paired_ratio wins new_p95 new_max")
    for record in contrasts(data):
        print(*(round(x, 5) if isinstance(x, float) else x for x in record))
    for arm in ARMS["revision"]:
        rev = [r for (s, a, _), r in data.items() if s == "revision" and a == arm]
        print(arm, "unchanged documents with 80%+ reuse", sum(int(r["retained"]) for r in rev), "/", 3 * len(rev))
    observed, changes = mixed_order(data)
    for a in ARMS["stock"]:
        sequences = [order for (arm, _), (order, _, _) in observed.items() if arm == a]
        print(a, "order and count", [(x, sequences.count(x)) for x in sorted(set(sequences))])
    print("Beta minus Alpha median ms, short 1/2/3, maximum wait, last from batch",
          *(round(1000 * x, 3) for x in changes))
    print("PASS", len(data), "recorded sessions. No model was run.")

"""Recompute the published HT36 text-only controls from sanitized CSVs."""

import csv
import hashlib
import math
from pathlib import Path
import random
import re
from statistics import median

from compare import fixtures, require, structure

HERE = Path(__file__).resolve().parent
HOLDOUT = "e0b16724b74779768cee512b83c6eb24510372d7660a2361f63f62d7253d37dc"


def rows(file):
    with (HERE / file).open(encoding="utf-8", newline="") as f:
        a = list(csv.DictReader(f))
    require(a and all(None not in x and None not in x.values() for x in a), file)
    return a


def same(row, *fields):
    require(all(row[name] == "1" for name in fields), f"mismatch in {fields}")


def digest(s):
    return bool(re.fullmatch(r"[a-f0-9]{64}", s))


def interval(ratios):
    # Resample within each order, preserving the six AB and six BA pairs.
    gen = random.Random(36)
    sims = sorted(median(gen.choice(group) for group in ratios for _ in group) for _ in range(10000))
    return sims[249], sims[9750]


def quality(samples, seed):
    keys = [label for label, *_ in fixtures(seed) if label.startswith("c")]
    require([r["case"] for r in samples] == keys and len(keys) == 16, "case coverage")
    for r in samples:
        same(r, "render", "inputs_equal", "outputs_equal", "text_equal", "stop_equal")
        require(digest(r["signature_a"]) and r["signature_a"] == r["signature_b"], "paired signature")
        require(r["exact_a"] == r["exact_b"] and r["exact_a"] in ("0", "1"), "per-case score")
        require(r["stop"] == "eos" and int(r["end_id"]) in (1, 50, 106), "stop convention")
        if r["case"] in ("c07", "c08"):
            same(r, "json_a", "json_b")
        if r["case"] in ("c14", "c15", "c16"):
            require(8192 <= int(r["inputs"]) <= 24576, "long context")
        for side in ("a", "b"):
            require(0 < float(r["first_visible_" + side]) <= float(r["done_" + side]) < math.inf, "time")
    wrong = [r["case"] for r in samples if r["exact_a"] == "0"]
    print("Exact", 16 - len(wrong), "/ 16, missed", *wrong)
    return samples[12]


def performance(samples, reference):
    require([int(r["pair"]) for r in samples] == list(range(1, 13)), "pair coverage")
    ratios = {"AB": [], "BA": []}
    for r in samples:
        same(r, "prefix_match", "all_equal")
        require(r["inputs"] == reference["inputs"] and r["steps"] == reference["steps"], "changed workload")
        require(int(r["steps"]) >= 64, "c13 stopped early")
        for side in ("a", "b"):
            first, visible, at64, last, done = [
                float(r[key + "_" + side]) for key in ("first", "visible", "step64", "last", "done")
            ]
            require(0 < first < at64 <= last <= done < math.inf and first <= visible <= done, "time order")
            r["tps_" + side] = 63 / (at64 - first)
            q, used = r["queued_" + side], r["used_" + side]
            if q:
                require(0 <= int(used) <= int(q) <= int(used) + 1, "lookahead accounting")
                if int(q):
                    require(int(used) == int(r["steps"]) - 2, "short queue was not exercised")
        ratios[r["order"]].append(r["tps_b"] / r["tps_a"])
    require(all(len(v) == 6 for v in ratios.values()), "unbalanced order")
    print("Median decode64, visible ms, completion s")
    for side in ("a", "b"):
        def med(k):
            return median(float(v[k + "_" + side]) for v in samples)

        print(side, round(med("tps"), 3), round(1000 * med("visible"), 3), round(med("done"), 4))
    savings = [float(r["done_a"]) - float(r["done_b"]) for r in samples]
    print("B earlier", sum(x > 0 for x in savings), "paired B saving ms", round(1000 * median(savings), 3))
    print("B/A paired median", median(ratios["AB"] + ratios["BA"]), "95% interval", interval(list(ratios.values())))


def replay():
    data = rows("replay.csv")
    require(len(data) == 18, "replay coverage")
    for n in (4096, 32768, 65024):
        point = [r for r in data if int(r["inputs"]) == n]
        require(len({r["prediction_sha256"] for r in point}) == 1, "fixed history drift")
        require(all(int(r["steps"]) == 128 and digest(r["prediction_sha256"]) for r in point), "prediction count")
        for label in ("old", "new", "mlx"):
            items = [r for r in point if r["engine"] == label]
            require(len(items) == 2, "replay repeats")
            t = [float(r["first"]) for r in items]
            rates = [127 / (float(r["done"]) - x) for r, x in zip(items, t)]
            require(all(0 < v < math.inf for v in t + rates), "replay timing")
            print(n, label, "first s", round(median(t), 4), "decode", round(median(rates), 2))
    data = rows("vectors.csv")
    require([r["suite"] for r in data] == ["initial", "pages", "rollover"], "vector suite")
    for row, count in zip(data, (79, 79, 528)):
        require(int(row["checks"]) == count and int(row["vocab"]) == 262144, "logit coverage")
        require(all(float(row[k]) == 0 for k in ("unequal_logits", "absolute_max", "unequal_argmax")),
                "logit mismatch")


def short_checks(filename):
    data = rows(filename)
    require(len(data) == 144, "short controls")
    for n in range(1, 13):
        group = [r for r in data if int(r["pair"]) == n]
        require(sorted(r["case"] for r in group) == [f"c{i:02}" for i in range(1, 13)], "short workload")
        for r in group:
            same(r, "identical")
            require(0 <= int(r["used"]) <= int(r["queued"]) <= int(r["used"]) + 1, "short accounting")
            for key in ("sync", "pipe"):
                require(0 < float(r[key + "_visible"]) <= float(r[key + "_end"]) < math.inf, "short timing")
    print("Short paired attempts", len(data),
          "faster with queue", sum(float(r["pipe_end"]) < float(r["sync_end"]) for r in data),
          "median delta ms", round(median(1000 * (float(r["pipe_end"]) - float(r["sync_end"])) for r in data), 3))
    if filename == "short_guard.csv":
        require(all(r["queued"] == r["used"] for r in data), "unused dispatch on short replies")
    require(sum(v["order"] == "AB" for v in data) == 72, "short order")
    print("Short totals s", [round(sum(float(r[k]) for r in data), 3) for k in ("sync_end", "pipe_end")])


def controls():
    short_checks("short.csv")
    short_checks("short_guard.csv")
    previous = rows("previous.csv")
    require(len(previous) == 15, "prior controls")
    for r in previous:
        same(r, "all_equal")
    long = [r for r in previous if r["case"] in ("cold", "follow")]
    write = [r for r in previous if r["case"].startswith("decode")]
    require(len(long) == len(write) == 6, "prior workloads")
    for name in ("mlx", "luna"):
        require(all(r["exact_" + name] == "True" and int(r["inputs"]) > 36000 for r in long), "prior lookup")
        require(all(int(r["steps"]) == 192 for r in write), "prior writing length")
        print(name, "lookup s", round(median(float(r[name + "_first"]) for r in long), 4),
              "writing tok/s", round(median(float(r[name + "_decode"]) for r in write), 2))


def main():
    require(hashlib.sha256((HERE / "ht36_holdout.py").read_bytes()).hexdigest() == HOLDOUT, "case drift")
    require(not structure('{"x":1,"x":2}', '{"x":2}'), "duplicate JSON keys accepted")
    require(not structure('[true]', '[1]') and not structure('[NaN]', '[null]'), "JSON types")
    require(structure('["A", 1, null]', '["A",1,null]'), "JSON whitespace")
    tests, times = rows("quality.csv"), rows("decode.csv")
    require(len(tests) == 80 and len(times) == 60, "study coverage")
    unique = {}
    for number, seed in (("1", 36120711), ("2", 36129821), ("4", 36192304)):
        by_case = {r["case"]: r for r in tests if r["study"] == number}
        for key, messages, _, _ in fixtures(seed):
            if not key.startswith("c"):
                continue
            identity = tuple((m["role"], m["content"]) for m in messages)
            score = int(by_case[key]["exact_a"])
            require(unique.setdefault(identity, score) == score, "duplicated input changed result")
    require(len(unique) == 47 and sum(unique.values()) == 28, "deduplicated accuracy")
    print("Unique answers", sum(unique.values()), "/", len(unique))
    for study, seed in (("1", 36120711), ("2", 36129821), ("3", 36129821),
                        ("4", 36192304), ("5", 36192304)):
        print("Study", study)
        ref = quality([r for r in tests if r["study"] == study], seed)
        performance([r for r in times if r["study"] == study], ref)
    replay()
    controls()


if __name__ == "__main__":
    main()

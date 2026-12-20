"""Build a synthetic test stream or score two independent HT36 JSON-line runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from ht36_holdout import cases


def require(test, reason):
    if not test:
        raise ValueError(reason)


def unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate key")
    return result


def reject(value):
    raise ValueError(f"non-finite number {value}")


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
    return left == right and (not isinstance(left, float) or math.isfinite(left))


def structure(answer, expected):
    try:
        return equal(parse(answer), parse(expected))
    except (ValueError, RecursionError):
        return False


def fixtures(seed, speed=False):
    bank = {key: (turns, gold, cap) for key, turns, gold, cap in cases(seed)}
    prompt, expected, limit = bank["c13"]
    yield "warm", prompt, expected, 64
    if speed:
        yield "c13", prompt, expected, limit
        return
    for key, case in bank.items():
        yield key, *case
    yield "r10", *bank["c10"]
    yield "r09", *bank["c09"]
    for n in (1, 7):
        yield f"limit{n}", prompt, expected, n


def read(path, fixtures):
    with Path(path).open(encoding="utf-8") as source:
        header = parse(next(source))
        rows = [parse(line) for line in source]
    require(header["bytes"] == 9257138758 and sorted(header["eos"]) == [1, 50, 106], "unexpected E2B profile")
    require(len(rows) == len(fixtures), "run is incomplete or contains extra rows")
    result = {}
    for row, (label, _, _, cap) in zip(rows, fixtures):
        inputs, outputs, times = row["input"], row["output"], row["times"]
        require(isinstance(row["text"], str) and isinstance(row["rendered"], str), label + " text")
        require(inputs and len(inputs) + cap <= 65536 and row["hits"] == 0, label + " input / cache")
        require(all(type(i) is int and 0 <= i < 262144 for i in inputs + outputs), label + " IDs")
        require(0 < len(outputs) == len(times) <= cap and not set(header["eos"]).intersection(outputs[:-1]),
                label + " generation length")
        require((row["stop"] == "eos" and outputs[-1] in header["eos"]) or
                (row["stop"] == "length" and len(outputs) == cap and outputs[-1] not in header["eos"]),
                label + " termination")
        require(0 <= times[0] and times == sorted(times) and times[-1] <= row["done"] < math.inf,
                label + " invalid timing")
        if label in ("c14", "c15", "c16"):
            require(8192 <= len(inputs) <= 24576, label + " length outside test design")
        result[label] = row
    for repeat, base in (("r10", "c10"), ("r09", "c09")):
        if repeat in result:
            require(signature(result[repeat]) == signature(result[base]), "history leakage or nondeterminism")
    for label, n in (("warm", 64), ("limit1", 1), ("limit7", 7)):
        if label in result:
            require(result[label]["input"] == result["c13"]["input"] and
                    result[label]["output"] == result["c13"]["output"][:n], "prefix drift")
    return result


def signature(row):
    values = [row[field] for field in ("rendered", "input", "output", "text", "stop")]
    return hashlib.sha256(json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--speed", action="store_true", help="one warm-up and one c13 sample")
    parser.add_argument("outputs", nargs="*", help="no files emits inputs, two files compares them")
    options = parser.parse_args()
    items = list(fixtures(options.seed, options.speed))
    if not options.outputs:
        for _, messages, _, cap in items:
            print(json.dumps(dict(messages=messages, max_tokens=cap), ensure_ascii=False))
        return
    if len(options.outputs) != 2:
        parser.error("supply exactly two result files")
    left, right = [read(path, items) for path in options.outputs]
    matched = True
    for key, _, answer, _ in items:
        a, b = left[key], right[key]
        diff = [k for k in ("input", "rendered", "output", "text", "stop") if a[k] != b[k]]
        matched &= not diff
        summary = dict(case=key, mismatches=diff)
        for label, row in (("left", a), ("right", b)):
            stamps = row["times"]
            summary[label] = dict(steps=len(stamps), tokens=len(row["input"]), first=stamps[0],
                                  visible=row.get("visible"), done=row["done"], digest=signature(row))
            if key.startswith("c"):
                summary[label]["exact"] = row["text"] == answer
            if key in ("c07", "c08"):
                summary[label]["structure"] = structure(row["text"], answer)
            if key == "c13" and len(stamps) >= 64 and stamps[63] > stamps[0]:
                summary[label]["decode64"] = 63 / (stamps[63] - stamps[0])
        print(json.dumps(summary, allow_nan=False))
    if not matched:
        sys.exit("sample mismatch")


if __name__ == "__main__":
    main()
